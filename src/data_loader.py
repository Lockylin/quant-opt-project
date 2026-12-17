"""A-share market data loader and caching utilities using akshare."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import akshare as ak
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

# Multi-asset A-share ETF universe covering equities, bonds, commodities, and overseas indices.
ETF_UNIVERSE: Dict[str, str] = {
    "sh510300": "沪深300ETF",
    "sh510500": "中证500ETF",
    "sz159915": "创业板ETF",
    "sh510880": "红利ETF",
    "sh511010": "国债ETF",
    "sh511260": "十年国债ETF",
    "sh518880": "黄金ETF",
    "sh513100": "纳指ETF",
    "sz159920": "恒生ETF",
}


def _fetch_tx_qfq(symbol: str, start_date: str, end_date: str) -> pd.Series:
    """Fetch forward-adjusted daily close prices via Tencent endpoint."""
    df = ak.stock_zh_a_hist_tx(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        adjust="qfq",
    )
    if df is None or df.empty:
        raise ValueError(f"Empty data returned for {symbol}")
    s = pd.Series(df["close"].astype(float).values, index=pd.to_datetime(df["date"]), name=symbol)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _fetch_etf_sina_fallback(symbol: str, start_date: str, end_date: str) -> pd.Series:
    """Fallback to Sina ETF daily history if Tencent endpoint fails."""
    df = ak.fund_etf_hist_sina(symbol=symbol)
    if df is None or df.empty:
        raise ValueError(f"Empty Sina data returned for {symbol}")
    s = pd.Series(df["close"].astype(float).values, index=pd.to_datetime(df["date"]), name=symbol)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.loc[pd.to_datetime(start_date):pd.to_datetime(end_date)]


def load_etf_prices(
    start_date: str = "20190101",
    end_date: str = "20261204",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load and cache adjusted daily close prices for the A-share ETF universe."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / "etf_prices.csv"
    if cache_path.exists() and not force_refresh:
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        return df

    series_list: List[pd.Series] = []
    for sym in ETF_UNIVERSE:
        try:
            s = _fetch_tx_qfq(sym, start_date, end_date)
        except Exception:
            s = _fetch_etf_sina_fallback(sym, start_date, end_date)
        series_list.append(s)
        time.sleep(0.15)

    prices = pd.concat(series_list, axis=1).sort_index().ffill().dropna()
    prices.to_csv(cache_path)
    return prices


def load_csi300_constituents_meta(force_refresh: bool = False) -> pd.DataFrame:
    """Load CSI 300 constituent codes, names, exchanges, and index weights."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / "csi300_cons.csv"
    if cache_path.exists() and not force_refresh:
        return pd.read_csv(cache_path, dtype={"成分券代码": str})

    df = ak.index_stock_cons_weight_csindex(symbol="000300")
    df["成分券代码"] = df["成分券代码"].astype(str).str.zfill(6)
    df = df.sort_values("权重", ascending=False).reset_index(drop=True)
    df.to_csv(cache_path, index=False)
    return df


def _to_tx_symbol(code: str, exchange: str) -> str:
    """Convert 6-digit stock code and exchange name into sh/sz prefix symbol."""
    ex = str(exchange)
    if "上海" in ex or code.startswith(("6", "5")):
        return f"sh{code}"
    return f"sz{code}"


def load_csi300_stock_prices(
    top_n: int = 120,
    start_date: str = "20220101",
    end_date: str = "20261204",
    min_obs_ratio: float = 0.95,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load and cache forward-adjusted prices for top-weighted CSI 300 stocks."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / f"csi300_top{top_n}_prices.csv"
    if cache_path.exists() and not force_refresh:
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    meta = load_csi300_constituents_meta(force_refresh=force_refresh)
    # Fetch slightly more candidates than top_n to allow filtering newer listings.
    candidates = meta.head(min(len(meta), int(top_n * 1.25)))
    series_list: List[pd.Series] = []
    for _, row in candidates.iterrows():
        sym = _to_tx_symbol(row["成分券代码"], row["交易所"])
        try:
            s = _fetch_tx_qfq(sym, start_date, end_date)
            series_list.append(s)
        except Exception:
            continue
        time.sleep(0.08)

    raw = pd.concat(series_list, axis=1).sort_index()
    valid_cols = [c for c in raw.columns if raw[c].notna().mean() >= min_obs_ratio]
    cleaned = raw[valid_cols].ffill().dropna()
    if cleaned.shape[1] > top_n:
        cleaned = cleaned.iloc[:, :top_n]
    cleaned.to_csv(cache_path)
    return cleaned


def compute_returns(prices: pd.DataFrame, log_return: bool = False) -> pd.DataFrame:
    """Compute daily simple or log returns from aligned price series."""
    if log_return:
        return np.log(prices / prices.shift(1)).dropna()
    return prices.pct_change().dropna()
