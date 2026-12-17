"""Out-of-sample rolling backtest engine and portfolio performance analytics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    """Daily NAV, weights history, turnover, and performance metrics for a strategy."""

    name: str
    nav: pd.Series
    returns: pd.Series
    weights: pd.DataFrame
    turnover: pd.Series
    metrics: Dict[str, float]


def compute_performance_metrics(
    returns: pd.Series,
    turnover: pd.Series,
    rf_annual: float = 0.02,
    periods_per_year: int = 252,
) -> Dict[str, float]:
    """Compute annualized return, volatility, Sharpe, Sortino, max drawdown, and turnover."""
    r = returns.dropna()
    n_days = len(r)
    if n_days == 0:
        return {}

    nav = (1.0 + r).cumprod()
    total_ret = float(nav.iloc[-1] - 1.0)
    ann_ret = float((1.0 + total_ret) ** (periods_per_year / n_days) - 1.0)
    ann_vol = float(r.std(ddof=1) * np.sqrt(periods_per_year))
    sharpe = (ann_ret - rf_annual) / ann_vol if ann_vol > 1e-12 else 0.0

    downside = r[r < rf_annual / periods_per_year] - rf_annual / periods_per_year
    down_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(periods_per_year)) if len(downside) > 0 else 0.0
    sortino = (ann_ret - rf_annual) / down_vol if down_vol > 1e-12 else 0.0

    running_max = nav.cummax()
    drawdown = nav / running_max - 1.0
    max_dd = float(drawdown.min())
    calmar = ann_ret / abs(max_dd) if max_dd < -1e-12 else 0.0

    avg_rebal_turnover = float(turnover[turnover > 0].mean()) if (turnover > 0).any() else 0.0

    return {
        "Annual Return": ann_ret,
        "Annual Vol": ann_vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": max_dd,
        "Calmar": calmar,
        "Avg Rebalance Turnover": avg_rebal_turnover,
    }


def run_rolling_backtest(
    returns_df: pd.DataFrame,
    weight_fn: Callable[[pd.DataFrame], np.ndarray],
    name: str,
    lookback: int = 252,
    rebalance_freq: int = 21,
    tc_bps: float = 10.0,
) -> BacktestResult:
    """Run a strict out-of-sample rolling backtest with drift and transaction costs."""
    dates = returns_df.index
    assets = returns_df.columns
    n_assets = len(assets)
    R = returns_df.values

    tc_rate = tc_bps * 1e-4
    daily_rets: List[float] = []
    out_dates: List[pd.Timestamp] = []
    rebal_weights: List[np.ndarray] = []
    rebal_dates: List[pd.Timestamp] = []
    turnovers = np.zeros(len(dates), dtype=float)

    current_w = np.full(n_assets, 1.0 / n_assets, dtype=float)
    for t in range(lookback, len(dates)):
        cost = 0.0
        if (t - lookback) % rebalance_freq == 0:
            window_df = returns_df.iloc[t - lookback : t]
            target_w = weight_fn(window_df)
            target_w = np.asarray(target_w, dtype=float)
            target_w = target_w / np.sum(target_w)

            to = 0.5 * float(np.sum(np.abs(target_w - current_w))) if t > lookback else 0.5 * float(np.sum(np.abs(target_w)))
            cost = 2.0 * to * tc_rate  # Two-sided trade volume * bps
            turnovers[t] = to
            current_w = target_w.copy()
            rebal_weights.append(current_w.copy())
            rebal_dates.append(dates[t])

        day_r = float(np.dot(current_w, R[t])) - cost
        daily_rets.append(day_r)
        out_dates.append(dates[t])

        # Drift weights to end-of-day holdings.
        gross = current_w * (1.0 + R[t])
        s_gross = float(np.sum(gross))
        if s_gross > 1e-12:
            current_w = gross / s_gross

    ret_series = pd.Series(daily_rets, index=pd.DatetimeIndex(out_dates), name=name)
    nav_series = (1.0 + ret_series).cumprod()
    weights_df = pd.DataFrame(rebal_weights, index=pd.DatetimeIndex(rebal_dates), columns=assets)
    to_series = pd.Series(turnovers[lookback:], index=pd.DatetimeIndex(out_dates), name="turnover")
    metrics = compute_performance_metrics(ret_series, to_series)

    return BacktestResult(
        name=name,
        nav=nav_series,
        returns=ret_series,
        weights=weights_df,
        turnover=to_series,
        metrics=metrics,
    )
