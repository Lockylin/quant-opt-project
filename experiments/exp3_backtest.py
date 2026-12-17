"""Experiment 3: Out-of-sample A-share ETF rolling backtest and Risk Contribution analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.alm_kkt import solve_constrained_mv_alm
from src.backtest import run_rolling_backtest
from src.data_loader import ETF_UNIVERSE, compute_returns, load_etf_prices
from src.models import ConstrainedMeanVarianceProblem, RiskParityProblem
from src.optimizers import trust_region_steihaug
from src.risk_models import ledoit_wolf_shrinkage

FIG_DIR = PROJECT_ROOT / "report" / "figures"
REPORT_DIR = PROJECT_ROOT / "report"


def _setup_mpl() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["figure.dpi"] = 150


def run_exp3() -> dict:
    _setup_mpl()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    prices = load_etf_prices()
    returns_df = compute_returns(prices)
    n_assets = returns_df.shape[1]

    # Define strategy weight calculators using our hand-written solvers.
    def weight_equal(win_df):
        return np.full(n_assets, 1.0 / n_assets)

    def weight_min_var(win_df):
        cov, _ = ledoit_wolf_shrinkage(win_df.values, annualize=252)
        mu_zero = np.zeros(n_assets)
        prob = ConstrainedMeanVarianceProblem(
            cov=cov,
            mu=mu_zero,
            risk_aversion_inv=0.0,
            A=np.ones((1, n_assets)),
            b=np.array([1.0]),
            lb=np.zeros(n_assets),
            ub=np.full(n_assets, 0.35),
        )
        res = solve_constrained_mv_alm(prob, inner_method="trust_region", tol_kkt=1e-6)
        w = np.clip(res.w, 0.0, 0.35)
        return w / np.sum(w)

    def weight_mean_var(win_df):
        cov, _ = ledoit_wolf_shrinkage(win_df.values, annualize=252)
        raw_mu = win_df.mean().values * 252
        mu = 0.5 * raw_mu + 0.5 * np.mean(raw_mu)
        prob = ConstrainedMeanVarianceProblem(
            cov=cov,
            mu=mu,
            risk_aversion_inv=0.20,
            A=np.ones((1, n_assets)),
            b=np.array([1.0]),
            lb=np.zeros(n_assets),
            ub=np.full(n_assets, 0.35),
        )
        res = solve_constrained_mv_alm(prob, inner_method="trust_region", tol_kkt=1e-6)
        w = np.clip(res.w, 0.0, 0.35)
        return w / np.sum(w)

    def weight_risk_parity(win_df):
        cov, _ = ledoit_wolf_shrinkage(win_df.values, annualize=252)
        prob = RiskParityProblem(cov)
        x0 = np.full(n_assets, 1.0 / np.sqrt(np.sum(cov)))
        res = trust_region_steihaug(
            prob.fun,
            prob.grad,
            prob.hess_vec,
            x0,
            delta0=1.0,
            tol=1e-9,
            max_iter=200,
            is_feasible_fn=prob.is_feasible,
            max_alpha_fn=prob.max_feasible_step,
        )
        return prob.weights_from_x(res.x)

    bt_eq = run_rolling_backtest(returns_df, weight_equal, "1/N 等权组合", lookback=252, rebalance_freq=21, tc_bps=10.0)
    bt_minv = run_rolling_backtest(returns_df, weight_min_var, "最小方差 (ALM-KKT)", lookback=252, rebalance_freq=21, tc_bps=10.0)
    bt_mv = run_rolling_backtest(returns_df, weight_mean_var, "均值-方差 (ALM-KKT)", lookback=252, rebalance_freq=21, tc_bps=10.0)
    bt_rp = run_rolling_backtest(returns_df, weight_risk_parity, "风险平价 (Trust-Region)", lookback=252, rebalance_freq=21, tc_bps=10.0)

    results = [bt_eq, bt_minv, bt_mv, bt_rp]

    # ------------------------------------------------------------------
    # Figure 6: Out-of-Sample Cumulative NAV & Drawdown Curves
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    palette = {
        "1/N 等权组合": "#7f7f7f",
        "最小方差 (ALM-KKT)": "#2ca02c",
        "均值-方差 (ALM-KKT)": "#1f77b4",
        "风险平价 (Trust-Region)": "#d62728",
    }
    for bt in results:
        c = palette[bt.name]
        axes[0].plot(bt.nav.index, bt.nav.values, lw=2.0, color=c, label=f"{bt.name} (Sharpe={bt.metrics['Sharpe']:.2f})")
        dd = (bt.nav / bt.nav.cummax() - 1.0) * 100.0
        axes[1].plot(dd.index, dd.values, lw=1.4, color=c, label=bt.name)

    axes[0].set_ylabel("累计净值（初始=1.0）")
    axes[0].set_title("A股多资产 ETF 池样本外月度滚动回测净值与回撤对比（含双边10bps交易成本）")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[1].set_ylabel("动态回撤 (%)")
    axes[1].set_xlabel("交易日期")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_backtest_nav.pdf")
    fig.savefig(FIG_DIR / "fig6_backtest_nav.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 7: Full-sample Weights & Risk Contributions Breakdown
    # ------------------------------------------------------------------
    full_cov, _ = ledoit_wolf_shrinkage(returns_df.values, annualize=252)
    rp_full = RiskParityProblem(full_cov)
    w_eq_full = weight_equal(returns_df)
    w_mv_full = weight_mean_var(returns_df)
    w_rp_full = weight_risk_parity(returns_df)

    rc_eq = rp_full.risk_contributions(w_eq_full) * 100.0
    rc_mv = rp_full.risk_contributions(w_mv_full) * 100.0
    rc_rp = rp_full.risk_contributions(w_rp_full) * 100.0

    asset_names = [ETF_UNIVERSE.get(c, c) for c in returns_df.columns]
    x = np.arange(n_assets)
    width = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    axes[0].bar(x - width, w_eq_full * 100.0, width, label="1/N 等权", color="#7f7f7f", alpha=0.85)
    axes[0].bar(x, w_mv_full * 100.0, width, label="均值-方差 (ALM)", color="#1f77b4", alpha=0.85)
    axes[0].bar(x + width, w_rp_full * 100.0, width, label="风险平价 (TR)", color="#d62728", alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(asset_names, rotation=28, ha="right", fontsize=8.5)
    axes[0].set_ylabel("资产权重 (%)")
    axes[0].set_title("各策略全样本资产配置权重对比")
    axes[0].legend(fontsize=8.5)

    axes[1].bar(x - width, rc_eq, width, label="1/N 等权", color="#7f7f7f", alpha=0.85)
    axes[1].bar(x, rc_mv, width, label="均值-方差 (ALM)", color="#1f77b4", alpha=0.85)
    axes[1].bar(x + width, rc_rp, width, label="风险平价 (TR)", color="#d62728", alpha=0.85)
    axes[1].axhline(100.0 / n_assets, color="black", linestyle="--", lw=1.2, label=f"等风险预算 ({100.0/n_assets:.1f}%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(asset_names, rotation=28, ha="right", fontsize=8.5)
    axes[1].set_ylabel("风险贡献占比 (%)")
    axes[1].set_title("各策略对组合总方差的风险贡献分布")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig7_risk_contrib.pdf")
    fig.savefig(FIG_DIR / "fig7_risk_contrib.png", dpi=300)
    plt.close(fig)

    out = {
        "backtest_start": str(bt_eq.nav.index[0].date()),
        "backtest_end": str(bt_eq.nav.index[-1].date()),
        "n_days": int(len(bt_eq.nav)),
        "strategies": [
            {"name": bt.name, **{k: float(v) for k, v in bt.metrics.items()}}
            for bt in results
        ],
    }
    with open(REPORT_DIR / "exp3_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


if __name__ == "__main__":
    res = run_exp3()
    print("Exp3 finished. Strategies:", json.dumps(res["strategies"], ensure_ascii=False, indent=2))
