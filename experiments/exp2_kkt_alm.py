"""Experiment 2: Constrained Mean-Variance via KKT conditions, ALM, and Efficient Frontier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.alm_kkt import solve_constrained_mv_alm
from src.data_loader import compute_returns, load_csi300_stock_prices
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


def run_exp2() -> dict:
    _setup_mpl()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    csi_prices = load_csi300_stock_prices(top_n=120)
    r_csi = compute_returns(csi_prices)
    n_assets = min(50, r_csi.shape[1])
    R_sub = r_csi.iloc[-504:, :n_assets].values  # Last ~2 trading years

    cov, _ = ledoit_wolf_shrinkage(R_sub, annualize=252)
    # Shrink historical mean toward grand mean (James-Stein style) for realistic mu.
    raw_mu = np.mean(R_sub, axis=0) * 252
    mu = 0.5 * raw_mu + 0.5 * np.mean(raw_mu)

    # Equality constraints: (1) full budget sum(w) = 1; (2) group-balance top25 vs next25 = 0.50
    A = np.zeros((2, n_assets), dtype=float)
    A[0, :] = 1.0
    A[1, : n_assets // 2] = 1.0
    b = np.array([1.0, 0.55], dtype=float)
    lb = np.zeros(n_assets, dtype=float)
    ub = np.full(n_assets, 0.08, dtype=float)

    prob = ConstrainedMeanVarianceProblem(
        cov=cov, mu=mu, risk_aversion_inv=0.25, A=A, b=b, lb=lb, ub=ub
    )

    # Cross-check with SciPy SLSQP as external benchmark.
    w0 = np.full(n_assets, 1.0 / n_assets)
    ref = minimize(
        prob.fun,
        w0,
        jac=prob.grad,
        method="SLSQP",
        bounds=list(zip(lb, ub)),
        constraints=[{"type": "eq", "fun": lambda w: A @ w - b, "jac": lambda w: A}],
        options={"ftol": 1e-12, "maxiter": 500},
    )

    inner_methods = ["gd", "lbfgs", "bfgs", "newton", "trust_region"]
    alm_runs = {}
    alm_summary = []
    for m in inner_methods:
        res = solve_constrained_mv_alm(
            prob, w0=w0, inner_method=m, tol_kkt=1e-6, rho0=10.0, rho_mult=4.0, max_outer=35
        )
        alm_runs[m] = res
        alm_summary.append(
            {
                "inner_method": m,
                "outer_iters": int(res.outer_iters),
                "total_inner_iters": int(res.total_inner_iters),
                "time_ms": round(res.elapsed_time * 1000.0, 2),
                "max_kkt": float(res.max_kkt_residual),
                "obj_diff_vs_slsqp": float(abs(res.fun - ref.fun)),
                "weight_l2_diff": float(np.linalg.norm(res.w - ref.x)),
                "converged": bool(res.converged),
            }
        )

    # ------------------------------------------------------------------
    # Figure 4: KKT residual convergence & Inner Solver Comparison
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    tr_alm = alm_runs["trust_region"]
    outer_k = np.arange(len(tr_alm.history["max_kkt"]))
    axes[0].semilogy(outer_k, np.maximum(tr_alm.history["primal_eq"], 1e-14), "o-", lw=2, label="原始等式残差 $\\|Aw-b\\|_\\infty$")
    axes[0].semilogy(outer_k, np.maximum(tr_alm.history["primal_ineq"], 1e-14), "s--", lw=2, label="原始不等式违约度")
    axes[0].semilogy(outer_k, np.maximum(tr_alm.history["dual_stationarity"], 1e-14), "^-.", lw=2, label="对偶平稳性残差 $\\|\\nabla_w \\mathcal{L}\\|_\\infty$")
    axes[0].semilogy(outer_k, np.maximum(tr_alm.history["complementarity"], 1e-14), "d:", lw=2, label="互补松弛残差")
    axes[0].axhline(1e-6, color="black", linestyle="--", lw=1, alpha=0.6, label="收敛阈值 $10^{-6}$")
    axes[0].set_xlabel("增广拉格朗日外层迭代次数")
    axes[0].set_ylabel("KKT 残差（对数刻度）")
    axes[0].set_title("ALM 求解带约束均值-方差模型的 KKT 残差收敛曲线")
    axes[0].legend(fontsize=8.5)

    labels = ["GD", "L-BFGS", "BFGS", "Damped Newton", "Trust-Region"]
    times = [next(r["time_ms"] for r in alm_summary if r["inner_method"] == m) for m in inner_methods]
    inners = [next(r["total_inner_iters"] for r in alm_summary if r["inner_method"] == m) for m in inner_methods]

    x_pos = np.arange(len(labels))
    bar_colors = ["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728", "#9467bd"]
    bars = axes[1].bar(x_pos, times, color=bar_colors, alpha=0.88)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels, rotation=12)
    axes[1].set_ylabel("总求解时间 (ms)")
    axes[1].set_title("不同内层求解器驱动 ALM 的总耗时与内层总步数")
    for bar, it_cnt in zip(bars, inners):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, h + max(times) * 0.02, f"{h:.1f}ms\n({it_cnt}步)", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylim(0, max(times) * 1.22)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_alm_kkt.pdf")
    fig.savefig(FIG_DIR / "fig4_alm_kkt.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: Efficient Frontier under Different KKT Constraints
    # ------------------------------------------------------------------
    gammas = np.linspace(0.0, 0.65, 22)

    # (a) Unconstrained except full budget sum(w)=1 (closed-form KKT)
    inv_cov = np.linalg.inv(cov)
    ones = np.ones(n_assets)
    gammas_uncon = np.linspace(0.0, 0.12, 22)
    ef_uncon_ret, ef_uncon_vol = [], []
    for g in gammas_uncon:
        # KKT: Sigma w - g*mu + nu * 1 = 0, 1^T w = 1
        nu_val = (float(ones @ (inv_cov @ (g * mu))) - 1.0) / float(ones @ (inv_cov @ ones))
        w_u = inv_cov @ (g * mu - nu_val * ones)
        ef_uncon_ret.append(float(w_u @ mu))
        ef_uncon_vol.append(float(np.sqrt(w_u @ (cov @ w_u))))

    # (b) Long-only budget-constrained MV (0 <= w <= 1, sum(w)=1)
    A1 = np.ones((1, n_assets))
    b1 = np.array([1.0])
    ef_long_ret, ef_long_vol = [], []
    for g in gammas:
        p_long = ConstrainedMeanVarianceProblem(cov, mu, risk_aversion_inv=g, A=A1, b=b1, lb=lb, ub=np.ones(n_assets))
        r_long = solve_constrained_mv_alm(p_long, w0=w0, inner_method="trust_region", tol_kkt=1e-6)
        ef_long_ret.append(float(r_long.w @ mu))
        ef_long_vol.append(float(np.sqrt(r_long.w @ (cov @ r_long.w))))

    # (c) Sector/group balanced + max 6% cap (0 <= w <= 0.06, A w = b)
    ef_cap_ret, ef_cap_vol = [], []
    for g in gammas:
        p_cap = ConstrainedMeanVarianceProblem(cov, mu, risk_aversion_inv=g, A=A, b=b, lb=lb, ub=np.full(n_assets, 0.06))
        r_cap = solve_constrained_mv_alm(p_cap, w0=w0, inner_method="trust_region", tol_kkt=1e-6)
        ef_cap_ret.append(float(r_cap.w @ mu))
        ef_cap_vol.append(float(np.sqrt(r_cap.w @ (cov @ r_cap.w))))

    # Mark 1/N and Risk Parity portfolios
    w_eq = np.full(n_assets, 1.0 / n_assets)
    eq_ret, eq_vol = float(w_eq @ mu), float(np.sqrt(w_eq @ (cov @ w_eq)))

    rp_prob = RiskParityProblem(cov)
    rp_res = trust_region_steihaug(
        rp_prob.fun, rp_prob.grad, rp_prob.hess_vec,
        np.full(n_assets, 1.0 / np.sqrt(np.mean(np.diag(cov)))),
        tol=1e-9, is_feasible_fn=rp_prob.is_feasible,
    )
    w_rp = rp_prob.weights_from_x(rp_res.x)
    rp_ret, rp_vol = float(w_rp @ mu), float(np.sqrt(w_rp @ (cov @ w_rp)))

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.plot(np.array(ef_uncon_vol) * 100, np.array(ef_uncon_ret) * 100, "--", color="#7f7f7f", lw=1.8, label="仅预算约束（允许卖空）")
    ax.plot(np.array(ef_long_vol) * 100, np.array(ef_long_ret) * 100, "o-", color="#1f77b4", markersize=4, lw=2.0, label="多头约束 ($0 \\leq w_i \\leq 1$)")
    ax.plot(np.array(ef_cap_vol) * 100, np.array(ef_cap_ret) * 100, "s-", color="#d62728", markersize=4, lw=2.0, label="多头 + 分组中性 + 6% 上限约束")
    ax.scatter([eq_vol * 100], [eq_ret * 100], marker="*", s=180, color="#ff7f0e", zorder=5, label="等权组合 (1/N)")
    ax.scatter([rp_vol * 100], [rp_ret * 100], marker="D", s=95, color="#9467bd", zorder=5, label="风险平价组合 (ERC)")
    ax.set_xlabel("年化组合波动率 (%)")
    ax.set_ylabel("年化预期收益率 (%)")
    ax.set_title(f"不同 KKT 约束集合下的均值-方差有效前沿对比（沪深300 前{n_assets}大权重股）")
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_frontier.pdf")
    fig.savefig(FIG_DIR / "fig5_frontier.png", dpi=300)
    plt.close(fig)

    out = {
        "n_assets": int(n_assets),
        "slsqp_fun": float(ref.fun),
        "alm_summary": alm_summary,
        "eq_point": {"vol": eq_vol, "ret": eq_ret},
        "rp_point": {"vol": rp_ret, "vol_actual": rp_vol, "ret": rp_ret},
    }
    with open(REPORT_DIR / "exp2_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


if __name__ == "__main__":
    res = run_exp2()
    print("Exp2 finished. ALM summary:", json.dumps(res["alm_summary"], ensure_ascii=False, indent=2))
