"""Experiment 1: Covariance conditioning and Risk Parity solver convergence benchmarks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import compute_returns, load_csi300_stock_prices, load_etf_prices
from src.models import RiskParityProblem
from src.optimizers import (
    bfgs,
    damped_newton,
    gradient_descent,
    lbfgs,
    trust_region_steihaug,
)
from src.risk_models import (
    analyze_covariance,
    ledoit_wolf_shrinkage,
    ridge_factor_covariance,
    sample_covariance,
)

FIG_DIR = PROJECT_ROOT / "report" / "figures"
REPORT_DIR = PROJECT_ROOT / "report"


def _setup_mpl() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["figure.dpi"] = 150


def run_exp1() -> dict:
    _setup_mpl()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    etf_prices = load_etf_prices()
    csi_prices = load_csi300_stock_prices(top_n=120)

    r_etf = compute_returns(etf_prices)
    r_csi = compute_returns(csi_prices)
    common_idx = r_csi.index.intersection(r_etf.index)
    r_csi = r_csi.loc[common_idx]
    factor_cols = ["sh510300", "sh510500", "sz159915", "sh510880"]
    F_mat = r_etf.loc[common_idx, factor_cols].values

    # ------------------------------------------------------------------
    # 1A: Covariance Condition Number Comparison across dimensions
    # ------------------------------------------------------------------
    dims = [10, 30, 60, 90, min(120, r_csi.shape[1])]
    cond_records = []
    # Use a 1-year (252-day) window so high-dimensional T ~ n ill-conditioning is realistic.
    win_T = min(252, len(r_csi))
    R_win = r_csi.iloc[-win_T:].values
    F_win = F_mat[-win_T:]

    for n in dims:
        Rn = R_win[:, :n]
        s_cov = sample_covariance(Rn)
        lw_cov, lw_delta = ledoit_wolf_shrinkage(Rn)
        fac_cov, _, _ = ridge_factor_covariance(Rn, F_win, ridge_lambda=1e-3)

        cond_records.append(
            {
                "n": int(n),
                "sample_cond": analyze_covariance(s_cov).cond_number,
                "lw_cond": analyze_covariance(lw_cov).cond_number,
                "lw_delta": float(lw_delta),
                "factor_cond": analyze_covariance(fac_cov).cond_number,
            }
        )

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ns = [r["n"] for r in cond_records]
    ax.semilogy(ns, [r["sample_cond"] for r in cond_records], "o-", lw=2, label="样本协方差矩阵 $\\hat{\\Sigma}_{\\mathrm{sample}}$")
    ax.semilogy(ns, [r["lw_cond"] for r in cond_records], "s--", lw=2, label="Ledoit-Wolf 收缩估计 $\\hat{\\Sigma}_{\\mathrm{LW}}$")
    ax.semilogy(ns, [r["factor_cond"] for r in cond_records], "^-.", lw=2, label="岭回归因子协方差 $\\hat{\\Sigma}_{\\mathrm{factor}}$")
    ax.set_xlabel("资产维度 $n$（沪深300成分股，近1年日频窗口 $T=252$）")
    ax.set_ylabel("条件数 $\\kappa(\\Sigma)$（对数刻度）")
    ax.set_title("最小二乘因子建模与收缩估计对协方差矩阵病态性的改善")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_cond_number.pdf")
    fig.savefig(FIG_DIR / "fig1_cond_number.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 1B: Risk Parity Convergence Comparison (n=80, ill-conditioned vs well-conditioned)
    # ------------------------------------------------------------------
    n_bench = min(80, r_csi.shape[1])
    R_bench = R_win[:, :n_bench]
    cov_ill = sample_covariance(R_bench)
    # Add tiny jitter only if numerically singular so log-barrier remains strictly convex.
    min_eig_ill = analyze_covariance(cov_ill).min_eig
    if min_eig_ill <= 1e-8:
        cov_ill = cov_ill + (1e-6 - min_eig_ill) * np.eye(n_bench)
    cov_well, _ = ledoit_wolf_shrinkage(R_bench)

    def _bench_problem(cov_mat: np.ndarray, label: str) -> dict:
        prob = RiskParityProblem(cov_mat)
        x0 = np.full(prob.n, 1.0 / np.sqrt(np.sum(cov_mat)))

        # High-precision reference via SciPy trust-ncg + Newton cross-check.
        ref = minimize(
            prob.fun,
            x0,
            jac=prob.grad,
            hess=prob.hess,
            method="trust-ncg",
            options={"gtol": 1e-13, "maxiter": 500},
        )
        res_gd = gradient_descent(
            prob.fun, prob.grad, x0, tol=1e-8, max_iter=1500, max_alpha_fn=prob.max_feasible_step
        )
        res_bfgs = bfgs(
            prob.fun, prob.grad, x0, tol=1e-8, max_iter=400, max_alpha_fn=prob.max_feasible_step
        )
        res_lbfgs = lbfgs(
            prob.fun, prob.grad, x0, m=10, tol=1e-8, max_iter=400, max_alpha_fn=prob.max_feasible_step
        )
        res_newton = damped_newton(
            prob.fun, prob.grad, prob.hess, x0, tol=1e-8, max_iter=100, max_alpha_fn=prob.max_feasible_step
        )
        res_tr = trust_region_steihaug(
            prob.fun, prob.grad, prob.hess_vec, x0, delta0=1.0, tol=1e-8, max_iter=150,
            is_feasible_fn=prob.is_feasible, max_alpha_fn=prob.max_feasible_step
        )

        solvers = [res_gd, res_lbfgs, res_bfgs, res_newton, res_tr]
        f_star = min(float(ref.fun), min(s.fun for s in solvers))
        summary = []
        for s in solvers:
            summary.append(
                {
                    "method": s.method,
                    "nit": int(s.nit),
                    "nfev": int(s.nfev),
                    "nhev": int(s.nhev),
                    "time_ms": round(s.elapsed_time * 1000.0, 2),
                    "grad_norm": float(s.grad_norm),
                    "fun_gap": float(max(s.fun - f_star, 0.0)),
                    "converged": bool(s.converged),
                }
            )
        return {
            "label": label,
            "cond": analyze_covariance(cov_mat).cond_number,
            "f_star": f_star,
            "solvers": solvers,
            "summary": summary,
        }

    ill_res = _bench_problem(cov_ill, "样本协方差（高条件数）")
    well_res = _bench_problem(cov_well, "Ledoit-Wolf 收缩协方差")

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    colors = {
        "GD (Armijo)": "#7f7f7f",
        "L-BFGS (m=10)": "#1f77b4",
        "BFGS": "#2ca02c",
        "Damped Newton": "#d62728",
        "Trust-Region (Steihaug)": "#9467bd",
    }
    styles = {
        "GD (Armijo)": "-",
        "L-BFGS (m=10)": "--",
        "BFGS": "-.",
        "Damped Newton": "-",
        "Trust-Region (Steihaug)": "-",
    }

    for ax, res_pack, title in [
        (axes[0], ill_res, f"高病态样本协方差 ($n={n_bench}, \\kappa={ill_res['cond']:.1f}$)"),
        (axes[1], well_res, f"Ledoit-Wolf 收缩协方差 ($n={n_bench}, \\kappa={well_res['cond']:.1f}$)"),
    ]:
        f_star = res_pack["f_star"]
        for s in res_pack["solvers"]:
            f_arr = np.array(s.history["fun"])
            rel_gap = np.maximum((f_arr - f_star) / max(abs(f_star), 1.0), 1e-15)
            iters = np.arange(len(rel_gap))
            ax.semilogy(
                iters[:300],
                rel_gap[:300],
                linestyle=styles[s.method],
                color=colors[s.method],
                lw=2.0,
                label=f"{s.method} ({s.nit}步)",
            )
        ax.set_xlabel("迭代步数 $k$")
        ax.set_ylabel("相对目标函数误差 $(f(x_k)-f^*)/|f^*|$")
        ax.set_title(title)
        ax.set_ylim(1e-14, 10)
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_rp_convergence.pdf")
    fig.savefig(FIG_DIR / "fig2_rp_convergence.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 1C: Dimension Scaling (Runtime & Iterations across n)
    # ------------------------------------------------------------------
    scale_dims = [10, 30, 60, 90, min(120, r_csi.shape[1])]
    scale_records = []
    for n in scale_dims:
        cov_n, _ = ledoit_wolf_shrinkage(R_win[:, :n])
        prob = RiskParityProblem(cov_n)
        x0 = np.full(n, 1.0 / np.sqrt(np.sum(cov_n)))
        for fn, key in [
            (lambda p, x: gradient_descent(p.fun, p.grad, x, tol=1e-7, max_iter=1000, max_alpha_fn=p.max_feasible_step), "GD"),
            (lambda p, x: lbfgs(p.fun, p.grad, x, m=10, tol=1e-7, max_iter=400, max_alpha_fn=p.max_feasible_step), "L-BFGS"),
            (lambda p, x: bfgs(p.fun, p.grad, x, tol=1e-7, max_iter=400, max_alpha_fn=p.max_feasible_step), "BFGS"),
            (lambda p, x: damped_newton(p.fun, p.grad, p.hess, x, tol=1e-7, max_iter=80, max_alpha_fn=p.max_feasible_step), "Newton"),
            (lambda p, x: trust_region_steihaug(p.fun, p.grad, p.hess_vec, x, delta0=1.0, tol=1e-7, max_iter=150, is_feasible_fn=p.is_feasible, max_alpha_fn=p.max_feasible_step), "Trust-Region"),
        ]:
            r = fn(prob, x0)
            scale_records.append(
                {
                    "n": int(n),
                    "method": key,
                    "nit": int(r.nit),
                    "time_ms": float(r.elapsed_time * 1000.0),
                }
            )

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    method_order = ["GD", "L-BFGS", "BFGS", "Newton", "Trust-Region"]
    color_map = {
        "GD": "#7f7f7f",
        "L-BFGS": "#1f77b4",
        "BFGS": "#2ca02c",
        "Newton": "#d62728",
        "Trust-Region": "#9467bd",
    }
    for m in method_order:
        sub = [r for r in scale_records if r["method"] == m]
        axes[0].plot([r["n"] for r in sub], [r["nit"] for r in sub], "o-", color=color_map[m], lw=2, label=m)
        axes[1].semilogy([r["n"] for r in sub], [max(r["time_ms"], 0.05) for r in sub], "o-", color=color_map[m], lw=2, label=m)

    axes[0].set_xlabel("资产数量 $n$")
    axes[0].set_ylabel("收敛所需迭代步数")
    axes[0].set_title("不同资产维度下的收敛迭代步数对比")
    axes[0].legend()

    axes[1].set_xlabel("资产数量 $n$")
    axes[1].set_ylabel("CPU 运行时间 (ms，对数刻度)")
    axes[1].set_title("不同资产维度下的求解耗时对比")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_scaling.pdf")
    fig.savefig(FIG_DIR / "fig3_scaling.png", dpi=300)
    plt.close(fig)

    out = {
        "cond_records": cond_records,
        "ill_summary": ill_res["summary"],
        "ill_cond": ill_res["cond"],
        "well_summary": well_res["summary"],
        "well_cond": well_res["cond"],
        "scale_records": scale_records,
    }
    with open(REPORT_DIR / "exp1_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


if __name__ == "__main__":
    res = run_exp1()
    print("Exp1 finished. Ill-cond solvers:", json.dumps(res["ill_summary"], ensure_ascii=False, indent=2))
