"""Unit tests verifying hand-written optimization algorithms against SciPy references."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.alm_kkt import solve_constrained_mv_alm
from src.models import ConstrainedMeanVarianceProblem, RiskParityProblem
from src.optimizers import (
    bfgs,
    damped_newton,
    gradient_descent,
    lbfgs,
    trust_region_steihaug,
)


def _make_ill_conditioned_cov(n: int = 12, cond: float = 1e3, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eigs = np.geomspace(1.0 / cond, 1.0, n)
    cov = Q @ np.diag(eigs) @ Q.T
    return 0.5 * (cov + cov.T)


def test_risk_parity_solvers() -> None:
    cov = _make_ill_conditioned_cov(n=12, cond=500.0)
    prob = RiskParityProblem(cov)
    x0 = np.full(prob.n, 1.0)

    ref = minimize(prob.fun, x0, jac=prob.grad, hess=prob.hess, method="trust-ncg", options={"gtol": 1e-12})
    w_ref = prob.weights_from_x(ref.x)

    solvers = [
        gradient_descent(prob.fun, prob.grad, x0, tol=1e-7, max_iter=5000, max_alpha_fn=prob.max_feasible_step),
        bfgs(prob.fun, prob.grad, x0, tol=1e-8, max_iter=500, max_alpha_fn=prob.max_feasible_step),
        lbfgs(prob.fun, prob.grad, x0, m=10, tol=1e-8, max_iter=500, max_alpha_fn=prob.max_feasible_step),
        damped_newton(prob.fun, prob.grad, prob.hess, x0, tol=1e-9, max_iter=100, max_alpha_fn=prob.max_feasible_step),
        trust_region_steihaug(prob.fun, prob.grad, prob.hess_vec, x0, tol=1e-9, max_iter=200, is_feasible_fn=prob.is_feasible),
    ]

    for s in solvers:
        assert s.converged, f"{s.method} failed to converge (grad_norm={s.grad_norm})"
        w = prob.weights_from_x(s.x)
        rc = prob.risk_contributions(w)
        assert np.max(np.abs(rc - 1.0 / prob.n)) < 1e-5, f"{s.method} RC mismatch: {rc}"
        assert np.linalg.norm(w - w_ref) < 1e-5, f"{s.method} weight mismatch"
        print(f"[PASS] {s.method}: nit={s.nit}, time={s.elapsed_time*1000:.2f}ms, grad={s.grad_norm:.2e}")


def test_alm_kkt_constrained_mv() -> None:
    rng = np.random.default_rng(7)
    n = 15
    cov = _make_ill_conditioned_cov(n=n, cond=100.0, seed=7)
    mu = rng.uniform(0.02, 0.15, size=n)
    A = np.zeros((2, n))
    A[0, :] = 1.0
    A[1, :7] = 1.0
    b = np.array([1.0, 0.5])
    lb = np.zeros(n)
    ub = np.full(n, 0.20)

    prob = ConstrainedMeanVarianceProblem(cov, mu, risk_aversion_inv=0.3, A=A, b=b, lb=lb, ub=ub)
    w0 = np.full(n, 1.0 / n)

    ref = minimize(
        prob.fun,
        w0,
        jac=prob.grad,
        method="SLSQP",
        bounds=list(zip(lb, ub)),
        constraints=[{"type": "eq", "fun": lambda w: A @ w - b, "jac": lambda w: A}],
        options={"ftol": 1e-12, "maxiter": 500},
    )

    for m in ["lbfgs", "bfgs", "newton", "trust_region"]:
        res = solve_constrained_mv_alm(prob, w0=w0, inner_method=m, tol_kkt=1e-6)
        assert res.converged, f"ALM-{m} failed (max_kkt={res.max_kkt_residual})"
        assert abs(res.fun - ref.fun) < 1e-6, f"ALM-{m} obj diff {abs(res.fun - ref.fun)}"
        assert np.linalg.norm(res.w - ref.x) < 1e-4, f"ALM-{m} weight diff"
        print(f"[PASS] ALM-{m}: outer={res.outer_iters}, inner={res.total_inner_iters}, time={res.elapsed_time*1000:.2f}ms, kkt={res.max_kkt_residual:.2e}")

    res_gd = solve_constrained_mv_alm(prob, w0=w0, inner_method="gd", tol_kkt=1e-6)
    print(f"[INFO] ALM-gd: outer={res_gd.outer_iters}, inner={res_gd.total_inner_iters}, time={res_gd.elapsed_time*1000:.2f}ms, kkt={res_gd.max_kkt_residual:.2e}")


if __name__ == "__main__":
    test_risk_parity_solvers()
    test_alm_kkt_constrained_mv()
    print("All solver unit tests passed!")
