"""Augmented Lagrangian Method (PHR) with KKT residual monitoring for constrained MV."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .models import ConstrainedMeanVarianceProblem
from .optimizers import (
    OptimizeResult,
    bfgs,
    damped_newton,
    gradient_descent,
    lbfgs,
    trust_region_steihaug,
)


@dataclass
class ALMResult:
    """Result and outer KKT convergence trace of the Augmented Lagrangian solver."""

    w: np.ndarray
    fun: float
    nu: np.ndarray
    eta_low: np.ndarray
    eta_high: np.ndarray
    outer_iters: int
    total_inner_iters: int
    elapsed_time: float
    converged: bool
    inner_method: str
    max_kkt_residual: float
    history: Dict[str, List[float]] = field(default_factory=dict)


def solve_constrained_mv_alm(
    problem: ConstrainedMeanVarianceProblem,
    w0: Optional[np.ndarray] = None,
    inner_method: str = "lbfgs",
    tol_kkt: float = 1e-6,
    rho0: float = 10.0,
    rho_mult: float = 4.0,
    rho_max: float = 1e8,
    max_outer: int = 35,
) -> ALMResult:
    """Solve constrained Mean-Variance portfolio problem via PHR Augmented Lagrangian.

    Inner unconstrained smooth (C^1, piecewise C^2) subproblem is solved by one of:
    {'gd', 'bfgs', 'lbfgs', 'newton', 'trust_region'}.
    """
    t0 = time.perf_counter()
    n = problem.n
    m_eq = problem.A.shape[0]

    w = np.full(n, 1.0 / n, dtype=float) if w0 is None else np.array(w0, dtype=float, copy=True)
    nu = np.zeros(m_eq, dtype=float)
    eta_low = np.zeros(n, dtype=float)
    eta_high = np.zeros(n, dtype=float)
    rho = float(rho0)

    kkt0 = problem.kkt_residuals(w, nu, eta_low, eta_high)
    hist: Dict[str, List[float]] = {
        "primal_eq": [kkt0.primal_eq],
        "primal_ineq": [kkt0.primal_ineq],
        "dual_stationarity": [kkt0.dual_stationarity],
        "complementarity": [kkt0.complementarity],
        "max_kkt": [kkt0.max_residual],
        "fun": [problem.fun(w)],
        "rho": [rho],
    }

    total_inner = 0
    for k in range(1, max_outer + 1):
        # Define PHR augmented Lagrangian subproblem for current multipliers and rho.
        def _sub_fun(x: np.ndarray) -> float:
            eq = problem.A @ x - problem.b
            t_low = np.maximum(0.0, eta_low + rho * (problem.lb - x))
            t_high = np.maximum(0.0, eta_high + rho * (x - problem.ub))
            val = (
                problem.fun(x)
                + float(np.dot(nu, eq))
                + 0.5 * rho * float(np.dot(eq, eq))
                + 0.5 / rho * (float(np.dot(t_low, t_low) - np.dot(eta_low, eta_low)))
                + 0.5 / rho * (float(np.dot(t_high, t_high) - np.dot(eta_high, eta_high)))
            )
            return float(val)

        def _sub_grad(x: np.ndarray) -> np.ndarray:
            eq = problem.A @ x - problem.b
            t_low = np.maximum(0.0, eta_low + rho * (problem.lb - x))
            t_high = np.maximum(0.0, eta_high + rho * (x - problem.ub))
            return problem.grad(x) + problem.A.T @ (nu + rho * eq) - t_low + t_high

        def _sub_hess(x: np.ndarray) -> np.ndarray:
            act_low = (eta_low + rho * (problem.lb - x)) > 0.0
            act_high = (eta_high + rho * (x - problem.ub)) > 0.0
            return (
                problem.cov
                + rho * (problem.A.T @ problem.A)
                + rho * np.diag(act_low.astype(float) + act_high.astype(float))
            )

        def _sub_hess_vec(x: np.ndarray, v: np.ndarray) -> np.ndarray:
            act_low = ((eta_low + rho * (problem.lb - x)) > 0.0).astype(float)
            act_high = ((eta_high + rho * (x - problem.ub)) > 0.0).astype(float)
            return (
                problem.cov @ v
                + rho * (problem.A.T @ (problem.A @ v))
                + rho * (act_low + act_high) * v
            )

        # Adaptive inner tolerance tightened as outer KKT residual decreases.
        inner_tol = max(1e-10, min(1e-3, 0.1 * hist["max_kkt"][-1]))
        if inner_method == "gd":
            res: OptimizeResult = gradient_descent(_sub_fun, _sub_grad, w, tol=inner_tol, max_iter=600)
        elif inner_method == "bfgs":
            res = bfgs(_sub_fun, _sub_grad, w, tol=inner_tol, max_iter=400)
        elif inner_method == "lbfgs":
            res = lbfgs(_sub_fun, _sub_grad, w, m=10, tol=inner_tol, max_iter=400)
        elif inner_method == "newton":
            res = damped_newton(_sub_fun, _sub_grad, _sub_hess, w, tol=inner_tol, max_iter=80)
        elif inner_method == "trust_region":
            res = trust_region_steihaug(
                _sub_fun, _sub_grad, _sub_hess_vec, w, delta0=1.0, tol=inner_tol, max_iter=150
            )
        else:
            raise ValueError(f"Unknown inner_method: {inner_method}")

        w = res.x
        total_inner += res.nit

        # Dual multiplier updates matching KKT complementarity.
        nu = nu + rho * (problem.A @ w - problem.b)
        eta_low = np.maximum(0.0, eta_low + rho * (problem.lb - w))
        eta_high = np.maximum(0.0, eta_high + rho * (w - problem.ub))

        kkt = problem.kkt_residuals(w, nu, eta_low, eta_high)
        hist["primal_eq"].append(kkt.primal_eq)
        hist["primal_ineq"].append(kkt.primal_ineq)
        hist["dual_stationarity"].append(kkt.dual_stationarity)
        hist["complementarity"].append(kkt.complementarity)
        hist["max_kkt"].append(kkt.max_residual)
        hist["fun"].append(problem.fun(w))
        hist["rho"].append(rho)

        if kkt.max_residual <= tol_kkt:
            return ALMResult(
                w=w,
                fun=problem.fun(w),
                nu=nu,
                eta_low=eta_low,
                eta_high=eta_high,
                outer_iters=k,
                total_inner_iters=total_inner,
                elapsed_time=time.perf_counter() - t0,
                converged=True,
                inner_method=inner_method,
                max_kkt_residual=kkt.max_residual,
                history=hist,
            )

        # Increase penalty only if feasibility progress is insufficient.
        prev_feas = max(hist["primal_eq"][-2], hist["primal_ineq"][-2])
        curr_feas = max(kkt.primal_eq, kkt.primal_ineq)
        if curr_feas > 0.25 * prev_feas:
            rho = min(rho * rho_mult, rho_max)

    return ALMResult(
        w=w,
        fun=problem.fun(w),
        nu=nu,
        eta_low=eta_low,
        eta_high=eta_high,
        outer_iters=max_outer,
        total_inner_iters=total_inner,
        elapsed_time=time.perf_counter() - t0,
        converged=hist["max_kkt"][-1] <= tol_kkt,
        inner_method=inner_method,
        max_kkt_residual=hist["max_kkt"][-1],
        history=hist,
    )
