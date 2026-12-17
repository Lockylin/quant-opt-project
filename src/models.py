"""Mathematical optimization models for quantitative portfolio construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


class RiskParityProblem:
    """Convex log-barrier formulation (Spinu 2013) of Equal/Budgeted Risk Contribution.

    Minimizes:
        f(x) = 0.5 * x^T Sigma x - sum_i b_i ln(x_i),   x > 0
    Optimal portfolio weights are w* = x* / sum(x*).
    """

    def __init__(self, cov: np.ndarray, budgets: Optional[np.ndarray] = None) -> None:
        self.cov = 0.5 * (np.asarray(cov, dtype=float) + np.asarray(cov, dtype=float).T)
        self.n = self.cov.shape[0]
        if budgets is None:
            self.budgets = np.full(self.n, 1.0 / self.n, dtype=float)
        else:
            b = np.asarray(budgets, dtype=float)
            if np.any(b <= 0):
                raise ValueError("Risk budgets must be strictly positive.")
            self.budgets = b / np.sum(b)

    def is_feasible(self, x: np.ndarray) -> bool:
        return bool(np.all(x > 1e-15))

    def max_feasible_step(self, x: np.ndarray, d: np.ndarray) -> float:
        """Largest step alpha > 0 such that x + alpha * d > 0."""
        neg = d < -1e-16
        if not np.any(neg):
            return np.inf
        return float(np.min(-x[neg] / d[neg]))

    def fun(self, x: np.ndarray) -> float:
        if not self.is_feasible(x):
            return np.inf
        return float(0.5 * x @ (self.cov @ x) - np.dot(self.budgets, np.log(x)))

    def grad(self, x: np.ndarray) -> np.ndarray:
        return self.cov @ x - self.budgets / x

    def hess(self, x: np.ndarray) -> np.ndarray:
        return self.cov + np.diag(self.budgets / (x ** 2))

    def hess_vec(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        return self.cov @ v + (self.budgets / (x ** 2)) * v

    @staticmethod
    def weights_from_x(x: np.ndarray) -> np.ndarray:
        return x / np.sum(x)

    def risk_contributions(self, w: np.ndarray) -> np.ndarray:
        """Return relative risk contribution RC_i summing to 1."""
        marginal = self.cov @ w
        total_var = float(w @ marginal)
        if total_var <= 0:
            return np.zeros_like(w)
        return (w * marginal) / total_var


@dataclass
class KKTResiduals:
    """KKT optimality residuals for constrained Mean-Variance portfolio problem."""

    primal_eq: float
    primal_ineq: float
    dual_stationarity: float
    complementarity: float

    @property
    def max_residual(self) -> float:
        return max(self.primal_eq, self.primal_ineq, self.dual_stationarity, self.complementarity)


class ConstrainedMeanVarianceProblem:
    """Constrained Mean-Variance optimization problem.

    Minimizes:
        f0(w) = 0.5 * w^T Sigma w - risk_aversion_inv * mu^T w
    Subject to:
        A w = b
        lb <= w <= ub
    """

    def __init__(
        self,
        cov: np.ndarray,
        mu: np.ndarray,
        risk_aversion_inv: float = 0.5,
        A: Optional[np.ndarray] = None,
        b: Optional[np.ndarray] = None,
        lb: Optional[np.ndarray] = None,
        ub: Optional[np.ndarray] = None,
    ) -> None:
        self.cov = 0.5 * (np.asarray(cov, dtype=float) + np.asarray(cov, dtype=float).T)
        self.mu = np.asarray(mu, dtype=float)
        self.n = self.cov.shape[0]
        self.gamma = float(risk_aversion_inv)

        if A is None:
            self.A = np.ones((1, self.n), dtype=float)
            self.b = np.array([1.0], dtype=float)
        else:
            self.A = np.atleast_2d(np.asarray(A, dtype=float))
            self.b = np.atleast_1d(np.asarray(b, dtype=float))

        self.lb = np.zeros(self.n, dtype=float) if lb is None else np.asarray(lb, dtype=float)
        self.ub = np.ones(self.n, dtype=float) if ub is None else np.asarray(ub, dtype=float)

    def fun(self, w: np.ndarray) -> float:
        return float(0.5 * w @ (self.cov @ w) - self.gamma * np.dot(self.mu, w))

    def grad(self, w: np.ndarray) -> np.ndarray:
        return self.cov @ w - self.gamma * self.mu

    def kkt_residuals(
        self,
        w: np.ndarray,
        nu: np.ndarray,
        eta_low: np.ndarray,
        eta_high: np.ndarray,
    ) -> KKTResiduals:
        """Compute L-infinity norms of the four KKT conditions."""
        eq_res = float(np.linalg.norm(self.A @ w - self.b, ord=np.inf))
        ineq_res = float(
            max(
                0.0,
                np.max(self.lb - w),
                np.max(w - self.ub),
            )
        )
        grad_L = self.grad(w) + self.A.T @ nu - eta_low + eta_high
        dual_res = float(np.linalg.norm(grad_L, ord=np.inf))
        comp_low = float(np.linalg.norm(eta_low * (self.lb - w), ord=np.inf))
        comp_high = float(np.linalg.norm(eta_high * (w - self.ub), ord=np.inf))
        return KKTResiduals(
            primal_eq=eq_res,
            primal_ineq=ineq_res,
            dual_stationarity=dual_res,
            complementarity=max(comp_low, comp_high),
        )
