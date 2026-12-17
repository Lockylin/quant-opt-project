"""Least-squares factor risk models and covariance shrinkage estimators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class CovarianceDiagnostics:
    """Summary diagnostics of an estimated covariance matrix."""

    cov: np.ndarray
    cond_number: float
    min_eig: float
    max_eig: float


def analyze_covariance(cov: np.ndarray) -> CovarianceDiagnostics:
    """Symmetrize covariance matrix and compute condition number and extreme eigenvalues."""
    sym_cov = 0.5 * (cov + cov.T)
    eigs = np.linalg.eigvalsh(sym_cov)
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])
    cond = float(max_eig / max(min_eig, 1e-12)) if min_eig > 0 else float("inf")
    return CovarianceDiagnostics(cov=sym_cov, cond_number=cond, min_eig=min_eig, max_eig=max_eig)


def sample_covariance(returns: np.ndarray, annualize: int = 252) -> np.ndarray:
    """Compute annualized sample covariance matrix from T x n return matrix."""
    cov = np.cov(returns, rowvar=False, ddof=1)
    return 0.5 * (cov + cov.T) * annualize


def ledoit_wolf_shrinkage(returns: np.ndarray, annualize: int = 252) -> Tuple[np.ndarray, float]:
    """Analytical Ledoit-Wolf linear shrinkage toward scaled identity matrix.

    Returns (shrunk_annualized_cov, optimal_shrinkage_intensity).
    """
    X = returns - np.mean(returns, axis=0, keepdims=True)
    T, n = X.shape
    S = (X.T @ X) / T
    mu_target = np.trace(S) / n
    F = mu_target * np.eye(n)

    # Squared Frobenius distance between sample covariance and target.
    delta = np.sum((S - F) ** 2)
    if delta < 1e-16:
        return 0.5 * (S + S.T) * annualize, 0.0

    # Asymptotic variance estimate of sample covariance entries.
    X2 = X ** 2
    phi_mat = (X2.T @ X2) / T - S ** 2
    phi = np.sum(phi_mat)
    shrinkage = float(np.clip(phi / (T * delta), 0.0, 1.0))

    cov_shrunk = (1.0 - shrinkage) * S + shrinkage * F
    cov_shrunk = 0.5 * (cov_shrunk + cov_shrunk.T) * annualize
    return cov_shrunk, shrinkage


def ridge_factor_covariance(
    asset_returns: np.ndarray,
    factor_returns: np.ndarray,
    ridge_lambda: float = 1e-3,
    annualize: int = 252,
    include_intercept: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate factor loadings via Ridge Least Squares and construct factor covariance.

    Solves min_B 0.5 ||R - F B^T||_F^2 + 0.5 * ridge_lambda ||B||_F^2.
    Returns (annualized_factor_cov, loadings_B, specific_variances).
    """
    T, n = asset_returns.shape
    F = np.asarray(factor_returns, dtype=float)
    R = np.asarray(asset_returns, dtype=float)

    if include_intercept:
        F_design = np.column_stack([np.ones(T), F])
        reg = np.diag([0.0] + [ridge_lambda] * F.shape[1])
    else:
        F_design = F
        reg = ridge_lambda * np.eye(F.shape[1])

    # Closed-form Ridge Least Squares normal equation.
    lhs = F_design.T @ F_design + reg
    rhs = F_design.T @ R
    coef = np.linalg.solve(lhs, rhs)  # shape (K_eff, n)

    residuals = R - F_design @ coef
    B = coef[1:, :].T if include_intercept else coef.T  # shape (n, K)

    cov_F = np.cov(F, rowvar=False, ddof=1)
    if np.ndim(cov_F) == 0:
        cov_F = np.array([[float(cov_F)]])

    spec_var = np.var(residuals, axis=0, ddof=1)
    # Guard against numerical zero idiosyncratic variance.
    spec_var = np.maximum(spec_var, 1e-8)

    cov = B @ cov_F @ B.T + np.diag(spec_var)
    cov = 0.5 * (cov + cov.T) * annualize
    return cov, B, spec_var * annualize


def ridge_index_tracking(
    asset_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    ridge_lambda: float = 1e-4,
) -> np.ndarray:
    """Closed-form Ridge Least Squares weights for unconstrained index tracking."""
    R = np.asarray(asset_returns, dtype=float)
    y = np.asarray(benchmark_returns, dtype=float)
    _, n = R.shape
    w = np.linalg.solve(R.T @ R + ridge_lambda * np.eye(n), R.T @ y)
    return w
