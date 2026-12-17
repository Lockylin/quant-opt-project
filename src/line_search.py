"""Line search routines: Armijo backtracking and Strong Wolfe line search."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np


def armijo_backtracking(
    fun: Callable[[np.ndarray], float],
    x: np.ndarray,
    d: np.ndarray,
    fx: float,
    gx: np.ndarray,
    alpha0: float = 1.0,
    c1: float = 1e-4,
    beta: float = 0.5,
    max_alpha_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    max_backtracks: int = 60,
) -> Tuple[float, float, int]:
    """Armijo backtracking line search with optional domain feasibility cap.

    Returns (alpha, f_new, n_fun_evals).
    """
    alpha = float(alpha0)
    if max_alpha_fn is not None:
        alpha_cap = max_alpha_fn(x, d)
        if np.isfinite(alpha_cap):
            alpha = min(alpha, 0.99 * alpha_cap)

    slope = float(np.dot(gx, d))
    nfev = 0
    for _ in range(max_backtracks):
        x_new = x + alpha * d
        f_new = float(fun(x_new))
        nfev += 1
        if np.isfinite(f_new) and f_new <= fx + c1 * alpha * slope:
            return alpha, f_new, nfev
        alpha *= beta

    return alpha, float(fun(x + alpha * d)), nfev + 1


def _zoom(
    fun: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    d: np.ndarray,
    fx: float,
    slope0: float,
    alo: float,
    ahi: float,
    flo: float,
    c1: float,
    c2: float,
    max_zoom: int = 20,
) -> Tuple[float, float, np.ndarray, int, int]:
    """Bisection zoom phase for Strong Wolfe conditions (Nocedal & Wright Alg. 3.6)."""
    nfev = 0
    ngev = 0
    for _ in range(max_zoom):
        aj = 0.5 * (alo + ahi)
        xj = x + aj * d
        fj = float(fun(xj))
        nfev += 1
        if not np.isfinite(fj) or fj > fx + c1 * aj * slope0 or fj >= flo:
            ahi = aj
        else:
            gj = grad(xj)
            ngev += 1
            slope_j = float(np.dot(gj, d))
            if abs(slope_j) <= -c2 * slope0:
                return aj, fj, gj, nfev, ngev
            if slope_j * (ahi - alo) >= 0:
                ahi = alo
            alo = aj
            flo = fj

    x_end = x + alo * d
    return alo, flo, grad(x_end), nfev, ngev + 1


def strong_wolfe_line_search(
    fun: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    d: np.ndarray,
    fx: float,
    gx: np.ndarray,
    alpha0: float = 1.0,
    c1: float = 1e-4,
    c2: float = 0.9,
    max_alpha_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    max_iters: int = 25,
) -> Tuple[float, float, np.ndarray, int, int]:
    """Strong Wolfe line search (Nocedal & Wright Alg. 3.5) with domain safeguard.

    Returns (alpha, f_new, g_new, nfev, ngev).
    """
    alpha_max = np.inf
    if max_alpha_fn is not None:
        cap = max_alpha_fn(x, d)
        if np.isfinite(cap):
            alpha_max = 0.99 * cap

    alpha_prev = 0.0
    f_prev = fx
    alpha = min(float(alpha0), alpha_max)
    slope0 = float(np.dot(gx, d))
    nfev = 0
    ngev = 0

    for i in range(1, max_iters + 1):
        x_new = x + alpha * d
        f_new = float(fun(x_new))
        nfev += 1

        if not np.isfinite(f_new) or f_new > fx + c1 * alpha * slope0 or (i > 1 and f_new >= f_prev):
            a_star, f_star, g_star, zfev, zgev = _zoom(
                fun, grad, x, d, fx, slope0, alpha_prev, alpha, f_prev, c1, c2
            )
            return a_star, f_star, g_star, nfev + zfev, ngev + zgev

        g_new = grad(x_new)
        ngev += 1
        slope_new = float(np.dot(g_new, d))
        if abs(slope_new) <= -c2 * slope0:
            return alpha, f_new, g_new, nfev, ngev

        if slope_new >= 0:
            a_star, f_star, g_star, zfev, zgev = _zoom(
                fun, grad, x, d, fx, slope0, alpha, alpha_prev, f_new, c1, c2
            )
            return a_star, f_star, g_star, nfev + zfev, ngev + zgev

        alpha_prev = alpha
        f_prev = f_new
        if alpha >= alpha_max * 0.999:
            return alpha, f_new, g_new, nfev, ngev
        alpha = min(2.0 * alpha, alpha_max)

    x_fin = x + alpha * d
    return alpha, float(fun(x_fin)), grad(x_fin), nfev + 1, ngev + 1
