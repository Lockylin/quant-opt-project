"""Hand-written numerical optimization algorithms:
- Armijo Line Search Steepest Descent
- Damped Newton with modified Cholesky/shift safeguard
- BFGS (Full) and L-BFGS (Two-loop recursion)
- Trust-Region Newton with Steihaug-CG subproblem solver
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from .line_search import armijo_backtracking, strong_wolfe_line_search


@dataclass
class OptimizeResult:
    """Structured result and iteration trace for numerical optimizers."""

    x: np.ndarray
    fun: float
    grad_norm: float
    nit: int
    nfev: int
    ngev: int
    nhev: int
    elapsed_time: float
    converged: bool
    method: str
    history: Dict[str, List[float]] = field(default_factory=dict)


def _solve_spd_with_shift(H: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Solve H * p = -g using Cholesky, adding diagonal shift if H is not SPD."""
    n = H.shape[0]
    shift = 0.0
    for attempt in range(12):
        try:
            L = np.linalg.cholesky(H + shift * np.eye(n))
            y = np.linalg.solve(L, -g)
            return np.linalg.solve(L.T, y)
        except np.linalg.LinAlgError:
            diag_min = float(np.min(np.diag(H)))
            shift = max(1e-6, -diag_min + 1e-4) if attempt == 0 else shift * 10.0
    # Fallback to steepest descent direction if heavily singular.
    return -g


def gradient_descent(
    fun: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    tol: float = 1e-8,
    max_iter: int = 5000,
    max_alpha_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
) -> OptimizeResult:
    """Steepest descent with Armijo backtracking line search."""
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float, copy=True)
    fx = float(fun(x))
    gx = grad(x)
    nfev, ngev = 1, 1
    gnorm = float(np.linalg.norm(gx, ord=np.inf))

    hist: Dict[str, List[float]] = {
        "fun": [fx],
        "grad_norm": [gnorm],
        "time": [0.0],
        "step": [0.0],
    }

    alpha_init = 1.0
    for k in range(1, max_iter + 1):
        if gnorm <= tol:
            return OptimizeResult(x, fx, gnorm, k - 1, nfev, ngev, 0, time.perf_counter() - t0, True, "GD (Armijo)", hist)

        d = -gx
        alpha, fx_new, fe = armijo_backtracking(
            fun, x, d, fx, gx, alpha0=alpha_init, max_alpha_fn=max_alpha_fn
        )
        nfev += fe
        x = x + alpha * d
        fx = fx_new
        gx = grad(x)
        ngev += 1
        gnorm = float(np.linalg.norm(gx, ord=np.inf))

        # Adaptive initial step guess for next backtracking.
        alpha_init = min(10.0, max(1e-10, 2.0 * alpha))

        hist["fun"].append(fx)
        hist["grad_norm"].append(gnorm)
        hist["time"].append(time.perf_counter() - t0)
        hist["step"].append(alpha)

    return OptimizeResult(x, fx, gnorm, max_iter, nfev, ngev, 0, time.perf_counter() - t0, gnorm <= tol, "GD (Armijo)", hist)


def damped_newton(
    fun: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    hess: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    tol: float = 1e-8,
    max_iter: int = 200,
    max_alpha_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
) -> OptimizeResult:
    """Damped Newton method with modified Cholesky safeguard and Armijo line search."""
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float, copy=True)
    fx = float(fun(x))
    gx = grad(x)
    nfev, ngev, nhev = 1, 1, 0
    gnorm = float(np.linalg.norm(gx, ord=np.inf))

    hist: Dict[str, List[float]] = {
        "fun": [fx],
        "grad_norm": [gnorm],
        "time": [0.0],
        "step": [0.0],
    }

    for k in range(1, max_iter + 1):
        if gnorm <= tol:
            return OptimizeResult(x, fx, gnorm, k - 1, nfev, ngev, nhev, time.perf_counter() - t0, True, "Damped Newton", hist)

        Hx = hess(x)
        nhev += 1
        d = _solve_spd_with_shift(Hx, gx)
        if np.dot(gx, d) >= 0:
            d = -gx

        alpha, fx_new, fe = armijo_backtracking(
            fun, x, d, fx, gx, alpha0=1.0, max_alpha_fn=max_alpha_fn
        )
        nfev += fe
        x = x + alpha * d
        fx = fx_new
        gx = grad(x)
        ngev += 1
        gnorm = float(np.linalg.norm(gx, ord=np.inf))

        hist["fun"].append(fx)
        hist["grad_norm"].append(gnorm)
        hist["time"].append(time.perf_counter() - t0)
        hist["step"].append(alpha)

    return OptimizeResult(x, fx, gnorm, max_iter, nfev, ngev, nhev, time.perf_counter() - t0, gnorm <= tol, "Damped Newton", hist)


def bfgs(
    fun: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    tol: float = 1e-8,
    max_iter: int = 1000,
    max_alpha_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
) -> OptimizeResult:
    """Full BFGS quasi-Newton method with Strong Wolfe line search."""
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float, copy=True)
    n = x.size
    H_inv = np.eye(n, dtype=float)

    fx = float(fun(x))
    gx = grad(x)
    nfev, ngev = 1, 1
    gnorm = float(np.linalg.norm(gx, ord=np.inf))

    hist: Dict[str, List[float]] = {
        "fun": [fx],
        "grad_norm": [gnorm],
        "time": [0.0],
        "step": [0.0],
    }

    for k in range(1, max_iter + 1):
        if gnorm <= tol:
            return OptimizeResult(x, fx, gnorm, k - 1, nfev, ngev, 0, time.perf_counter() - t0, True, "BFGS", hist)

        d = -H_inv @ gx
        if np.dot(gx, d) >= 0:
            d = -gx
            H_inv = np.eye(n, dtype=float)

        alpha, fx_new, gx_new, fe, ge = strong_wolfe_line_search(
            fun, grad, x, d, fx, gx, alpha0=1.0, max_alpha_fn=max_alpha_fn
        )
        nfev += fe
        ngev += ge

        s = alpha * d
        y = gx_new - gx
        sy = float(np.dot(s, y))
        snorm = float(np.linalg.norm(s))
        ynorm = float(np.linalg.norm(y))

        # Curvature safeguard: update inverse Hessian only if s^T y is sufficiently positive.
        if sy > 1e-10 * snorm * ynorm:
            rho = 1.0 / sy
            I = np.eye(n, dtype=float)
            V = I - rho * np.outer(s, y)
            H_inv = V @ H_inv @ V.T + rho * np.outer(s, s)

        x = x + s
        fx = fx_new
        gx = gx_new
        gnorm = float(np.linalg.norm(gx, ord=np.inf))

        hist["fun"].append(fx)
        hist["grad_norm"].append(gnorm)
        hist["time"].append(time.perf_counter() - t0)
        hist["step"].append(alpha)

    return OptimizeResult(x, fx, gnorm, max_iter, nfev, ngev, 0, time.perf_counter() - t0, gnorm <= tol, "BFGS", hist)


def lbfgs(
    fun: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    m: int = 10,
    tol: float = 1e-8,
    max_iter: int = 1000,
    max_alpha_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
) -> OptimizeResult:
    """Limited-memory BFGS (two-loop recursion) with Strong Wolfe line search."""
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float, copy=True)
    fx = float(fun(x))
    gx = grad(x)
    nfev, ngev = 1, 1
    gnorm = float(np.linalg.norm(gx, ord=np.inf))

    s_hist: List[np.ndarray] = []
    y_hist: List[np.ndarray] = []
    rho_hist: List[float] = []

    hist: Dict[str, List[float]] = {
        "fun": [fx],
        "grad_norm": [gnorm],
        "time": [0.0],
        "step": [0.0],
    }

    for k in range(1, max_iter + 1):
        if gnorm <= tol:
            return OptimizeResult(x, fx, gnorm, k - 1, nfev, ngev, 0, time.perf_counter() - t0, True, f"L-BFGS (m={m})", hist)

        # Two-loop recursion to compute search direction d = -H_k * g_k.
        q = gx.copy()
        alphas = np.zeros(len(s_hist), dtype=float)
        for i in range(len(s_hist) - 1, -1, -1):
            alphas[i] = rho_hist[i] * float(np.dot(s_hist[i], q))
            q -= alphas[i] * y_hist[i]

        if s_hist:
            gamma_k = float(np.dot(s_hist[-1], y_hist[-1])) / max(float(np.dot(y_hist[-1], y_hist[-1])), 1e-16)
            r = gamma_k * q
        else:
            r = q

        for i in range(len(s_hist)):
            beta_i = rho_hist[i] * float(np.dot(y_hist[i], r))
            r += s_hist[i] * (alphas[i] - beta_i)

        d = -r
        if np.dot(gx, d) >= 0:
            d = -gx

        alpha, fx_new, gx_new, fe, ge = strong_wolfe_line_search(
            fun, grad, x, d, fx, gx, alpha0=1.0, max_alpha_fn=max_alpha_fn
        )
        nfev += fe
        ngev += ge

        s = alpha * d
        y = gx_new - gx
        sy = float(np.dot(s, y))
        if sy > 1e-10 * float(np.linalg.norm(s)) * float(np.linalg.norm(y)):
            if len(s_hist) >= m:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / sy)

        x = x + s
        fx = fx_new
        gx = gx_new
        gnorm = float(np.linalg.norm(gx, ord=np.inf))

        hist["fun"].append(fx)
        hist["grad_norm"].append(gnorm)
        hist["time"].append(time.perf_counter() - t0)
        hist["step"].append(alpha)

    return OptimizeResult(x, fx, gnorm, max_iter, nfev, ngev, 0, time.perf_counter() - t0, gnorm <= tol, f"L-BFGS (m={m})", hist)


def _steihaug_cg(
    g: np.ndarray,
    hess_vec: Callable[[np.ndarray], np.ndarray],
    delta: float,
    cg_tol: float,
    max_cg_iters: int,
) -> np.ndarray:
    """Truncated Steihaug-Toint CG for Trust-Region quadratic subproblem:
    min g^T p + 0.5 p^T H p   s.t.  ||p||_2 <= delta.
    """
    n = g.size
    z = np.zeros(n, dtype=float)
    r = g.copy()
    d = -r
    if np.linalg.norm(r) <= cg_tol:
        return z

    def _to_boundary(z_cur: np.ndarray, d_cur: np.ndarray) -> np.ndarray:
        dd = float(np.dot(d_cur, d_cur))
        zd = float(np.dot(z_cur, d_cur))
        zz = float(np.dot(z_cur, z_cur))
        disc = max(0.0, zd * zd - dd * (zz - delta * delta))
        tau = (-zd + np.sqrt(disc)) / max(dd, 1e-18)
        return z_cur + tau * d_cur

    for _ in range(max_cg_iters):
        Hd = hess_vec(d)
        dHd = float(np.dot(d, Hd))
        if dHd <= 0:
            # Non-positive curvature encountered: move to trust-region boundary.
            return _to_boundary(z, d)

        rr = float(np.dot(r, r))
        alpha = rr / dHd
        z_next = z + alpha * d
        if np.linalg.norm(z_next) >= delta:
            return _to_boundary(z, d)

        z = z_next
        r_next = r + alpha * Hd
        if np.linalg.norm(r_next) <= cg_tol:
            return z

        beta = float(np.dot(r_next, r_next)) / rr
        d = -r_next + beta * d
        r = r_next

    return z


def trust_region_steihaug(
    fun: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    hess_vec: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x0: np.ndarray,
    delta0: float = 1.0,
    delta_max: float = 100.0,
    eta: float = 0.15,
    tol: float = 1e-8,
    max_iter: int = 400,
    is_feasible_fn: Optional[Callable[[np.ndarray], bool]] = None,
    max_alpha_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
) -> OptimizeResult:
    """Trust-Region Newton method solved via Steihaug-CG (Nocedal & Wright Alg. 4.1 + 7.2)."""
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float, copy=True)
    n = x.size
    fx = float(fun(x))
    gx = grad(x)
    nfev, ngev, nhev = 1, 1, 0
    gnorm = float(np.linalg.norm(gx, ord=np.inf))
    delta = float(delta0)

    hist: Dict[str, List[float]] = {
        "fun": [fx],
        "grad_norm": [gnorm],
        "time": [0.0],
        "step": [delta],
    }

    for k in range(1, max_iter + 1):
        if gnorm <= tol:
            return OptimizeResult(x, fx, gnorm, k - 1, nfev, ngev, nhev, time.perf_counter() - t0, True, "Trust-Region (Steihaug)", hist)

        g2 = float(np.linalg.norm(gx))
        cg_tol = min(0.5, np.sqrt(g2)) * g2
        hv_calls = 0

        def _hv(v: np.ndarray) -> np.ndarray:
            nonlocal hv_calls
            hv_calls += 1
            return hess_vec(x, v)

        p = _steihaug_cg(gx, _hv, delta, cg_tol=cg_tol, max_cg_iters=max(2 * n, 20))
        nhev += 1  # Count one outer Hessian operator cycle per TR step.

        # Fraction-to-boundary safeguard for open positivity domains (e.g. log-barrier x > 0).
        if max_alpha_fn is not None:
            alpha_cap = max_alpha_fn(x, p)
            if np.isfinite(alpha_cap) and alpha_cap <= 1.0:
                p = 0.95 * alpha_cap * p

        x_cand = x + p
        if is_feasible_fn is not None and not is_feasible_fn(x_cand):
            # Reject infeasible step crossing log-barrier boundary and shrink trust radius.
            delta = 0.25 * float(np.linalg.norm(p))
            hist["fun"].append(fx)
            hist["grad_norm"].append(gnorm)
            hist["time"].append(time.perf_counter() - t0)
            hist["step"].append(delta)
            if delta < 1e-15:
                break
            continue

        f_cand = float(fun(x_cand))
        nfev += 1
        Hp = hess_vec(x, p)
        pred_red = -(float(np.dot(gx, p)) + 0.5 * float(np.dot(p, Hp)))
        act_red = fx - f_cand
        rho = act_red / pred_red if pred_red > 1e-18 else -1.0

        p_norm = float(np.linalg.norm(p))
        if rho < 0.25:
            delta = 0.25 * p_norm
        elif rho > 0.75 and abs(p_norm - delta) <= 1e-6 * max(1.0, delta):
            delta = min(2.0 * delta, delta_max)

        if rho > eta:
            x = x_cand
            fx = f_cand
            gx = grad(x)
            ngev += 1
            gnorm = float(np.linalg.norm(gx, ord=np.inf))

        hist["fun"].append(fx)
        hist["grad_norm"].append(gnorm)
        hist["time"].append(time.perf_counter() - t0)
        hist["step"].append(delta)

        if delta < 1e-15:
            break

    return OptimizeResult(x, fx, gnorm, max_iter, nfev, ngev, nhev, time.perf_counter() - t0, gnorm <= tol, "Trust-Region (Steihaug)", hist)
