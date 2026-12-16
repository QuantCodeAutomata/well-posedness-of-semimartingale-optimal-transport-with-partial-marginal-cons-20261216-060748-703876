"""Euler-Maruyama simulation of Markov feedback SDEs dX = alpha(t,X) dt + sqrt(beta(t,X)) dW (74)/(89).

Coefficients live on the PDE grid (alpha, beta arrays of shape (P, steps, N)); the coefficient
of PDE step n of interval p is used on the corresponding part of that interval and
interpolated linearly in x. Several models can be driven by the same Brownian increments
(common-noise coupling used in the bicausal couplings of Section 3.3).
"""

from collections.abc import Callable, Sequence

import numpy as np

from src.hjb_solver import Problem

Fields = tuple[np.ndarray, np.ndarray]  # (alpha, beta), each (P, steps, N)
Observer = Callable[[float, float, list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], float], None]


def feedback_at(problem: Problem, fields: Fields, p: int, k: int, sde_steps: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Feedback coefficients at SDE step k of interval p, evaluated at the states ``x``."""
    n = min(int(k * problem.steps // sde_steps), problem.steps - 1)
    return np.interp(x, problem.x, fields[0][p, n]), np.interp(x, problem.x, fields[1][p, n])


def simulate(
    problem: Problem,
    models: Sequence[Fields],
    sde_steps_per_interval: int,
    n_paths: int,
    seed: int,
    observer: Observer | None = None,
    noise: Callable[[int, int, float], np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Simulate all ``models`` from x0 with common Brownian increments; return the terminal states.

    ``observer(t_left, t_right, x_left, x_right, alpha_left, beta_left, dt)`` is called after every
    step with lists indexed by model. ``noise(p, k, dt)`` may replace the Gaussian increments
    (used to test adaptedness); by default they are drawn from ``default_rng(seed)``.
    """
    rng = np.random.default_rng(seed)
    x = [np.full(n_paths, problem.x[problem.x0_index]) for _ in models]
    edges = np.concatenate([[0.0], problem.maturities])
    for p in range(problem.P):
        dt = (edges[p + 1] - edges[p]) / sde_steps_per_interval
        for k in range(sde_steps_per_interval):
            dw = noise(p, k, dt) if noise is not None else np.sqrt(dt) * rng.standard_normal(n_paths)
            coeffs = [feedback_at(problem, f, p, k, sde_steps_per_interval, xi) for f, xi in zip(models, x)]
            x_new = [xi + a * dt + np.sqrt(b) * dw for xi, (a, b) in zip(x, coeffs)]
            if observer is not None:
                observer(edges[p] + k * dt, edges[p] + (k + 1) * dt, x, x_new, [c[0] for c in coeffs], [c[1] for c in coeffs], dt)
            x = x_new
    return x


def strong_refinement_errors(problem: Problem, fields: Fields, levels: Sequence[int], n_paths: int, seed: int) -> dict:
    """Strong error of Euler solutions of one feedback SDE driven by a common Brownian motion (Corollary 3.3).

    ``levels`` are Euler steps per maturity interval; the last (finest) level is the reference and every
    level must divide it. Coarse increments are sums of the finest increments, so all levels follow the
    same Brownian path. Returns, per coarse level, the root-mean-square over paths of sup_t |X^level - X^ref|
    over the coarse nodes and of the terminal error.
    """
    fine = levels[-1]
    if any(fine % lv for lv in levels):
        raise ValueError("every level must divide the finest level")
    rng = np.random.default_rng(seed)
    edges = np.concatenate([[0.0], problem.maturities])
    incr = [np.sqrt((edges[p + 1] - edges[p]) / fine) * rng.standard_normal((fine, n_paths)) for p in range(problem.P)]

    def run(level: int) -> np.ndarray:
        r = fine // level
        nodes: list[np.ndarray] = []

        def noise(p: int, k: int, dt: float) -> np.ndarray:
            return incr[p][k * r:(k + 1) * r].sum(axis=0)

        def observe(t0: float, t1: float, xl: list, xr: list, al: list, bl: list, dt: float) -> None:
            nodes.append(xr[0].copy())

        simulate(problem, [fields], level, n_paths, seed, observer=observe, noise=noise)
        return np.stack(nodes).reshape(problem.P, level, n_paths)

    ref = run(fine)
    out: dict = {}
    for lv in levels[:-1]:
        r = fine // lv
        x = run(lv)
        diff = x - ref[:, r - 1::r, :]
        out[lv] = {"rms_sup_error": float(np.sqrt(np.mean(np.max(diff**2, axis=(0, 1))))),
                   "rms_terminal_error": float(np.sqrt(np.mean(diff[-1, -1] ** 2)))}
    return out


def coupled_aw2_cost(problem: Problem, fields_n: Fields, fields: Fields, steps_per_interval: int, n_paths: int, seed: int) -> dict:
    """Cost of the bicausal coupling Law(X^n, X) of the feedback SDEs (89) driven by one Brownian motion.

    Returns Monte Carlo estimates of the AW_2 upper bound E[int ||sigma^n - sigma||^2 dt] +
    E[(int |alpha^n - alpha| dt)^2] (Definition 3.2, eq. (97)), of J_n = E[int (|d alpha|^2 + ||d sigma||^2) dt]
    (eq. (100)), of E[sup_t |X^n_t - X_t|^2] (eq. (96)) and of the coupled squared distances at the maturities.
    """
    n_p = problem.P
    state = {"sig2": np.zeros(n_paths), "alpha_abs": np.zeros(n_paths), "alpha2": np.zeros(n_paths),
             "sup": np.zeros(n_paths), "maturity": [], "count": 0}
    total_steps = n_p * steps_per_interval

    def observe(t0: float, t1: float, xl: list, xr: list, al: list, bl: list, dt: float) -> None:
        ds = np.sqrt(bl[0]) - np.sqrt(bl[1])
        da = al[0] - al[1]
        state["sig2"] += ds**2 * dt
        state["alpha_abs"] += np.abs(da) * dt
        state["alpha2"] += da**2 * dt
        state["sup"] = np.maximum(state["sup"], np.abs(xr[0] - xr[1]))
        state["count"] += 1
        if state["count"] % steps_per_interval == 0:
            state["maturity"].append(float(np.mean((xr[0] - xr[1]) ** 2)))

    simulate(problem, [fields_n, fields], steps_per_interval, n_paths, seed, observer=observe)
    assert state["count"] == total_steps
    return {
        "aw2_squared_cost": float(np.mean(state["sig2"]) + np.mean(state["alpha_abs"] ** 2)),
        "J_n": float(np.mean(state["sig2"] + state["alpha2"])),
        "E_sup_sq_distance": float(np.mean(state["sup"] ** 2)),
        "coupled_sq_distance_at_maturities": state["maturity"],
    }
