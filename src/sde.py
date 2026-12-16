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
