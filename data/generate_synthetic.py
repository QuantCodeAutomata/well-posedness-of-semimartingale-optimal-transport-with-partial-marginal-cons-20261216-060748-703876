"""Synthetic inputs of the experiments: reference option prices and a path-dependent law.

The paper has no data; calibration targets come from a Black-Scholes reference model with a
piecewise-constant volatility (log-price coordinates, zero rates), as suggested for the
numerical use of the dual formulation (Section 3.1, Remark 3.1).
"""

import numpy as np
from scipy.stats import norm

from src import config


def bs_put_price(strike: float, total_variance: float, x0: float = 0.0) -> float:
    """Black-Scholes put price E[(K - e^{X_t})^+] with X a log-martingale and Var = total_variance."""
    s0 = np.exp(x0)
    sd = np.sqrt(total_variance)
    d1 = (np.log(s0 / strike) + 0.5 * total_variance) / sd
    d2 = d1 - sd
    return float(strike * norm.cdf(-d2) - s0 * norm.cdf(-d1))


def reference_prices(
    strikes: tuple[float, ...] | None = None,
    maturities: tuple[float, ...] | None = None,
    sigmas: tuple[float, ...] | None = None,
    x0: float | None = None,
) -> np.ndarray:
    """Put prices pi_{i(p,m)} of the reference model, array of shape (P, M)."""
    strikes = config.STRIKES if strikes is None else strikes
    maturities = config.MATURITIES if maturities is None else maturities
    sigmas = config.SIGMA_REF if sigmas is None else sigmas
    x0 = config.X0 if x0 is None else x0
    if len(sigmas) != len(maturities):
        raise ValueError("one volatility per maturity interval is required")
    edges = np.concatenate([[0.0], maturities])
    total_var = np.cumsum(np.asarray(sigmas) ** 2 * np.diff(edges))
    return np.array([[bs_put_price(k, v, x0) for k in strikes] for v in total_var])


def simulate_path_dependent_law(
    n_paths: int, n_steps: int, horizon: float, seed: int, return_paths: bool = False
) -> dict:
    """Euler-Maruyama simulation of a non-Markovian semimartingale law P (Section 1).

    dX_t = alpha_t dt + sqrt(beta_t) dW_t with characteristics that depend on the past:
        beta_t  = base + amp * tanh(mean of X over [0, t])   (path-dependent variance)
        alpha_t = -scale * beta_t + c * max_{s<=t} X_s        (path-dependent drift)
    Returns the time grid, the paths X (n_steps + 1, n_paths), and the characteristics
    alpha, beta at the left endpoint of every step (n_steps, n_paths).
    """
    rng = np.random.default_rng(seed)
    dt = horizon / n_steps
    x = np.full(n_paths, config.X0)
    running_sum = x.copy()
    running_max = x.copy()
    paths = np.empty((n_steps + 1, n_paths))
    alphas = np.empty((n_steps, n_paths))
    betas = np.empty((n_steps, n_paths))
    paths[0] = x
    for k in range(n_steps):
        running_mean = running_sum / (k + 1)
        beta = config.EXP1_BETA_BASE + config.EXP1_BETA_AMP * np.tanh(running_mean)
        alpha = -config.EXP1_ALPHA_SCALE * beta + config.EXP1_DRIFT_RUNMAX * running_max
        x = x + alpha * dt + np.sqrt(beta * dt) * rng.standard_normal(n_paths)
        running_sum += x
        running_max = np.maximum(running_max, x)
        paths[k + 1], alphas[k], betas[k] = x, alpha, beta
    return {"t": np.linspace(0.0, horizon, n_steps + 1), "paths": paths, "alpha": alphas, "beta": betas}
