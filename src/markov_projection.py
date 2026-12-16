"""Markovian projection by binned conditional expectations (Theorem 1.1, Brunick-Shreve mimicking).

For a simulated semimartingale law P, alpha(t,x) = E[alpha_t^P | X_t = x] and
beta(t,x) = E[beta_t^P | X_t = x] are estimated at every time step by averaging over bins of X_t
(the binned counterpart of Nadaraya-Watson regression).
"""

import numpy as np

MIN_BIN_COUNT = 30  # bins with fewer samples are treated as empty and filled by interpolation


def make_edges(x: np.ndarray, bins: int) -> np.ndarray:
    """Equal-width bin edges spanning the 0.05%-99.95% quantile range of ``x``."""
    lo, hi = np.quantile(x, [0.0005, 0.9995])
    return np.linspace(lo, hi, bins + 1)


def conditional_means(x: np.ndarray, values: tuple[np.ndarray, ...], edges: np.ndarray) -> tuple[np.ndarray, ...]:
    """Bin means of each array in ``values`` given X = ``x`` (shape (n,)); empty bins are NaN."""
    bins = len(edges) - 1
    idx = np.clip(np.digitize(x, edges) - 1, 0, bins - 1)
    count = np.bincount(idx, minlength=bins)
    out = []
    for v in values:
        s = np.bincount(idx, weights=v, minlength=bins)
        out.append(np.where(count >= MIN_BIN_COUNT, s / np.maximum(count, 1), np.nan))
    return tuple(out)


def fill_nan(centers: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Replace NaN bins by linear interpolation (constant extrapolation) of the valid ones."""
    ok = np.isfinite(f)
    if not ok.any():
        raise ValueError("no bin has enough samples")
    return np.interp(centers, centers[ok], f[ok])


def project_step(x: np.ndarray, alpha: np.ndarray, beta: np.ndarray, bins: int) -> dict:
    """Markovian coefficients at one time step: bin ``centers`` and filled bin means."""
    edges = make_edges(x, bins)
    centers = 0.5 * (edges[1:] + edges[:-1])
    a, b = conditional_means(x, (alpha, beta), edges)
    return {"edges": edges, "centers": centers, "alpha": fill_nan(centers, a), "beta": fill_nan(centers, b)}


def evaluate_piecewise_constant(proj: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """alpha~(t,x), beta~(t,x) as the bin-constant conditional expectation (exact Jensen)."""
    bins = len(proj["centers"])
    idx = np.clip(np.digitize(x, proj["edges"]) - 1, 0, bins - 1)
    return proj["alpha"][idx], proj["beta"][idx]


def evaluate_interpolated(proj: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation of the bin means (used to simulate / solve the Markovian dynamics)."""
    return np.interp(x, proj["centers"], proj["alpha"]), np.interp(x, proj["centers"], proj["beta"])
