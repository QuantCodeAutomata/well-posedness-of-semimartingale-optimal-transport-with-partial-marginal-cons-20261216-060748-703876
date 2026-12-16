"""Running costs F and their Hamiltonians H = F* (paper Section 1.2, Assumption 3).

Two one-dimensional examples are provided:

* ``LogMartingaleHamiltonian``: the log-martingale constraint alpha = -beta/2 with
  H(a, b) = h(b - a/2), h smooth and convex (Remark 3.3). The cost is the Legendre transform
  of h, finite only for beta in [BETA_MIN, BETA_MAX] (uniform ellipticity, bounded domain).
* ``QuadraticBoxHamiltonian``: F = (1/2)|alpha-alpha_0|^2 + (1/2)|beta-beta_0|^2 restricted to
  a box |alpha| <= C, kappa <= beta <= C (Section 2 example); H is available in closed form.

Both classes expose the same interface used by the solvers:
``value(a, b)`` = H, ``feedback(a, b)`` = grad_(a,b) H = (alpha, beta), ``cost(alpha, beta)`` = F.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit, xlogy


def _softplus(w: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, w)


@dataclass(frozen=True)
class LogMartingaleHamiltonian:
    """H(a, b) = h(b - a/2) - h(0) with h'(z) = kappa + (C - kappa) * sigmoid(z/s + c0).

    h is smooth, convex, has bounded Hessian and h' in (kappa, C) (Assumption 6(i), Remark 3.3).
    The shift -h(0) makes F >= 0 with F = 0 at beta = beta_center (Section 1.2: F maps to [0, +inf]).
    """

    beta_min: float
    beta_max: float
    beta_center: float
    smoothing: float

    @property
    def _c0(self) -> float:
        return float(logit((self.beta_center - self.beta_min) / (self.beta_max - self.beta_min)))

    def _h(self, z: np.ndarray) -> np.ndarray:
        span = self.beta_max - self.beta_min
        s = self.smoothing
        return self.beta_min * z + span * s * _softplus(z / s + self._c0)

    def h_prime(self, z: np.ndarray) -> np.ndarray:
        """Derivative h'(z) = beta: the feedback variance."""
        return self.beta_min + (self.beta_max - self.beta_min) * expit(z / self.smoothing + self._c0)

    def h_second(self, z: np.ndarray) -> np.ndarray:
        """Second derivative h''(z) (positive, bounded)."""
        sig = expit(z / self.smoothing + self._c0)
        return (self.beta_max - self.beta_min) * sig * (1.0 - sig) / self.smoothing

    def value(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Hamiltonian H(a, b) = sup_{(alpha,beta)} {alpha a + beta b - F(alpha, beta)}."""
        return self._h(b - 0.5 * a) - self._h(np.zeros(()))

    def feedback(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Gradient of H: (alpha, beta) = (-h'(z)/2, h'(z)) with z = b - a/2."""
        beta = self.h_prime(b - 0.5 * a)
        return -0.5 * beta, beta

    def cost(self, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """F(alpha, beta) = f(beta) + h(0) on the log-martingale line alpha = -beta/2.

        f is the Legendre transform of h:
        f(beta) = (C-k) s [u log u + (1-u) log(1-u) - c0 u], u = (beta-k)/(C-k).
        """
        span = self.beta_max - self.beta_min
        u = np.clip((np.asarray(beta) - self.beta_min) / span, 0.0, 1.0)
        ent = xlogy(u, u) + xlogy(1.0 - u, 1.0 - u)
        return span * self.smoothing * (ent - self._c0 * u) + self._h(np.zeros(()))

    def in_domain(self, alpha: np.ndarray, beta: np.ndarray, tol: float = 1e-12) -> np.ndarray:
        """True where (alpha, beta) belongs to dom F."""
        return (np.abs(np.asarray(alpha) + 0.5 * np.asarray(beta)) <= tol) & (
            np.asarray(beta) >= self.beta_min - tol
        ) & (np.asarray(beta) <= self.beta_max + tol)


@dataclass(frozen=True)
class QuadraticBoxHamiltonian:
    """F = (1/2)(alpha-alpha_0)^2 + (1/2)(beta-beta_0)^2 on |alpha|<=C_a, beta in [kappa, C]."""

    alpha_bound: float
    beta_min: float
    beta_max: float
    alpha_ref: float
    beta_ref: float

    def feedback(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Maximiser of alpha a + beta b - F: clipped quadratic optimum."""
        alpha = np.clip(self.alpha_ref + a, -self.alpha_bound, self.alpha_bound)
        beta = np.clip(self.beta_ref + b, self.beta_min, self.beta_max)
        return alpha, beta

    def cost(self, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """F(alpha, beta) (finite values only; callers keep arguments inside the box)."""
        return 0.5 * (alpha - self.alpha_ref) ** 2 + 0.5 * (beta - self.beta_ref) ** 2

    def value(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Closed-form Hamiltonian at the clipped optimum."""
        alpha, beta = self.feedback(a, b)
        return alpha * a + beta * b - self.cost(alpha, beta)

    def in_domain(self, alpha: np.ndarray, beta: np.ndarray, tol: float = 1e-12) -> np.ndarray:
        """True where (alpha, beta) belongs to dom F."""
        return (np.abs(alpha) <= self.alpha_bound + tol) & (beta >= self.beta_min - tol) & (
            beta <= self.beta_max + tol
        )
