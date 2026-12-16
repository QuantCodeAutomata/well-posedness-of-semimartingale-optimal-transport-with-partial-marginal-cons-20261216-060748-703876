"""Finite-difference solver for the HJB cascade (22), the Fokker-Planck flow and its adjoint.

Scheme (d = 1, uniform grid on [-R, R] with reflecting ghost nodes):
    implicit Euler in time, central differences in space,
    phi^n = phi^{n+1} + dt * H(D1 phi^n, (1/2) D2 phi^n),   (backward from the terminal datum)
solved at every step by Newton's method. The Jacobian of the step is
    J_n = I - dt * (diag(alpha^n) D1 + (1/2) diag(beta^n) D2),  (alpha^n, beta^n) = grad_(a,b) H,
so the discrete linearised pricing equation (75) is J_n u^n = u^{n+1}, and the discrete
Fokker-Planck flow (76) is rho^{n+1} = J_n^{-T} rho^n. Consequently the gradient of
Phi_0(lambda) = phi_1^lambda(0, x0) is exactly E[G_i(X_{tau_p})] under the discrete flow.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize

from src import config


@dataclass(frozen=True)
class Problem:
    """Discretised calibration problem: grid, maturities, payoffs and running cost."""

    x: np.ndarray  # (N,) spatial nodes
    dx: float
    maturities: np.ndarray  # (P,)
    payoffs: np.ndarray  # (P, M, N): G_{i(p,m)} on the grid
    steps: int  # implicit steps per maturity interval
    x0_index: int  # node of the deterministic initial state
    ham: object  # Hamiltonian / cost object (src.hamiltonian)

    @property
    def P(self) -> int:
        return len(self.maturities)

    @property
    def M(self) -> int:
        return self.payoffs.shape[1]

    @property
    def MP(self) -> int:
        return self.P * self.M

    @property
    def dt(self) -> np.ndarray:
        """Time step of each interval (tau_p - tau_{p-1}) / steps."""
        edges = np.concatenate([[0.0], self.maturities])
        return np.diff(edges) / self.steps


def make_problem(
    ham: object,
    strikes: tuple[float, ...] | np.ndarray | None = None,
    maturities: tuple[float, ...] | None = None,
    half_width: float | None = None,
    n_points: int | None = None,
    steps: int | None = None,
    x0: float | None = None,
) -> Problem:
    """Build a Problem with log-put payoffs (K - e^x)^+ at every maturity (Remark 3.3)."""
    strikes = np.asarray(config.STRIKES if strikes is None else strikes, dtype=float)
    maturities = np.asarray(config.MATURITIES if maturities is None else maturities, dtype=float)
    half_width = config.GRID_HALF_WIDTH if half_width is None else half_width
    n_points = config.GRID_POINTS if n_points is None else n_points
    steps = config.STEPS_PER_INTERVAL if steps is None else steps
    x0 = config.X0 if x0 is None else x0
    if n_points % 2 == 0:
        raise ValueError("n_points must be odd so that the grid is symmetric around 0")
    if np.any(np.diff(maturities) <= 0) or maturities[0] <= 0:
        raise ValueError("maturities must be positive and strictly increasing")
    if len(np.unique(strikes)) != len(strikes) or np.any(strikes <= 0):
        raise ValueError("strikes must be distinct and positive")
    x = np.linspace(-half_width, half_width, n_points)
    idx = int(np.argmin(np.abs(x - x0)))
    if abs(x[idx] - x0) > 1e-12:
        raise ValueError("x0 must be a grid node")
    payoff = np.maximum(strikes[:, None] - np.exp(x)[None, :], 0.0)
    payoffs = np.broadcast_to(payoff, (len(maturities), *payoff.shape)).copy()
    return Problem(x, float(x[1] - x[0]), maturities, payoffs, steps, idx, ham)


# ------------------------------------------------------------------ difference operators
def _d1(phi: np.ndarray, dx: float) -> np.ndarray:
    """Central first derivative with reflecting ghost nodes (phi_x = 0 at the ends)."""
    out = np.zeros_like(phi)
    out[1:-1] = (phi[2:] - phi[:-2]) / (2 * dx)
    return out


def _d2(phi: np.ndarray, dx: float) -> np.ndarray:
    """Central second derivative with reflecting ghost nodes."""
    out = np.empty_like(phi)
    out[1:-1] = (phi[2:] - 2 * phi[1:-1] + phi[:-2]) / dx**2
    out[0] = 2 * (phi[1] - phi[0]) / dx**2
    out[-1] = 2 * (phi[-2] - phi[-1]) / dx**2
    return out


def _operator_rows(alpha: np.ndarray, beta: np.ndarray, dx: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows (lo, di, up) of B = diag(alpha) D1 + (1/2) diag(beta) D2 (lo[j] multiplies phi_{j-1})."""
    n = len(alpha)
    lo = beta / (2 * dx**2) - alpha / (2 * dx)
    up = beta / (2 * dx**2) + alpha / (2 * dx)
    di = -beta / dx**2
    up[0] = beta[0] / dx**2  # ghost node phi_{-1} = phi_1
    lo[-1] = beta[-1] / dx**2
    lo[0] = 0.0
    up[n - 1] = 0.0
    return lo, di, up


def build_step_matrix(alpha: np.ndarray, beta: np.ndarray, dx: float, dt: float) -> np.ndarray:
    """Banded storage of J = I - dt B (scipy ``solve_banded`` layout with (1, 1) bands)."""
    lo, di, up = _operator_rows(alpha, beta, dx)
    ab = np.zeros((3, len(alpha)))
    ab[0, 1:] = -dt * up[:-1]
    ab[1] = 1.0 - dt * di
    ab[2, :-1] = -dt * lo[1:]
    return ab


def _transpose_banded(ab: np.ndarray) -> np.ndarray:
    """Banded storage of J^T given the storage of J."""
    abt = np.zeros_like(ab)
    abt[0, 1:] = ab[2, :-1]
    abt[1] = ab[1]
    abt[2, :-1] = ab[0, 1:]
    return abt


# ------------------------------------------------------------------ HJB cascade
def solve_step(
    problem: Problem, phi_next: np.ndarray, dt: float, phi_guess: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One implicit step phi = phi_next + dt H(D1 phi, D2 phi / 2) solved by Newton's method.

    Returns (phi, alpha, beta) with the feedback fields evaluated at the converged phi.
    """
    ham, dx = problem.ham, problem.dx
    phi = phi_next.copy() if phi_guess is None else phi_guess.copy()
    for _ in range(config.NEWTON_MAX_ITER):
        a, b = _d1(phi, dx), 0.5 * _d2(phi, dx)
        alpha, beta = ham.feedback(a, b)
        res = phi - phi_next - dt * ham.value(a, b)
        if np.max(np.abs(res)) < config.NEWTON_TOL:
            return phi, alpha, beta
        phi = phi - solve_banded((1, 1), build_step_matrix(alpha, beta, dx, dt), res)
    raise RuntimeError("Newton iteration of the implicit HJB step did not converge")


def solve_cascade(problem: Problem, lam: np.ndarray, store_phi: bool = False) -> dict:
    """Solve the HJB cascade (22) backward from p = P to p = 1 for multipliers ``lam`` (MP,).

    Returns dict with ``phi0`` (phi_1^lambda(0, .)), ``Phi0`` (value at x0), ``alpha``/``beta``
    fields of shape (P, steps, N) (feedback (86) used on step n of interval p) and, if requested,
    ``phi`` of shape (P, steps + 1, N) (phi_p at the time nodes of each interval).
    """
    lam = np.asarray(lam, dtype=float).reshape(problem.P, problem.M)
    P, n, N = problem.P, problem.steps, len(problem.x)
    alpha = np.empty((P, n, N))
    beta = np.empty((P, n, N))
    phi_hist = np.empty((P, n + 1, N)) if store_phi else None
    phi_start_next = np.zeros(N)  # phi_{P+1}(T, .) = 0
    for p in range(P - 1, -1, -1):
        g_p = lam[p] @ problem.payoffs[p]  # g_p^lambda = sum_m lambda_{i(p,m)} G_{i(p,m)}
        phi = phi_start_next + g_p  # interface condition phi_p(tau_p) = phi_{p+1}(tau_p) + g_p
        if store_phi:
            phi_hist[p, n] = phi
        dt = problem.dt[p]
        for k in range(n - 1, -1, -1):
            phi, alpha[p, k], beta[p, k] = solve_step(problem, phi, dt)
            if store_phi:
                phi_hist[p, k] = phi
        phi_start_next = phi
    out = {"phi0": phi_start_next, "Phi0": float(phi_start_next[problem.x0_index]), "alpha": alpha, "beta": beta}
    if store_phi:
        out["phi"] = phi_hist
    return out


# ------------------------------------------------------------------ Fokker-Planck flow
def initial_mass(problem: Problem) -> np.ndarray:
    """Mass vector of mu_0 = delta_{x0}."""
    rho0 = np.zeros(len(problem.x))
    rho0[problem.x0_index] = 1.0
    return rho0


def forward_flow(problem: Problem, alpha: np.ndarray, beta: np.ndarray, store: bool = False) -> dict:
    """Discrete Fokker-Planck flow rho^{n+1} = J_n^{-T} rho^n for the Markov coefficients (alpha, beta).

    Returns ``rho_mat`` (P, N) masses at the maturities, ``prices`` (P, M) = rho_{tau_p}(G_{i(p,m)}),
    ``cost`` = dt sum_n rho^{n+1} . F(alpha^n, beta^n) (Eulerian cost of the paper's primal problem)
    and, if ``store``, ``rho`` (P, steps + 1, N).
    """
    ham, dx = problem.ham, problem.dx
    P, n, N = problem.P, problem.steps, len(problem.x)
    rho = initial_mass(problem)
    rho_mat = np.empty((P, N))
    rho_hist = np.empty((P, n + 1, N)) if store else None
    cost = 0.0
    for p in range(P):
        dt = problem.dt[p]
        if store:
            rho_hist[p, 0] = rho
        for k in range(n):
            abt = _transpose_banded(build_step_matrix(alpha[p, k], beta[p, k], dx, dt))
            rho = solve_banded((1, 1), abt, rho)
            cost += dt * float(rho @ ham.cost(alpha[p, k], beta[p, k]))
            if store:
                rho_hist[p, k + 1] = rho
        rho_mat[p] = rho
    prices = np.einsum("pn,pmn->pm", rho_mat, problem.payoffs)
    out = {"rho_mat": rho_mat, "prices": prices, "cost": cost}
    if store:
        out["rho"] = rho_hist
    return out


def linearized_prices(problem: Problem, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Solve the linearised pricing equations (75) backward and return u_{1,i}(0, x0), shape (P, M).

    Terminal data u_{q,i}(tau_q) = u_{q+1,i}(tau_q) + 1_{q=p} G_i; the operator is
    L = alpha d_x + (1/2) beta d_xx (implicit Euler, same matrices as the HJB cascade).
    """
    P, n = problem.P, problem.steps
    out = np.zeros((P, problem.M))
    for p in range(P):
        for m in range(problem.M):
            u = problem.payoffs[p, m].copy()
            for q in range(p, -1, -1):
                dt = problem.dt[q]
                for k in range(n - 1, -1, -1):
                    u = solve_banded((1, 1), build_step_matrix(alpha[q, k], beta[q, k], problem.dx, dt), u)
            out[p, m] = u[problem.x0_index]
    return out


# ------------------------------------------------------------------ dual objective and gradient
def phi0_value(problem: Problem, lam: np.ndarray) -> float:
    """Phi_0(lambda) = int phi_1^lambda(0, x) mu_0(dx) (27)."""
    return solve_cascade(problem, lam)["Phi0"]


def phi0_and_gradient(problem: Problem, lam: np.ndarray) -> tuple[float, np.ndarray, dict]:
    """Phi_0(lambda) and grad Phi_0(lambda)_i = E^{P^lambda}[G_i(X_{tau_p})] (76), plus the cascade."""
    cas = solve_cascade(problem, lam)
    flow = forward_flow(problem, cas["alpha"], cas["beta"])
    return cas["Phi0"], flow["prices"].reshape(-1), {**cas, **flow}


def dual_objective(problem: Problem, lam: np.ndarray, pi: np.ndarray) -> float:
    """lambda . pi - Phi_0(lambda): the HJB dual objective (28)."""
    return float(np.dot(lam, pi) - phi0_value(problem, lam))


def hessian_phi0(problem: Problem, lam: np.ndarray, step: float | None = None) -> np.ndarray:
    """Hessian of Phi_0 by central differences of the exact gradient (symmetrised)."""
    step = config.HESSIAN_FD_STEP if step is None else step
    lam = np.asarray(lam, dtype=float)
    H = np.empty((len(lam), len(lam)))
    for i in range(len(lam)):
        e = np.zeros(len(lam))
        e[i] = step
        H[:, i] = (phi0_and_gradient(problem, lam + e)[1] - phi0_and_gradient(problem, lam - e)[1]) / (2 * step)
    return 0.5 * (H + H.T)


def calibrate(
    problem: Problem, pi: np.ndarray, lam0: np.ndarray | None = None, tol: float | None = None, max_newton: int = 30
) -> dict:
    """Maximise lambda . pi - Phi_0(lambda) (Phase 3): L-BFGS-B then damped Newton polishing.

    Returns ``lam``, ``value`` (= V(pi) by strong duality), ``grad_error`` = sup|grad Phi_0 - pi|,
    ``lbfgs_iterations``, ``newton_iterations`` and ``evaluations`` (cascade solves).
    """
    tol = config.NEWTON_POLISH_TOL if tol is None else tol
    pi = np.asarray(pi, dtype=float)
    lam0 = np.zeros(problem.MP) if lam0 is None else np.asarray(lam0, dtype=float)
    evals = [0]

    def fun(lam: np.ndarray) -> tuple[float, np.ndarray]:
        evals[0] += 1
        phi0, grad, _ = phi0_and_gradient(problem, lam)
        return phi0 - float(np.dot(lam, pi)), grad - pi  # minimise -(lam.pi - Phi_0)

    res = minimize(fun, lam0, jac=True, method="L-BFGS-B", options={"gtol": config.DUAL_GTOL, "maxiter": config.DUAL_MAX_ITER})
    lam = res.x
    newton_it = 0
    f, g = fun(lam)
    while np.max(np.abs(g)) > tol and newton_it < max_newton:
        H = hessian_phi0(problem, lam)
        direction = -np.linalg.solve(H, g)
        t = 1.0
        while t > 1e-8:
            f_new, g_new = fun(lam + t * direction)
            if f_new <= f + 1e-4 * t * float(g @ direction) or np.max(np.abs(g_new)) < np.max(np.abs(g)):
                break
            t *= 0.5
        lam, f, g = lam + t * direction, f_new, g_new
        newton_it += 1
    return {
        "lam": lam,
        "value": -f,
        "grad_error": float(np.max(np.abs(g))),
        "lbfgs_iterations": int(res.nit),
        "newton_iterations": newton_it,
        "evaluations": evals[0],
    }


def reference_fields(problem: Problem, sigmas: tuple[float, ...] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Constant-in-space log-martingale coefficients beta = sigma_p^2, alpha = -beta/2 on interval p."""
    sig = np.asarray(sigmas, dtype=float)
    shape = (problem.P, problem.steps, len(problem.x))
    beta = np.broadcast_to((sig**2)[:, None, None], shape).copy()
    return -0.5 * beta, beta
