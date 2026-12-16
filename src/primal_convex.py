"""Direct solution of the discretised Eulerian primal problem (11)-(12) as a convex program.

With the implicit scheme of ``src.hjb_solver`` the Fokker-Planck constraint is linear in the
density rho and the fluxes m_alpha = rho*alpha, m_beta = rho*beta:
    rho^n = rho^{n+1} - dt (D1^T m_alpha^n + (1/2) D2^T m_beta^n),
and the cost rho*F(m/rho) is the perspective of the convex running cost (Benamou-Brenier
variables). The program is solved with CVXPY (Clarabel); its value is compared with the dual
value lambda*.pi - Phi_0(lambda*) computed from the HJB cascade.
"""

import cvxpy as cp
import numpy as np
import scipy.sparse as sp

from src.hamiltonian import LogMartingaleHamiltonian, QuadraticBoxHamiltonian
from src.hjb_solver import Problem, _d1, _d2


def _difference_matrices(n_points: int, dx: float) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Sparse matrices of the reflecting central first and second differences."""
    eye = np.eye(n_points)
    d1 = np.column_stack([_d1(eye[:, j], dx) for j in range(n_points)])
    d2 = np.column_stack([_d2(eye[:, j], dx) for j in range(n_points)])
    return sp.csr_matrix(d1), sp.csr_matrix(d2)


def solve_primal(problem: Problem, pi: np.ndarray) -> dict:
    """Minimise the discrete Eulerian cost subject to Fokker-Planck dynamics and prices ``pi`` (P, M).

    Returns ``value``, the optimal density ``rho`` (P, steps + 1, N), feedback fields ``alpha``,
    ``beta`` (P, steps, N) on the support of rho (reference values elsewhere), and the solver status.
    """
    ham = problem.ham
    P, n, N = problem.P, problem.steps, len(problem.x)
    total = P * n
    d1, d2 = _difference_matrices(N, problem.dx)
    dt_steps = np.repeat(problem.dt, n)
    rho = cp.Variable((total + 1, N), nonneg=True)
    constraints = [rho[0] == np.eye(N)[problem.x0_index]]
    rho_next = rho[1:]
    if isinstance(ham, LogMartingaleHamiltonian):
        span = ham.beta_max - ham.beta_min
        a = cp.Variable((total, N), nonneg=True)
        constraints.append(a <= rho_next)
        m_beta = ham.beta_min * rho_next + span * a
        m_alpha = -0.5 * m_beta
        cost_terms = (
            span * ham.smoothing * (cp.rel_entr(a, rho_next) + cp.rel_entr(rho_next - a, rho_next) - ham._c0 * a)
            + float(ham._h(np.zeros(()))) * rho_next
        )
    elif isinstance(ham, QuadraticBoxHamiltonian):
        m_alpha = cp.Variable((total, N))
        m_beta = cp.Variable((total, N))
        constraints += [
            m_alpha <= ham.alpha_bound * rho_next,
            m_alpha >= -ham.alpha_bound * rho_next,
            m_beta >= ham.beta_min * rho_next,
            m_beta <= ham.beta_max * rho_next,
        ]
        t_a = cp.Variable((total, N), nonneg=True)
        t_b = cp.Variable((total, N), nonneg=True)
        # t >= x^2 / rho  <=>  ||(2x, t - rho)|| <= t + rho (rotated second-order cone)
        for t, flux, ref in ((t_a, m_alpha, ham.alpha_ref), (t_b, m_beta, ham.beta_ref)):
            x = flux - ref * rho_next
            constraints.append(cp.SOC(cp.reshape(t + rho_next, (total * N,), order="F"), cp.vstack([cp.reshape(2 * x, (total * N,), order="F"), cp.reshape(t - rho_next, (total * N,), order="F")]), axis=0))
        cost_terms = 0.5 * (t_a + t_b)
    else:
        raise TypeError("unsupported running cost")
    # Fokker-Planck dynamics rho^n = rho^{n+1} - dt (D1^T m_alpha + D2^T m_beta / 2), row n
    flux_term = m_alpha @ d1 + 0.5 * (m_beta @ d2)  # row vector m^T D equals (D^T m)^T
    constraints.append(rho[:-1] == rho_next - cp.multiply(dt_steps[:, None], flux_term))
    for p in range(P):
        constraints.append(rho[(p + 1) * n] @ problem.payoffs[p].T == pi[p])
    objective = cp.Minimize(cp.sum(cp.multiply(dt_steps[:, None], cost_terms)))
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"convex primal program failed: {prob.status}")
    rho_v = np.maximum(rho.value, 0.0)
    rho_next_v = rho_v[1:]
    mb = (ham.beta_min * rho_next_v + (ham.beta_max - ham.beta_min) * a.value) if isinstance(ham, LogMartingaleHamiltonian) else m_beta.value
    ma = -0.5 * mb if isinstance(ham, LogMartingaleHamiltonian) else m_alpha.value
    safe = np.where(rho_next_v > 1e-9, rho_next_v, np.nan)
    beta = (mb / safe).reshape(P, n, N)
    alpha = (ma / safe).reshape(P, n, N)
    support = rho_next_v > 1e-10
    cost_field = np.where(support, rho_next_v * ham.cost(np.nan_to_num(ma / safe), np.nan_to_num(mb / safe)), 0.0)
    value = float(np.sum(dt_steps[:, None] * cost_field))
    return {
        "value": value,
        "rho": rho_v.reshape(-1, N),
        "alpha": alpha,
        "beta": beta,
        "status": prob.status,
        "rho_next": rho_next_v.reshape(P, n, N),
    }
