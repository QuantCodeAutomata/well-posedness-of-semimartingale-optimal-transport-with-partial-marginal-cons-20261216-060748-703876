"""Experiment 1: Probabilistic-Eulerian formulation equivalence via Markovian projection and Fokker-Planck.

A path-dependent semimartingale law P (drift and variance depend on the past) is projected onto a
Markovian law with alpha(t,x) = E[alpha_t | X_t = x], beta(t,x) = E[beta_t | X_t = x]
(Theorem 1.1). We check, on the same Brownian-driven setting:
  (a) the one-time marginals of P and of the projected Markov SDE agree (W1 vs. a Monte Carlo noise floor),
  (b) the prices of the calibration payoffs at the maturities are preserved,
  (c) Jensen: the running cost of the projection does not exceed that of P (V_M <= cost(P), Prop. 1.1),
  (d) the projected marginal flow solves the Fokker-Planck equation (Theorem 1.2): finite-difference
      density vs. Monte Carlo marginals, and the weak form on smooth test functions.
python -m exp.exp1_markovian_projection
"""

import argparse

import matplotlib
import numpy as np
from scipy.stats import wasserstein_distance

from data.generate_synthetic import simulate_path_dependent_law
from src import config
from src.hamiltonian import QuadraticBoxHamiltonian
from src.hjb_solver import Problem, forward_flow
from src.markov_projection import evaluate_interpolated, evaluate_piecewise_constant, project_step
from src.reporting import figure_path, save_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HORIZON = config.MATURITIES[-1]


def box_cost() -> QuadraticBoxHamiltonian:
    return QuadraticBoxHamiltonian(config.BOX_ALPHA_BOUND, config.BETA_MIN, config.BETA_MAX, config.BOX_ALPHA_REF, config.BOX_BETA_REF)


def simulate_markov(projs: list[dict], n_paths: int, horizon: float, seed: int) -> np.ndarray:
    """Euler-Maruyama of dX = alpha(t,X) dt + sqrt(beta(t,X)) dW with the projected coefficients."""
    rng = np.random.default_rng(seed)
    n_steps = len(projs)
    dt = horizon / n_steps
    x = np.full(n_paths, config.X0)
    out = np.empty((n_steps + 1, n_paths))
    out[0] = x
    for k, proj in enumerate(projs):
        a, b = evaluate_interpolated(proj, x)
        x = x + a * dt + np.sqrt(np.maximum(b, 0.0) * dt) * rng.standard_normal(n_paths)
        out[k + 1] = x
    return out


def run(n_paths: int | None = None, n_steps: int | None = None, bins: int | None = None) -> dict:
    n_paths = config.EXP1_PATHS if n_paths is None else n_paths
    n_steps = config.EXP1_STEPS if n_steps is None else n_steps
    bins = config.EXP1_BINS if bins is None else bins
    law = simulate_path_dependent_law(n_paths, n_steps, HORIZON, seed=config.SEED)
    law_ref = simulate_path_dependent_law(n_paths, n_steps, HORIZON, seed=config.SEED + 1)
    paths, alpha, beta = law["paths"], law["alpha"], law["beta"]
    projs = [project_step(paths[k], alpha[k], beta[k], bins) for k in range(n_steps)]
    markov = simulate_markov(projs, n_paths, HORIZON, seed=config.SEED + 2)
    dt = HORIZON / n_steps

    # (a) one-time marginals: projected law vs P, noise floor from an independent copy of P
    check_steps = [int(round(m / dt)) for m in config.MATURITIES] + [n_steps // 4, n_steps // 2 + n_steps // 4]
    w1 = {int(k): wasserstein_distance(paths[k], markov[k]) for k in sorted(set(check_steps))}
    floor = {int(k): wasserstein_distance(paths[k], law_ref["paths"][k]) for k in sorted(set(check_steps))}
    # naive Markov law with only time-dependent coefficients (no conditioning) as a control
    naive_projs = [{"centers": np.array([-1.0, 1.0]), "alpha": np.full(2, alpha[k].mean()), "beta": np.full(2, beta[k].mean())} for k in range(n_steps)]
    naive = simulate_markov(naive_projs, n_paths, HORIZON, seed=config.SEED + 2)
    w1_naive = {int(k): wasserstein_distance(paths[k], naive[k]) for k in sorted(set(check_steps))}

    # (b) calibration constraints preserved: put prices at the maturities
    strikes = np.asarray(config.STRIKES)
    price_rows = []
    for m in config.MATURITIES:
        k = int(round(m / dt))
        p_prices = np.maximum(strikes[:, None] - np.exp(paths[k])[None], 0).mean(1)
        m_prices = np.maximum(strikes[:, None] - np.exp(markov[k])[None], 0).mean(1)
        price_rows.append({"maturity": m, "P": p_prices, "markov": m_prices, "max_abs_diff": float(np.max(np.abs(p_prices - m_prices)))})

    # (c) Jensen on the same paths: E F(alpha_t^P, beta_t^P) >= E F(E[alpha|X], E[beta|X])
    ham = box_cost()
    cost_p = cost_m = 0.0
    for k in range(n_steps):
        a_c, b_c = evaluate_piecewise_constant(projs[k], paths[k])
        cost_p += dt * float(np.mean(0.5 * (alpha[k] - ham.alpha_ref) ** 2 + 0.5 * (beta[k] - ham.beta_ref) ** 2))
        cost_m += dt * float(np.mean(0.5 * (a_c - ham.alpha_ref) ** 2 + 0.5 * (b_c - ham.beta_ref) ** 2))

    # (d) Fokker-Planck: finite-difference density with the projected coefficients vs Monte Carlo
    n_grid = 401
    xg = np.linspace(-4.0, 4.0, n_grid)
    prob = Problem(xg, float(xg[1] - xg[0]), np.array([HORIZON]), np.zeros((1, 1, n_grid)), n_steps, n_grid // 2, ham)
    a_grid = np.stack([evaluate_interpolated(p, xg)[0] for p in projs])[None]
    b_grid = np.stack([evaluate_interpolated(p, xg)[1] for p in projs])[None]
    flow = forward_flow(prob, a_grid, b_grid, store=True)
    rho = flow["rho"][0]
    fp_w1 = {}
    for k in sorted(set(check_steps)):
        w = rho[k] / rho[k].sum()
        fp_w1[int(k)] = float(wasserstein_distance(xg, paths[k], u_weights=w))
    # weak form: d/dt E f(X_t) = E[alpha f' + beta f''/2] under the flow, for smooth f
    tests = [(np.sin, np.cos, lambda x: -np.sin(x)), (np.tanh, lambda x: 1 / np.cosh(x) ** 2, lambda x: -2 * np.tanh(x) / np.cosh(x) ** 2),
             (lambda x: np.cos(2 * x), lambda x: -2 * np.sin(2 * x), lambda x: -4 * np.cos(2 * x))][: config.EXP1_TEST_FUNCTIONS]
    weak_err = []
    for f, f1, f2 in tests:
        errs = []
        for k in range(1, n_steps):
            lhs = (float(rho[k + 1] @ f(xg)) - float(rho[k] @ f(xg))) / dt
            rhs = float(rho[k + 1] @ (a_grid[0, k] * f1(xg) + 0.5 * b_grid[0, k] * f2(xg)))
            errs.append(abs(lhs - rhs))
        weak_err.append(max(errs))
    # same weak identity under P itself (Ito), estimated by Monte Carlo
    weak_mc = []
    for f, f1, f2 in tests:
        errs = [abs((f(paths[k + 1]).mean() - f(paths[k]).mean()) / dt - (alpha[k] * f1(paths[k]) + 0.5 * beta[k] * f2(paths[k])).mean()) for k in range(1, n_steps, 5)]
        weak_mc.append(float(np.mean(errs)))

    metrics = {
        "n_paths": n_paths, "n_steps": n_steps, "bins": bins,
        "w1_projection_vs_P": w1, "w1_noise_floor_P_vs_P": floor, "w1_naive_time_only_vs_P": w1_naive,
        "max_w1_projection": max(w1.values()), "max_w1_noise_floor": max(floor.values()), "max_w1_naive": max(w1_naive.values()),
        "put_prices_at_maturities": price_rows,
        "max_price_diff": max(r["max_abs_diff"] for r in price_rows),
        "cost_P": cost_p, "cost_markov_projection": cost_m, "jensen_gap": cost_p - cost_m,
        "fokker_planck_w1_to_mc": fp_w1, "max_fp_w1": max(fp_w1.values()),
        "weak_fp_discrete_max_residual": weak_err, "weak_identity_mc_mean_abs_residual": weak_mc,
    }
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    k = int(round(HORIZON / dt))
    ax[0].hist(paths[k], bins=120, density=True, alpha=0.5, label="path-dependent P")
    ax[0].hist(markov[k], bins=120, density=True, alpha=0.5, label="Markov projection")
    ax[0].plot(xg, rho[k] / prob.dx, "k", lw=1, label="Fokker-Planck density")
    ax[0].set(title="Marginal at T", xlabel="x = log-price", ylabel="density")
    ax[0].legend()
    ks = sorted(w1)
    ax[1].semilogy([k * dt for k in ks], [w1[k] for k in ks], "o-", label="projection vs P")
    ax[1].semilogy([k * dt for k in ks], [floor[k] for k in ks], "s--", label="MC noise floor")
    ax[1].semilogy([k * dt for k in ks], [w1_naive[k] for k in ks], "^:", label="time-only coefficients")
    ax[1].set(title="W1 distance of one-time marginals", xlabel="t", ylabel="W1")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(figure_path("exp1_markovian_projection"), dpi=120)
    plt.close(fig)
    return metrics


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    m = run()
    save_metrics("exp1_markovian_projection", m)
    print({k: v for k, v in m.items() if k.startswith(("max_", "jensen", "cost"))})


if __name__ == "__main__":
    main()
