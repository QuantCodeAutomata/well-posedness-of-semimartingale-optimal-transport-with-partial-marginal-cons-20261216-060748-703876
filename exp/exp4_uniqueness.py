"""Experiment 4: uniqueness of primal optimisers and the gradient formula (Section 3.1).

For each running cost, at the dual optimiser lambda* of the reference prices:
  * uniqueness of the dual optimiser (different starting points) and of the primal minimiser: the
    convex-program minimiser has the marginal flow of the feedback law P^{lambda*} (Proposition 3.1);
  * uniqueness in law of the feedback SDE (Proposition 3.2): independent Euler simulations with different
    steps and seeds have the same marginals, equal to the Fokker-Planck flow of the feedback coefficients;
  * pathwise uniqueness (Corollary 3.3): with a common Brownian motion the Euler solutions converge to each
    other as the time step decreases;
  * gradient formula (Proposition 3.4): d Phi_0 / d lambda_i = E^{P^lambda}[G_i(X_{tau_p})], from the
    linearised pricing equations (75), finite differences of Phi_0, the Fokker-Planck flow and Monte Carlo.

python -m exp.exp4_uniqueness
"""

import matplotlib
import numpy as np
from scipy.stats import wasserstein_distance

from exp.exp2_duality import hamiltonians
from src import config
from src.hjb_solver import (calibrate, forward_flow, linearized_prices, make_problem, phi0_value,
                            reference_fields, solve_cascade)
from src.primal_convex import solve_primal
from src.reporting import figure_path, save_metrics
from src.sde import simulate, strong_refinement_errors

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def terminal_laws(prob, fields, steps: int, n_paths: int, seed: int) -> list[np.ndarray]:
    """Samples of X_{tau_p} for every maturity from one Euler run."""
    snaps: list[tuple[float, np.ndarray]] = []

    def observe(t0, t1, xl, xr, al, bl, dt) -> None:
        snaps.append((t1, xr[0].copy()))

    simulate(prob, [fields], steps, n_paths, seed, observer=observe)
    return [next(x for t, x in snaps if abs(t - m) < 1e-9) for m in prob.maturities]


def put_prices_mc(samples: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Monte Carlo prices E[(K - e^X)^+] and standard errors for every (maturity, strike)."""
    pay = [[np.maximum(k - np.exp(s), 0.0) for k in config.STRIKES] for s in samples]
    mean = np.array([[v.mean() for v in row] for row in pay]).reshape(-1)
    se = np.array([[v.std() / np.sqrt(len(v)) for v in row] for row in pay]).reshape(-1)
    return mean, se


def run_one(name: str, ham: object) -> dict:
    prob = make_problem(ham)
    a_ref, b_ref = reference_fields(prob, np.asarray(config.SIGMA_REF))
    pi = forward_flow(prob, a_ref, b_ref)["prices"].reshape(-1)
    rng = np.random.default_rng(config.SEED)
    starts = [np.zeros(prob.MP)] + [rng.normal(scale=2.0, size=prob.MP) for _ in range(config.EXP4_PERTURBED_STARTS - 1)]
    cals = [calibrate(prob, pi, lam0=s) for s in starts]
    lam = cals[0]["lam"]
    cas = solve_cascade(prob, lam)
    fields = (cas["alpha"], cas["beta"])
    flow = forward_flow(prob, *fields)
    out: dict = {"dual_optimiser_spread_over_starts": float(max(np.max(np.abs(c["lam"] - lam)) for c in cals)),
                 "lambda_star": lam, "first_order_condition_error": float(np.max(np.abs(flow["prices"].reshape(-1) - pi)))}

    # primal minimiser (convex program, coarse grid) vs the feedback law: same marginals at the maturities
    cprob = make_problem(ham, half_width=config.EXP2_CVX_GRID_HALF_WIDTH, n_points=config.EXP2_CVX_GRID_POINTS,
                         steps=config.EXP2_CVX_STEPS_PER_INTERVAL)
    ca, cb = reference_fields(cprob, np.asarray(config.SIGMA_REF))
    cpi = forward_flow(cprob, ca, cb)["prices"]
    ccas = solve_cascade(cprob, calibrate(cprob, cpi.reshape(-1))["lam"])
    cflow = forward_flow(cprob, ccas["alpha"], ccas["beta"])
    primal = solve_primal(cprob, cpi)
    out["primal_vs_feedback_total_variation_at_maturities"] = [
        float(0.5 * np.sum(np.abs(primal["rho"][(p + 1) * cprob.steps] - cflow["rho_mat"][p]))) for p in range(cprob.P)]

    # uniqueness in law: Euler marginals (different steps / seeds) against the Fokker-Planck flow
    out["w1_euler_vs_fokker_planck_by_steps"] = {}
    for steps, seed in ((50, 1), (100, 2), (400, 3)):
        samples = terminal_laws(prob, fields, steps, config.EXP4_PATHS, config.SEED + seed)
        out["w1_euler_vs_fokker_planck_by_steps"][steps] = [
            float(wasserstein_distance(prob.x, s, u_weights=flow["rho_mat"][p])) for p, s in enumerate(samples)]
    a = terminal_laws(prob, fields, 100, config.EXP4_PATHS, config.SEED + 10)
    b = terminal_laws(prob, fields, 100, config.EXP4_PATHS, config.SEED + 11)
    out["w1_between_independent_runs"] = [float(wasserstein_distance(x, y)) for x, y in zip(a, b)]

    # pathwise uniqueness: strong convergence of Euler solutions under a common Brownian motion
    out["strong_error_vs_finest"] = strong_refinement_errors(
        prob, fields, config.EXP4_STEPS_LIST, config.EXP4_COUPLING_PATHS, config.SEED)

    # gradient formula (76) at lambda* and at a random multiplier
    grads = {}
    for label, l in (("lambda_star", lam), ("random_lambda", rng.normal(scale=1.0, size=prob.MP))):
        c = solve_cascade(prob, l)
        fl = forward_flow(prob, c["alpha"], c["beta"])
        lin = linearized_prices(prob, c["alpha"], c["beta"]).reshape(-1)
        fd = np.empty(prob.MP)
        for i in range(prob.MP):
            e = np.zeros(prob.MP)
            e[i] = config.EXP4_FD_STEP
            fd[i] = (phi0_value(prob, l + e) - phi0_value(prob, l - e)) / (2 * config.EXP4_FD_STEP)
        mc, se = put_prices_mc(terminal_laws(prob, (c["alpha"], c["beta"]), config.EXP7_STEPS // 4, config.EXP4_PATHS, config.SEED + 20))
        grads[label] = {
            "max_abs_linearised_minus_fd": float(np.max(np.abs(lin - fd))),
            "max_abs_linearised_minus_flow": float(np.max(np.abs(lin - fl["prices"].reshape(-1)))),
            "max_abs_monte_carlo_minus_linearised": float(np.max(np.abs(mc - lin))),
            "max_monte_carlo_z_score": float(np.max(np.abs(mc - lin) / se)),
        }
    out["gradient_formula"] = grads
    return out


def main() -> None:
    out: dict = {}
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, ham in hamiltonians().items():
        out[name] = run_one(name, ham)
        d = out[name]["strong_error_vs_finest"]
        lv = sorted(d)
        ax.loglog(lv, [d[l]["rms_sup_error"] for l in lv], "o-", label=name)
        print(name, out[name]["gradient_formula"], d, out[name]["primal_vs_feedback_total_variation_at_maturities"])
    ax.set(title="Euler vs finest scheme, common Brownian motion", xlabel="Euler steps per interval", ylabel="RMS sup error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_path("exp4_pathwise_uniqueness"), dpi=120)
    save_metrics("exp4_uniqueness", out)


if __name__ == "__main__":
    main()
