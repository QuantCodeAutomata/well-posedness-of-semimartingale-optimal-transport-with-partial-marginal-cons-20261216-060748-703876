"""Experiment 2: weak and strong duality (Proposition 2.1, Theorem 2.1, Lemma 2) on the discrete problem.

For each running cost (log-martingale / box-quadratic):
  * the Eulerian primal V(pi) is solved directly as a convex program (Benamou-Brenier variables);
  * the dual value D(pi) = max_lambda {lambda.pi - Phi_0(lambda)} is computed from the HJB cascade;
  * weak duality lambda.pi - Phi_0(lambda) <= cost(any admissible flow) is checked for random lambda;
  * strong duality V = D and primal attainment are checked, and for prices outside the admissible set
    the dual objective is shown to grow without bound along a ray (V = +infinity);
  * Lemma 2: continuity of H and boundedness of H(t,x,0,0) are checked on random points.
python -m exp.exp2_duality
"""

import matplotlib
import numpy as np

from data.generate_synthetic import reference_prices
from src import config
from src.hamiltonian import LogMartingaleHamiltonian, QuadraticBoxHamiltonian
from src.hjb_solver import calibrate, dual_objective, forward_flow, make_problem, reference_fields
from src.primal_convex import solve_primal
from src.reporting import figure_path, save_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def hamiltonians() -> dict:
    return {
        "log_martingale": LogMartingaleHamiltonian(config.BETA_MIN, config.BETA_MAX, config.BETA_CENTER, config.H_SMOOTHING),
        "box_quadratic": QuadraticBoxHamiltonian(config.BOX_ALPHA_BOUND, config.BETA_MIN, config.BETA_MAX, config.BOX_ALPHA_REF, config.BOX_BETA_REF),
    }


def lemma2_checks(ham: object, n_points: int, seed: int) -> dict:
    """Joint continuity of H (modulus of continuity at shrinking perturbations) and bound on H(0,0)."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(scale=3.0, size=n_points), rng.normal(scale=3.0, size=n_points)
    h0 = float(np.max(np.abs(ham.value(np.zeros(1), np.zeros(1)))))
    moduli = {}
    for eps in (1e-1, 1e-2, 1e-3, 1e-4):
        moduli[eps] = float(np.max(np.abs(ham.value(a + eps, b - eps) - ham.value(a, b))))
    return {"sup_abs_H_at_0": h0, "max_increment_by_eps": moduli}


def run_one(name: str, ham: object) -> dict:
    prob = make_problem(ham, half_width=config.EXP2_CVX_GRID_HALF_WIDTH, n_points=config.EXP2_CVX_GRID_POINTS, steps=config.EXP2_CVX_STEPS_PER_INTERVAL)
    sigmas = np.asarray(config.SIGMA_REF)
    a_ref, b_ref = reference_fields(prob, sigmas)
    ref = forward_flow(prob, a_ref, b_ref)
    pi = ref["prices"]  # discrete prices of the reference model: admissible by construction
    cal = calibrate(prob, pi.reshape(-1))
    primal = solve_primal(prob, pi)
    rng = np.random.default_rng(config.SEED)
    lams = rng.normal(scale=config.EXP2_LAMBDA_SCALE, size=(config.EXP2_RANDOM_LAMBDAS, prob.MP))
    duals = np.array([dual_objective(prob, lam, pi.reshape(-1)) for lam in lams])
    bound_ref = ref["cost"]
    gap_primal = primal["value"] - duals  # >= 0 by weak duality
    # prices outside P: put prices above the spot-bounded range cannot be reached by a martingale
    pi_bad = pi.copy()
    pi_bad[0] = pi_bad[0] + np.array([0.0, 0.0, 0.5])
    ray = []
    direction = np.zeros(prob.MP)
    direction[prob.M - 1] = 1.0  # the high strike put of the first maturity
    for s in (1.0, 5.0, 25.0, 125.0):
        ray.append(dual_objective(prob, s * direction, pi_bad.reshape(-1)))
    try:
        solve_primal(prob, pi_bad)
        bad_status = "feasible"
    except RuntimeError as exc:
        bad_status = str(exc)
    # primal attainment: the minimiser from the convex program reproduces the prices and feedback of the dual
    flow_primal_prices = np.einsum("pn,pmn->pm", primal["rho"][[(p + 1) * prob.steps for p in range(prob.P)]], prob.payoffs)
    metrics = {
        "grid_points": config.EXP2_CVX_GRID_POINTS, "steps_per_interval": config.EXP2_CVX_STEPS_PER_INTERVAL,
        "primal_value_V": primal["value"], "primal_status": primal["status"],
        "dual_value_D": cal["value"], "abs_gap_V_minus_D": abs(primal["value"] - cal["value"]),
        "rel_gap_V_minus_D": abs(primal["value"] - cal["value"]) / max(abs(cal["value"]), 1e-300),
        "dual_grad_error": cal["grad_error"], "lambda_star": cal["lam"],
        "reference_flow_cost_upper_bound": bound_ref,
        "weak_duality_random_lambdas": len(lams), "weak_duality_violations_vs_V": int(np.sum(duals > primal["value"] + 1e-9)),
        "weak_duality_violations_vs_reference_cost": int(np.sum(duals > bound_ref + 1e-9)),
        "weak_duality_min_gap": float(gap_primal.min()), "weak_duality_best_random_dual": float(duals.max()),
        "primal_price_residual": float(np.max(np.abs(flow_primal_prices - pi))),
        "primal_cost_le_reference_cost": bool(primal["value"] <= bound_ref + 1e-9),
        "infeasible_prices_primal": bad_status[:120], "dual_along_ray_for_infeasible_prices": ray,
        "lemma2": lemma2_checks(ham, config.EXP2_LEMMA2_POINTS, config.SEED),
    }
    return metrics, duals, primal["value"], cal["value"]


def main() -> None:
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, ham) in zip(axes, hamiltonians().items()):
        m, duals, v, d = run_one(name, ham)
        out[name] = m
        ax.hist(duals, bins=40, color="C0", alpha=0.7, label="dual objective, random lambda")
        ax.axvline(d, color="C1", label="D (optimal lambda)")
        ax.axvline(v, color="k", ls="--", label="V (primal)")
        ax.set(title=f"Weak/strong duality: {name}", xlabel="lambda.pi - Phi_0(lambda)", ylabel="count")
        ax.legend(fontsize=7)
        print(name, {k: m[k] for k in ("primal_value_V", "dual_value_D", "weak_duality_violations_vs_V", "primal_price_residual")})
    fig.tight_layout()
    fig.savefig(figure_path("exp2_duality"), dpi=120)
    save_metrics("exp2_duality", out)


if __name__ == "__main__":
    main()
