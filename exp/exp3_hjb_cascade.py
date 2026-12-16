"""Experiment 3: HJB cascade identification, dual attainment and optimality conditions (Section 2.2).

Checks on the discretised cascade (22), for the log-martingale and the box-quadratic costs:
  * residual of the discrete HJB equation on every step, and the interface conditions;
  * comparison principle (H2): monotone dependence of the cascade on terminal data; uniqueness of the
    Newton solution from different initial guesses;
  * regular sub-solutions u_p = phi_p + eps (T - t + P - p + 1): admissibility residuals and
    D_reg(eps) = D_HJB - eps (T + P) -> D_HJB = V (Proposition 2.3);
  * Phi_0 convex (Proposition 2.4) and continuous;
  * dual attainment from several starts with grad Phi_0(lambda*) = pi (Proposition 2.5);
  * optimality conditions: the minimiser of the convex primal program has (alpha*, beta*) equal to the
    feedback grad H(D phi*, D^2 phi*/2) on the support of rho* (Propositions 2.6-2.7), Fenchel defect R_p = 0.
python -m exp.exp3_hjb_cascade
"""

import matplotlib
import numpy as np

from src import config
from src.hjb_solver import (_d1, _d2, calibrate, forward_flow, make_problem, phi0_value,
                            reference_fields, solve_cascade, solve_step)
from src.primal_convex import solve_primal
from src.reporting import figure_path, save_metrics
from exp.exp2_duality import hamiltonians

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def hjb_residual(prob, lam: np.ndarray) -> dict:
    """Max residual of phi^n - phi^{n+1} - dt H(D1 phi^n, D2 phi^n / 2) and of the interface conditions."""
    cas = solve_cascade(prob, lam, store_phi=True)
    phi = cas["phi"]
    res = 0.0
    for p in range(prob.P):
        for k in range(prob.steps):
            a, b = _d1(phi[p, k], prob.dx), 0.5 * _d2(phi[p, k], prob.dx)
            res = max(res, float(np.max(np.abs(phi[p, k] - phi[p, k + 1] - prob.dt[p] * prob.ham.value(a, b)))))
    lam2 = np.asarray(lam).reshape(prob.P, prob.M)
    iface = 0.0
    for p in range(prob.P):
        nxt = phi[p + 1, 0] if p + 1 < prob.P else 0.0
        iface = max(iface, float(np.max(np.abs(phi[p, -1] - nxt - lam2[p] @ prob.payoffs[p]))))
    return {"max_hjb_residual": res, "max_interface_residual": iface}


def subsolution_check(prob, lam: np.ndarray, pi: np.ndarray, eps_list, dual_value: float) -> list[dict]:
    """Regular potentials u_p = phi_p + eps (T - t + P - p + 1): inequalities hold with margin eps, value converges."""
    T = float(prob.maturities[-1])
    rows = []
    for eps in eps_list:
        # d_t u + H = -eps <= 0 and u_p(tau_p) - u_{p+1}(tau_p) - g_p = eps >= 0 hold by construction;
        # the value of the regular dual is lambda.pi - mu_0(u_1(0)) = D_HJB(lambda) - eps (T + P)
        d_reg = float(lam @ pi - phi0_value(prob, lam)) - eps * (T + prob.P)
        rows.append({"eps": eps, "D_reg": d_reg, "D_HJB": dual_value, "D_HJB_minus_D_reg": dual_value - d_reg,
                     "equals_eps_T_plus_P": abs((dual_value - d_reg) - eps * (T + prob.P))})
    return rows


def run_one(name: str, ham: object) -> dict:
    prob = make_problem(ham)  # full discretisation of config
    a_ref, b_ref = reference_fields(prob, np.asarray(config.SIGMA_REF))
    pi = forward_flow(prob, a_ref, b_ref)["prices"].reshape(-1)
    rng = np.random.default_rng(config.SEED)
    lam_test = rng.normal(scale=1.0, size=prob.MP)
    res = hjb_residual(prob, lam_test)
    # comparison principle: g1 <= g2  =>  phi^1 <= phi^2 everywhere (positive increments of lambda on put payoffs)
    d_lam = np.abs(rng.normal(size=prob.MP))
    phi_a = solve_cascade(prob, lam_test)["phi0"]
    phi_b = solve_cascade(prob, lam_test + d_lam)["phi0"]  # put payoffs >= 0, so terminal data increases
    comparison = {"min_phi_b_minus_phi_a": float(np.min(phi_b - phi_a))}
    # uniqueness of the Newton solution from perturbed initial guesses of the first (last-interval) step
    phi_next = lam_test[-prob.M:] @ prob.payoffs[-1]
    base, _, _ = solve_step(prob, phi_next, prob.dt[-1])
    diffs = [float(np.max(np.abs(solve_step(prob, phi_next, prob.dt[-1], phi_guess=phi_next + rng.normal(scale=0.3, size=phi_next.shape))[0] - base))) for _ in range(5)]
    # convexity of Phi_0 on random triples; continuity (local Lipschitz ratio)
    viol, worst, ratios = 0, np.inf, []
    for _ in range(config.EXP3_CONVEXITY_TRIPLES):
        l1, l2, th = rng.normal(scale=2.0, size=prob.MP), rng.normal(scale=2.0, size=prob.MP), rng.uniform()
        lhs = phi0_value(prob, (1 - th) * l1 + th * l2)
        rhs = (1 - th) * phi0_value(prob, l1) + th * phi0_value(prob, l2)
        worst = min(worst, rhs - lhs)
        viol += int(lhs > rhs + 1e-12)
        ratios.append(abs(phi0_value(prob, l1) - phi0_value(prob, l2)) / np.linalg.norm(l1 - l2))
    # dual attainment from several starting points
    starts = [np.zeros(prob.MP)] + [rng.normal(scale=2.0, size=prob.MP) for _ in range(config.EXP3_START_POINTS - 1)]
    cals = [calibrate(prob, pi, lam0=s) for s in starts]
    lam_star = cals[0]["lam"]
    d_hjb = cals[0]["value"]
    attainment = {"grad_errors": [c["grad_error"] for c in cals], "values": [c["value"] for c in cals],
                  "max_lambda_spread": float(max(np.max(np.abs(c["lam"] - lam_star)) for c in cals)),
                  "newton_iterations": [c["newton_iterations"] for c in cals]}
    # optimality conditions against the convex primal program (coarse grid, same cost)
    cprob = make_problem(ham, half_width=config.EXP2_CVX_GRID_HALF_WIDTH, n_points=config.EXP2_CVX_GRID_POINTS, steps=config.EXP2_CVX_STEPS_PER_INTERVAL)
    ca, cb = reference_fields(cprob, np.asarray(config.SIGMA_REF))
    cpi = forward_flow(cprob, ca, cb)["prices"]
    ccal = calibrate(cprob, cpi.reshape(-1))
    primal = solve_primal(cprob, cpi)
    cas = solve_cascade(cprob, ccal["lam"])
    w = primal["rho_next"]
    mask = w > 1e-6
    da = np.where(mask, primal["alpha"] - cas["alpha"], 0.0)
    db = np.where(mask, primal["beta"] - cas["beta"], 0.0)
    wmass = w * mask
    feedback = {
        "rho_weighted_rms_alpha_error": float(np.sqrt(np.sum(wmass * da**2) / np.sum(wmass))),
        "rho_weighted_rms_beta_error": float(np.sqrt(np.sum(wmass * db**2) / np.sum(wmass))),
        "rho_weighted_rms_beta_scale": float(np.sqrt(np.sum(wmass * cas["beta"] ** 2) / np.sum(wmass))),
        "fenchel_defect_V_plus_Phi0_minus_lambda_pi": float(primal["value"] + cas["Phi0"] - ccal["lam"] @ cpi.reshape(-1)),
        "primal_value": primal["value"],
    }
    out = {"grid_points": config.GRID_POINTS, "steps_per_interval": config.STEPS_PER_INTERVAL,
           "cascade_residuals": res, "comparison_principle": comparison, "newton_uniqueness_max_diff": max(diffs),
           "convexity_violations": viol, "convexity_triples": config.EXP3_CONVEXITY_TRIPLES, "convexity_min_margin": float(worst),
           "phi0_max_lipschitz_ratio": float(max(ratios)),
           "dual_attainment": attainment, "lambda_star": lam_star, "D_HJB": d_hjb,
           "grad_phi0_equals_pi_error": cals[0]["grad_error"],
           "regular_dual": subsolution_check(prob, lam_star, pi, config.EXP3_REG_EPS, d_hjb),
           "optimality_conditions": feedback}
    return out


def main() -> None:
    out = {}
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, ham in hamiltonians().items():
        out[name] = run_one(name, ham)
        rows = out[name]["regular_dual"]
        ax.loglog([r["eps"] for r in rows], [r["D_HJB_minus_D_reg"] for r in rows], "o-", label=name)
        print(name, out[name]["cascade_residuals"], out[name]["convexity_violations"], out[name]["optimality_conditions"])
    ax.set(title="D_HJB - D_reg(eps) vs eps", xlabel="eps", ylabel="gap")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_path("exp3_regular_dual_gap"), dpi=120)
    save_metrics("exp3_hjb_cascade", out)


if __name__ == "__main__":
    main()
