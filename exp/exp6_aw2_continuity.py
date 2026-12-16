"""Experiment 6: continuity of optimal laws in the adapted Wasserstein distance AW_2 (Section 3.3).

For prices pi_n = pi + s_n d with s_n -> 0 inside int(P), the multipliers lambda_n = lambda*(pi_n) and
lambda = lambda*(pi) define feedback SDEs (89) from the same deterministic x0. Both are simulated with one
Brownian motion (bicausal coupling Gamma_n = Law(X^n, X)); the coupling cost bounds AW_2^2 as in (97)-(100).
Reported: the bound, J_n, E[sup |X^n - X|^2] (96), |lambda_n - lambda|, the maturity marginals' W_2 distance
(quantile coupling) and the price differences of the calibration instruments.

python -m exp.exp6_aw2_continuity
"""

import matplotlib
import numpy as np

from exp.exp2_duality import hamiltonians
from src import config
from src.hjb_solver import calibrate, forward_flow, make_problem, reference_fields, solve_cascade
from src.reporting import figure_path, save_metrics
from src.sde import Fields, coupled_aw2_cost, simulate

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def maturity_samples(prob, fields: Fields, steps: int, n_paths: int, seed: int) -> list[np.ndarray]:
    """Samples of X_{tau_p}, p = 1..P, of the feedback SDE."""
    snaps: list[tuple[float, np.ndarray]] = []
    simulate(prob, [fields], steps, n_paths, seed, observer=lambda t0, t1, xl, xr, al, bl, dt: snaps.append((t1, xr[0].copy())))
    return [next(x for t, x in snaps if abs(t - m) < 1e-9) for m in prob.maturities]


def w2_quantile(a: np.ndarray, b: np.ndarray) -> float:
    """W_2 distance of two equally weighted one-dimensional samples (sorted coupling)."""
    return float(np.sqrt(np.mean((np.sort(a) - np.sort(b)) ** 2)))


def run_one(ham: object) -> dict:
    prob = make_problem(ham)
    a_ref, b_ref = reference_fields(prob, np.asarray(config.SIGMA_REF))
    pi = forward_flow(prob, a_ref, b_ref)["prices"].reshape(-1)
    base = calibrate(prob, pi)
    lam = base["lam"]
    cas = solve_cascade(prob, lam)
    fields = (cas["alpha"], cas["beta"])
    rng = np.random.default_rng(config.EXP6_DIRECTION_SEED)
    d = rng.standard_normal(prob.MP)
    d /= np.linalg.norm(d)
    steps = config.EXP6_STEPS // prob.P
    ref_samples = maturity_samples(prob, fields, steps, config.EXP6_PATHS, config.SEED)
    rows = []
    for s in config.EXP6_PRICE_SCALES:
        cal = calibrate(prob, pi + s * d, lam0=lam)
        casn = solve_cascade(prob, cal["lam"])
        fn = (casn["alpha"], casn["beta"])
        cost = coupled_aw2_cost(prob, fn, fields, steps, config.EXP6_PATHS, config.SEED)
        samples = maturity_samples(prob, fn, steps, config.EXP6_PATHS, config.SEED + 1)
        rows.append({
            "price_distance": s, "lambda_distance": float(np.linalg.norm(cal["lam"] - lam)), "calibration_grad_error": cal["grad_error"],
            "aw2_upper_bound": float(np.sqrt(cost["aw2_squared_cost"])), "aw2_bound_via_max1T_Jn": float(np.sqrt(max(1.0, prob.maturities[-1]) * cost["J_n"])),
            "J_n": cost["J_n"], "E_sup_sq_distance": cost["E_sup_sq_distance"],
            "w2_marginals_at_maturities": [w2_quantile(a, b) for a, b in zip(samples, ref_samples)],
            "coupled_rms_distance_at_maturities": [float(np.sqrt(v)) for v in cost["coupled_sq_distance_at_maturities"]],
            "model_price_error_calibration_instruments": float(np.max(np.abs(
                forward_flow(prob, *fn)["prices"].reshape(-1) - pi))),
        })
    aw = np.array([r["aw2_upper_bound"] for r in rows])
    sc = np.array(config.EXP6_PRICE_SCALES)
    slope = float(np.polyfit(np.log(sc), np.log(aw), 1)[0])
    return {"rows": rows, "loglog_slope_aw2_vs_price_distance": slope,
            "aw2_bound_monotone_decreasing": bool(np.all(np.diff(aw) < 0)),
            "bound_ratio_smallest_over_largest": float(aw[-1] / aw[0]), "lambda_star": lam}


def main() -> None:
    out: dict = {}
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, ham in hamiltonians().items():
        out[name] = run_one(ham)
        r = out[name]["rows"]
        ax.loglog([x["price_distance"] for x in r], [x["aw2_upper_bound"] for x in r], "o-", label=f"{name}: AW2 bound")
        ax.loglog([x["price_distance"] for x in r], [max(x["w2_marginals_at_maturities"]) for x in r], "s--", label=f"{name}: max W2 marginal")
        print(name, out[name]["loglog_slope_aw2_vs_price_distance"], [x["aw2_upper_bound"] for x in r])
    ax.set(title="AW2 coupling bound vs price perturbation", xlabel="|pi_n - pi|", ylabel="distance")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figure_path("exp6_aw2_continuity"), dpi=120)
    save_metrics("exp6_aw2_continuity", out)


if __name__ == "__main__":
    main()
