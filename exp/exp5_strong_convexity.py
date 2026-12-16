"""Experiment 5: local strong convexity, dual optimiser uniqueness and Lipschitz stability (Section 3.2).

For each running cost (smooth log-martingale cost with log-put payoffs of distinct strikes, Remark 3.3, and
the box-quadratic cost):
  * Theorem 3.1: the strong-convexity inequality (83) for Phi_0 on random triples (lambda_1, lambda_2, theta)
    in a ball, with the best modulus m_K, and the smallest Hessian eigenvalue of Phi_0 on the ball;
  * Corollary 3.5: prices pi + h, |h| small, in all sampled directions are calibrated with finite cost
    (int(P) is non-empty) and V = Phi_0^* is C^1 with grad V = lambda*;
  * Proposition 3.6: the dual optimiser is unique (several starts) and pi -> lambda*(pi) is Lipschitz,
    compared with the bound ||(Hess Phi_0)^{-1}||;
  * Remark 3.5: 0 <= V(pi + h) - V(pi) - lambda*(pi).h <= (L_U/2)|h|^2.

python -m exp.exp5_strong_convexity
"""

import matplotlib
import numpy as np

from exp.exp2_duality import hamiltonians
from src import config
from src.hjb_solver import calibrate, forward_flow, hessian_phi0, make_problem, phi0_value, reference_fields
from src.reporting import figure_path, save_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def random_ball(rng: np.random.Generator, dim: int, radius: float) -> np.ndarray:
    """Uniform point of the Euclidean ball of the given radius."""
    v = rng.standard_normal(dim)
    return radius * rng.uniform() ** (1.0 / dim) * v / np.linalg.norm(v)


def strong_convexity(prob, rng: np.random.Generator) -> dict:
    """Inequality (83) on random triples in the ball and Hessian spectrum at random multipliers."""
    moduli, margins = [], []
    for _ in range(config.EXP5_SAMPLES):
        l1, l2 = random_ball(rng, prob.MP, config.EXP5_RADIUS), random_ball(rng, prob.MP, config.EXP5_RADIUS)
        th = rng.uniform(0.05, 0.95)
        gap = (1 - th) * phi0_value(prob, l1) + th * phi0_value(prob, l2) - phi0_value(prob, (1 - th) * l1 + th * l2)
        margins.append(gap)
        moduli.append(2.0 * gap / (th * (1 - th) * np.sum((l2 - l1) ** 2)))
    eig_min, eig_max = [], []
    for _ in range(config.EXP5_SAMPLES // 3):
        w = np.linalg.eigvalsh(hessian_phi0(prob, random_ball(rng, prob.MP, config.EXP5_RADIUS)))
        eig_min.append(w[0])
        eig_max.append(w[-1])
    return {"triples": config.EXP5_SAMPLES, "min_convexity_gap": float(min(margins)), "best_modulus_m_K": float(min(moduli)),
            "median_modulus": float(np.median(moduli)), "min_hessian_eigenvalue": float(min(eig_min)),
            "max_hessian_eigenvalue": float(max(eig_max)), "hessian_samples": len(eig_min)}


def stability(prob, pi: np.ndarray, rng: np.random.Generator) -> dict:
    """Calibrate perturbed prices, measure Lipschitz ratios and the sensitivity bound of Remark 3.5."""
    base = calibrate(prob, pi)
    lam0, v0 = base["lam"], base["value"]
    hess_inv = np.linalg.norm(np.linalg.inv(hessian_phi0(prob, lam0)), 2)
    dirs = [d / np.linalg.norm(d) for d in rng.standard_normal((config.EXP5_PRICE_DIRS, prob.MP))]
    starts = [calibrate(prob, pi, lam0=rng.normal(scale=2.0, size=prob.MP)) for _ in range(3)]
    rows = []
    for r in config.EXP5_PRICE_RADII:
        for d in dirs:
            h = r * d
            c = calibrate(prob, pi + h, lam0=lam0)
            rows.append({"radius": r, "lip": np.linalg.norm(c["lam"] - lam0) / r, "grad_error": c["grad_error"],
                         "taylor_remainder": c["value"] - v0 - lam0 @ h, "scaled": (c["value"] - v0 - lam0 @ h) / r**2})
    L_U = max(row["lip"] for row in rows)
    by_radius = {r: {"max_lipschitz_ratio": max(x["lip"] for x in rows if x["radius"] == r),
                     "min_remainder": min(x["taylor_remainder"] for x in rows if x["radius"] == r),
                     "max_remainder_over_r2": max(x["scaled"] for x in rows if x["radius"] == r),
                     "max_calibration_grad_error": max(x["grad_error"] for x in rows if x["radius"] == r)}
                 for r in config.EXP5_PRICE_RADII}
    return {"lambda_star": lam0, "V_pi": v0, "dual_optimiser_spread_over_starts": float(max(np.max(np.abs(s["lam"] - lam0)) for s in starts)),
            "hessian_inverse_norm_at_lambda_star": float(hess_inv), "L_U_estimate": float(L_U),
            "perturbed_prices_calibrated": len(rows), "by_radius": by_radius,
            "remainder_nonnegative": bool(min(x["taylor_remainder"] for x in rows) >= -1e-12),
            "remainder_below_L_U_half_h2": bool(all(x["taylor_remainder"] <= 0.5 * L_U * x["radius"] ** 2 + 1e-12 for x in rows)),
            "remainder_over_r2_max": float(max(x["scaled"] for x in rows)), "half_hessian_inverse_norm": float(0.5 * hess_inv)}


def main() -> None:
    out: dict = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, ham in hamiltonians().items():
        prob = make_problem(ham)
        a_ref, b_ref = reference_fields(prob, np.asarray(config.SIGMA_REF))
        pi = forward_flow(prob, a_ref, b_ref)["prices"].reshape(-1)
        rng = np.random.default_rng(config.SEED)
        out[name] = {"strong_convexity": strong_convexity(prob, rng), "stability": stability(prob, pi, rng)}
        st = out[name]["stability"]["by_radius"]
        rs = sorted(st)
        axes[0].loglog(rs, [st[r]["max_lipschitz_ratio"] for r in rs], "o-", label=name)
        axes[1].loglog(rs, [max(st[r]["max_remainder_over_r2"] * r**2, 1e-16) for r in rs], "o-", label=name)
        print(name, out[name]["strong_convexity"], {k: v for k, v in out[name]["stability"].items() if k != "by_radius"})
    axes[0].set(title="|lambda*(pi+h) - lambda*(pi)| / |h|", xlabel="|h|", ylabel="max ratio")
    axes[1].set(title="max V(pi+h) - V(pi) - lambda*.h", xlabel="|h|", ylabel="remainder")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(figure_path("exp5_stability"), dpi=120)
    save_metrics("exp5_strong_convexity", out)


if __name__ == "__main__":
    main()
