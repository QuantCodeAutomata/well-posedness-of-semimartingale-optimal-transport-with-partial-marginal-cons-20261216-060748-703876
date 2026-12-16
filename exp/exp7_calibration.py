"""Experiment 7: gradient-based calibration through the HJB dual formulation (Sections 2 and 3.1).

Target prices pi come from reference models that are not of the optimiser's feedback form:
  * Black-Scholes with piecewise-constant volatility (closed-form put prices of the total variance);
  * a Heston model (Monte Carlo prices, full-truncation Euler).
For each running cost: Phase 1-2 HJB cascade and linearised pricing equations (gradient), Phase 3 dual
maximisation (L-BFGS-B with analytic gradient pi - grad Phi_0, Newton polish), Phase 4 reconstruction of
P* = P^{lambda*} by simulating the feedback SDE, Phase 5 verification of E^{P*}[G_i(X_{tau_p})] = pi_i.

python -m exp.exp7_calibration
"""

import time

import matplotlib
import numpy as np
from scipy.stats import norm

from exp.exp2_duality import hamiltonians
from src import config
from src.hjb_solver import calibrate, forward_flow, linearized_prices, make_problem, phi0_and_gradient, reference_fields
from src.reporting import figure_path, save_metrics
from src.sde import simulate

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def black_scholes_put(strike: float, total_variance: float) -> float:
    """Undiscounted put (K - e^x)^+ with forward e^{x0} = 1 and total variance v = sigma^2 t."""
    s = np.sqrt(total_variance)
    d1 = (-np.log(strike) + 0.5 * total_variance) / s
    return float(strike * norm.cdf(-(d1 - s)) - norm.cdf(-d1))


def piecewise_bs_prices(prob) -> np.ndarray:
    """Closed-form Black-Scholes put prices, (P, M), with sigma = SIGMA_REF on each maturity interval."""
    edges = np.concatenate([[0.0], prob.maturities])
    total = np.cumsum(np.asarray(config.SIGMA_REF) ** 2 * np.diff(edges))
    strikes = np.asarray(config.STRIKES)
    return np.array([[black_scholes_put(k, v) for k in strikes] for v in total])


def heston_prices(prob, n_paths: int, n_steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Monte Carlo put prices (and standard errors) of a driftless-in-price Heston model (log-price coordinate)."""
    rng = np.random.default_rng(seed)
    kappa, theta, xi, rho, v0 = config.HESTON_KAPPA, config.HESTON_THETA, config.HESTON_XI, config.HESTON_RHO, config.HESTON_V0
    strikes = np.asarray(config.STRIKES)
    edges = np.concatenate([[0.0], prob.maturities])
    x, v = np.zeros(n_paths), np.full(n_paths, v0)
    prices, errs = np.zeros((prob.P, prob.M)), np.zeros((prob.P, prob.M))
    for p in range(prob.P):
        dt = (edges[p + 1] - edges[p]) / n_steps
        for _ in range(n_steps):
            z1 = rng.standard_normal(n_paths)
            z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(n_paths)
            vp = np.maximum(v, 0.0)
            x += -0.5 * vp * dt + np.sqrt(vp * dt) * z1
            v += kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * z2
        payoff = np.maximum(strikes[None, :] - np.exp(x)[:, None], 0.0)
        prices[p], errs[p] = payoff.mean(0), payoff.std(0, ddof=1) / np.sqrt(n_paths)
    return prices, errs


def mc_model_prices(prob, fields: tuple[np.ndarray, np.ndarray], n_paths: int, steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Monte Carlo prices E^{P*}[G_i(X_{tau_p})] and standard errors from the feedback SDE."""
    snaps: list[tuple[float, np.ndarray]] = []
    simulate(prob, [fields], steps, n_paths, seed, observer=lambda t0, t1, xl, xr, al, bl, dt: snaps.append((t1, xr[0].copy())))
    prices, errs = np.zeros((prob.P, prob.M)), np.zeros((prob.P, prob.M))
    for p, mat in enumerate(prob.maturities):
        xt = next(x for t, x in snaps if abs(t - mat) < 1e-9)
        payoff = np.maximum(np.asarray(config.STRIKES)[None, :] - np.exp(xt)[:, None], 0.0)
        prices[p], errs[p] = payoff.mean(0), payoff.std(0, ddof=1) / np.sqrt(n_paths)
    return prices, errs


def calibrate_and_verify(prob, pi: np.ndarray, label: str) -> dict:
    t0 = time.time()
    cal = calibrate(prob, pi.reshape(-1))
    elapsed = time.time() - t0
    phi0, grad, cas = phi0_and_gradient(prob, cal["lam"])
    fields = (cas["alpha"], cas["beta"])
    lin = linearized_prices(prob, *fields).reshape(-1)
    mc, se = mc_model_prices(prob, fields, config.EXP7_PATHS, config.EXP7_STEPS // prob.P, config.SEED)
    z = (mc.reshape(-1) - pi.reshape(-1)) / se.reshape(-1)
    warm = calibrate(prob, pi.reshape(-1) * 1.0005, lam0=cal["lam"])
    return {
        "target": label, "target_prices": pi, "lambda_star": cal["lam"], "dual_value_V": cal["value"],
        "lbfgs_iterations": cal["lbfgs_iterations"], "newton_iterations": cal["newton_iterations"], "cascade_solves": cal["evaluations"],
        "calibration_seconds": elapsed, "grad_error_sup": cal["grad_error"], "tolerance_met": bool(cal["grad_error"] <= config.EXP7_PRICE_TOL),
        "fokker_planck_price_error_sup": float(np.max(np.abs(grad - pi.reshape(-1)))),
        "linearised_vs_fokker_planck_sup": float(np.max(np.abs(lin - grad))),
        "mc_price_error_sup": float(np.max(np.abs(mc.reshape(-1) - pi.reshape(-1)))),
        "mc_std_error_max": float(se.max()), "mc_max_abs_zscore": float(np.max(np.abs(z))),
        "warm_start_newton_iterations": warm["newton_iterations"], "warm_start_lbfgs_iterations": warm["lbfgs_iterations"],
        "warm_start_grad_error": warm["grad_error"],
        "beta_range": [float(cas["beta"].min()), float(cas["beta"].max())],
    }


def main() -> None:
    out: dict = {}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for name, ham in hamiltonians().items():
        prob = make_problem(ham)
        bs = piecewise_bs_prices(prob)
        hes, hes_se = heston_prices(prob, config.EXP7_HESTON_PATHS, config.EXP7_HESTON_STEPS, config.SEED)
        ref_fp = forward_flow(prob, *reference_fields(prob, np.asarray(config.SIGMA_REF)))["prices"]
        res = {"black_scholes_closed_form_vs_pde_reference_sup": float(np.max(np.abs(bs - ref_fp)))}
        for label, pi in (("black_scholes", bs), ("heston", hes)):
            try:
                res[label] = calibrate_and_verify(prob, pi, label)
            except RuntimeError as err:
                res[label] = {"target": label, "failed": str(err)}
            r = res[label]
            print(name, label, {k: r.get(k) for k in ("grad_error_sup", "mc_max_abs_zscore", "lbfgs_iterations", "newton_iterations", "failed")})
            if "failed" not in r:
                axes[1].bar(f"{name}\n{label}", r["grad_error_sup"])
        res["heston_price_std_error_max"] = float(hes_se.max())
        out[name] = res
        for label in ("black_scholes", "heston"):
            if "failed" not in res[label]:
                axes[0].plot(np.arange(prob.MP), res[label]["target_prices"].reshape(-1), "o", label=f"{name}/{label} target")
    axes[0].set(title="Calibrated target prices (instrument index)", xlabel="instrument i(p,m)", ylabel="put price")
    axes[0].legend(fontsize=6)
    axes[1].set(title="sup|grad Phi_0(lambda*) - pi|", yscale="log")
    axes[1].tick_params(axis="x", labelsize=6)
    fig.tight_layout()
    fig.savefig(figure_path("exp7_calibration"), dpi=120)
    save_metrics("exp7_calibration", out)


if __name__ == "__main__":
    main()
