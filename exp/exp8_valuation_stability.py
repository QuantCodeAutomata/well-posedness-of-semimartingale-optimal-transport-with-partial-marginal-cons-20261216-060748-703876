"""Experiment 8: stability of model valuations beyond the calibration instruments, and hedging (Section 3.3).

For pi_n = pi + s_n d -> pi in int(P), the optimal laws P*(pi_n) and P*(pi) are coupled through one Brownian
motion (bicausal coupling of Theorem 3.2). With the coupling Gamma_n:
  |E^{P*(pi_n)}[Psi] - E^{P*(pi)}[Psi]| <= E_Gamma|Psi(X) - Psi(Y)| <= K (E_Gamma sup_t |X_t - Y_t|^2)^{1/2}
for K-Lipschitz Psi (uniform norm). Reported for puts at non-calibrated strikes and maturities, calls (through
put-call parity with the model forward), and path-dependent Lipschitz payoffs (lookback maximum, time average
of X, Asian average of puts). Hedging: a bounded Markov strategy |theta_t| <= k (Black-Scholes delta of the
log-put, clipped) hedges G = (K - e^{X_T})^+ at capital m = E^P[G]; the shortfall E[(G - m - (theta.X)_T)^+]
under P and under Q = P*(pi_n) is compared with c (k + L) AW_2 bound (AW_1 <= AW_2, [BVBBE20, Thm 1.5]).

python -m exp.exp8_valuation_stability
"""

import matplotlib
import numpy as np
from scipy.stats import norm

from exp.exp2_duality import hamiltonians
from src import config
from src.hjb_solver import calibrate, forward_flow, make_problem, reference_fields, solve_cascade
from src.reporting import figure_path, save_metrics
from src.sde import simulate

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def hedge_delta(t: float, x: np.ndarray, strike: float, horizon: float, sigma: float, cap: float) -> np.ndarray:
    """Clipped Black-Scholes delta d/dx of the put (K - e^x)^+ in the log coordinate, |theta| <= cap."""
    tau = max(horizon - t, 1e-8)
    d1 = (x - np.log(strike) + 0.5 * sigma**2 * tau) / (sigma * np.sqrt(tau))
    return np.clip(np.exp(x) * (norm.cdf(d1) - 1.0), -cap, cap)


def simulate_functionals(prob, models: list, steps: int, n_paths: int, seed: int) -> dict:
    """One common-noise pass collecting, per model and path, every payoff functional and the hedge wealth."""
    horizon = float(prob.maturities[-1])
    strikes = np.asarray(config.EXP8_EXTRA_STRIKES)
    times = list(config.EXP8_EXTRA_TIMES) + [float(m) for m in prob.maturities]
    sigma_hedge = float(np.sqrt(np.mean(np.asarray(config.SIGMA_REF) ** 2)))
    n_m = len(models)
    st = {
        "x_t": {t: [None] * n_m for t in times}, "max": np.full((n_m, n_paths), -np.inf), "time_avg": np.zeros((n_m, n_paths)),
        "asian_put": np.zeros((n_m, n_paths)), "wealth": np.zeros((n_m, n_paths)), "sup": np.zeros(n_paths), "count": 0,
    }
    total = prob.P * steps

    def observe(t0: float, t1: float, xl: list, xr: list, al: list, bl: list, dt: float) -> None:
        for j in range(n_m):
            st["max"][j] = np.maximum(st["max"][j], xr[j])
            st["time_avg"][j] += xr[j] * dt / horizon
            st["asian_put"][j] += np.maximum(1.0 - np.exp(xr[j]), 0.0) * dt / horizon
            theta = hedge_delta(t0, xl[j], config.EXP8_HEDGE_STRIKE, horizon, sigma_hedge, config.EXP8_HEDGE_CAP)
            st["wealth"][j] += theta * (xr[j] - xl[j])
        st["sup"] = np.maximum(st["sup"], np.abs(xr[0] - xr[1]))
        st["count"] += 1
        for t in times:
            if abs(t1 - t) < 1e-9:
                for j in range(n_m):
                    st["x_t"][t][j] = xr[j].copy()

    simulate(prob, models, steps, n_paths, seed, observer=observe)
    assert st["count"] == total
    st["strikes"] = strikes
    return st


def run_one(ham: object) -> dict:
    prob = make_problem(ham)
    a_ref, b_ref = reference_fields(prob, np.asarray(config.SIGMA_REF))
    pi = forward_flow(prob, a_ref, b_ref)["prices"].reshape(-1)
    base = calibrate(prob, pi)
    fields = (lambda c: (c["alpha"], c["beta"]))(solve_cascade(prob, base["lam"]))
    d = np.random.default_rng(config.EXP6_DIRECTION_SEED).standard_normal(prob.MP)
    d /= np.linalg.norm(d)
    steps = config.EXP8_STEPS // prob.P
    horizon = float(prob.maturities[-1])
    rows = []
    for s in config.EXP8_PRICE_SCALES:
        cal = calibrate(prob, pi + s * d, lam0=base["lam"])
        cn = solve_cascade(prob, cal["lam"])
        st = simulate_functionals(prob, [(cn["alpha"], cn["beta"]), fields], steps, config.EXP8_PATHS, config.SEED)
        k_strikes = st["strikes"]
        d_sup = float(np.sqrt(np.mean(st["sup"] ** 2)))
        put_diffs, call_diffs, fwd_diffs = [], [], []
        for t, (xn, x) in st["x_t"].items():
            pn = np.maximum(k_strikes[None, :] - np.exp(xn)[:, None], 0.0).mean(0)
            p0 = np.maximum(k_strikes[None, :] - np.exp(x)[:, None], 0.0).mean(0)
            fwd = float(np.exp(xn).mean() - np.exp(x).mean())
            put_diffs.append(float(np.max(np.abs(pn - p0))))
            call_diffs.append(float(np.max(np.abs((pn + np.exp(xn).mean() - k_strikes) - (p0 + np.exp(x).mean() - k_strikes)))))
            fwd_diffs.append(abs(fwd))
        lipschitz = {
            "lookback_max": (st["max"][0] - st["max"][1], 1.0),
            "time_average_X": (st["time_avg"][0] - st["time_avg"][1], 1.0),
            "asian_put_K1": (st["asian_put"][0] - st["asian_put"][1], 1.0),
        }
        payoffs = {name: {"abs_price_difference": float(abs(np.mean(v))), "coupling_bound_K_sqrt_E_sup_sq": float(lip * d_sup),
                          "mean_abs_coupled_difference": float(np.mean(np.abs(v)))} for name, (v, lip) in lipschitz.items()}
        # Hedging: shortfall under Q = P*(pi_n) (model 0) and P = P*(pi) (model 1) of one fixed strategy.
        g = np.maximum(config.EXP8_HEDGE_STRIKE - np.exp(st["x_t"][horizon]), 0.0)
        m = float(g[1].mean()) + config.EXP8_HEDGE_CAPITAL_SHIFT
        err_q = float(np.mean(np.maximum(g[0] - m - st["wealth"][0], 0.0)))
        err_p = float(np.mean(np.maximum(g[1] - m - st["wealth"][1], 0.0)))
        aw2 = float(np.sqrt(np.mean(st["sup"] ** 2)))
        rows.append({
            "price_distance": s, "lambda_distance": float(np.linalg.norm(cal["lam"] - base["lam"])),
            "E_sup_sq_distance_sqrt": d_sup,
            "max_put_price_difference_noncalibrated_strikes_and_times": float(max(put_diffs)),
            "max_call_price_difference_via_parity": float(max(call_diffs)),
            "max_forward_difference": float(max(fwd_diffs)),
            "put_difference_bound_K_sqrt_E_sup_sq": float(max(config.EXP8_EXTRA_STRIKES) * d_sup),
            "payoffs": payoffs,
            "hedge_error_P": err_p, "hedge_error_Q": err_q, "hedge_error_transfer": err_q - err_p,
            "hedge_transfer_constant_estimate": float(abs(err_q - err_p) / ((config.EXP8_HEDGE_CAP + config.EXP8_HEDGE_STRIKE) * aw2)),
        })
    scales = np.array(config.EXP8_PRICE_SCALES)
    put = np.array([r["max_put_price_difference_noncalibrated_strikes_and_times"] for r in rows])
    return {
        "rows": rows,
        "loglog_slope_put_difference_vs_price_distance": float(np.polyfit(np.log(scales), np.log(put), 1)[0]),
        "put_difference_below_coupling_bound": bool(all(r["max_put_price_difference_noncalibrated_strikes_and_times"] <= r["put_difference_bound_K_sqrt_E_sup_sq"] for r in rows)),
        "payoff_differences_below_coupling_bound": bool(all(p["abs_price_difference"] <= p["coupling_bound_K_sqrt_E_sup_sq"] + 1e-12 for r in rows for p in r["payoffs"].values())),
        "hedge_transfer_within_c_k_L_AW2_with_c_le_1": bool(all(r["hedge_transfer_constant_estimate"] <= 1.0 for r in rows)),
    }


def main() -> None:
    out: dict = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, ham in hamiltonians().items():
        out[name] = run_one(ham)
        r = out[name]["rows"]
        s = [x["price_distance"] for x in r]
        axes[0].loglog(s, [x["max_put_price_difference_noncalibrated_strikes_and_times"] for x in r], "o-", label=f"{name}: puts (non-calibrated)")
        axes[0].loglog(s, [x["put_difference_bound_K_sqrt_E_sup_sq"] for x in r], "k:", label=f"{name}: K (E sup|D|^2)^(1/2)")
        axes[1].semilogx(s, [x["hedge_error_transfer"] for x in r], "s-", label=f"{name}: E_Q - E_P")
        print(name, out[name]["loglog_slope_put_difference_vs_price_distance"], {k: v for k, v in out[name].items() if k.endswith(("bound", "1"))})
    axes[0].set(title="Price continuity, non-calibration puts", xlabel="|pi_n - pi|", ylabel="max price difference")
    axes[0].legend(fontsize=6)
    axes[1].set(title="Hedging error transfer under Q vs P", xlabel="|pi_n - pi|", ylabel="shortfall difference")
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(figure_path("exp8_valuation_stability"), dpi=120)
    save_metrics("exp8_valuation_stability", out)


if __name__ == "__main__":
    main()
