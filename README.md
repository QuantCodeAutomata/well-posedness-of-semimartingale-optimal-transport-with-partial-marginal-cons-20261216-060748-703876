# Well-Posedness of Semimartingale Optimal Transport with Partial Marginal Constraints for Model Calibration

Paper: Chassagneux, Crépey, Loeper, Ruelland, *Well-Posedness of Semimartingale Optimal Transport with Partial
Marginal Constraints for Model Calibration* (arXiv:2611.17902).

The paper is theoretical (existence, duality, uniqueness and stability of the calibration problem
`V(π) = inf_P E^P[∫ F(t,X_t,α_t,β_t) dt]` over semimartingale laws with option-price constraints). It gives no
numerical example and no data. This repository checks its statements numerically on synthetic one-dimensional
log-price models with two maturities and three put strikes each (six constraints):

* an implicit finite-difference solver of the HJB cascade (22), its linearised pricing equations (75)-(76), the
  Fokker-Planck flow, and Euler-Maruyama simulation of the feedback SDE (74)/(89);
* two Hamiltonians: a smooth log-martingale one `H(a,b)=h(b-a/2)` (Remark 3.3) and the box-quadratic cost
  `F = ½|α-α₀|² + ½|β-β₀|²` restricted to `|α|≤C, κ≤β≤C` (Section 2 example).

All parameters are module-level variables in `src/config.py`; the paper fixes none of the numerical values.

## Layout

* `src/` – Hamiltonians (`hamiltonian.py`), HJB / linearised / Fokker-Planck solvers and dual calibration
  (`hjb_solver.py`), convex primal program (`primal_convex.py`), SDE simulation and bicausal coupling cost
  (`sde.py`), Markovian projection (`markov_projection.py`), output helpers (`reporting.py`), parameters (`config.py`).
* `data/generate_synthetic.py` – synthetic reference prices and a path-dependent law.
* `exp/` – one script per experiment:
  1. `exp1_markovian_projection` – Markovian projection and Fokker-Planck equivalence (Theorems 1.1–1.2, Prop. 1.1)
  2. `exp2_duality` – weak and strong duality (Prop. 2.1, Thm. 2.1, Lemma 2)
  3. `exp3_hjb_cascade` – HJB cascade, dual attainment, optimality conditions (Props. 2.3–2.7)
  4. `exp4_uniqueness` – uniqueness and gradient formula (Props. 3.1–3.4)
  5. `exp5_strong_convexity` – local strong convexity and Lipschitz stability (Thm. 3.1, Props. 3.5–3.6, Remark 3.5)
  6. `exp6_aw2_continuity` – continuity in AW₂ (Thm. 3.2)
  7. `exp7_calibration` – gradient-based calibration to Black-Scholes and Heston targets
  8. `exp8_valuation_stability` – stability of valuations beyond calibration instruments, hedging
* `tests/` – pytest suite; `results/` – aggregate metrics (`.json`), figures (`.png`) and `RESULTS.md`.

## Usage

```
pip install -r requirements.txt
python -m pytest -q
python -m exp.exp1_markovian_projection   # likewise exp2_duality, exp3_hjb_cascade, exp4_uniqueness,
                                          # exp5_strong_convexity, exp6_aw2_continuity, exp7_calibration,
                                          # exp8_valuation_stability
./reproduce.sh                            # tests and all experiments
```

The experiments run with the single configuration in `src/config.py` (401 grid nodes on [-4,4], 100 implicit time
steps per maturity interval). No market data is used, so no API keys are needed.
