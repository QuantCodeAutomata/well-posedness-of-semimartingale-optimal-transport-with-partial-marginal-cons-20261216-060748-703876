# Results: Well-Posedness of Semimartingale Optimal Transport with Partial Marginal Constraints for Model Calibration

Paper: Chassagneux, Crépey, Loeper, Ruelland, *Well-Posedness of Semimartingale Optimal Transport with Partial
Marginal Constraints for Model Calibration* (arXiv:2611.17902).

The paper is theoretical and reports no numerical values. Each experiment therefore checks a statement of the paper
(an identity, an inequality, a rate-free convergence claim) on a discretised synthetic model, and the verdict says
whether the statement is observed numerically ("reproduced"), observed only up to a stated tolerance
("partially reproduced"), or not observed ("not reproduced"). Numbers come from the JSON files in `results/`
written by the final runs of `python -m exp.<name>`.

Setup common to all experiments (no market data): d = 1, log-price coordinates, x₀ = 0, μ₀ = δ₀, T = 1, two maturities,
three put strikes per maturity (M = 3, P = 2, six constraints), payoffs `(K - eˣ)⁺` with distinct strikes. Two running costs:
"log-martingale" (smooth `H(a,b)=h(b-a/2)`, Remark 3.3) and "box-quadratic" (`F=½|α-α₀|²+½|β-β₀|²`
on a box with `β ⪰ κ`). HJB cascade: implicit finite differences, 401 nodes, 100 time steps per interval; Monte Carlo
paths: see `src/config.py`.

## Experiment 1 – Probabilistic-Eulerian Formulation Equivalence via Markovian Projection and Fokker-Planck Equation
(`results/exp1_markovian_projection.json`, `.png`)

A path-dependent law P is projected on a Markovian law by conditional-expectation estimation (binned regression) of
its characteristics, as in Theorem 1.1.

| Metric | Value | Reference |
|---|---|---|
| max_t W₁(X_t♯P, X_t♯P̃) | 9.7e-4 | MC noise floor P vs P: 1.3e-4–1.3e-3 (max 1.28e-3) |
| same, naive time-only projection | 1.77e-2 | – |
| max put-price difference at maturities | 3.1e-4 | – |
| cost E^P[∫F] / cost of projection | 4.084e-3 / 3.854e-3 | Jensen: V_M-side cost ≤ cost of P |
| max W₁ Fokker-Planck solution vs MC marginals | 5.09e-3 | Euler bias (see exp4) |
| discrete weak FP residual | ≤ 2.4e-5 | – |

Verdict: marginal preservation by the Markovian projection – reproduced (projection error is at the Monte Carlo
noise floor and 18× below the naive projection); Jensen inequality (projected cost ≤ original cost) – reproduced;
Fokker-Planck/weak-solution equivalence – reproduced up to the time-discretisation bias of the Euler scheme
(5e-3 in W₁, constant in the number of FP steps, hence dominated by Euler-Maruyama discretisation of the MC side;
the discrete weak identity itself holds to 2e-5). The equality V = V_M is shown only through the cost inequality
for one path-dependent law, not by solving both infimum problems.

## Experiment 2 – Weak and Strong Duality for the Calibration Problem via Fenchel-Rockafellar Theorem
(`results/exp2_duality.json`, `.png`)

Primal: convex program on a 61-node grid (cvxpy) over (ρ, flux) variables; dual: finite-dimensional maximisation over λ.

| Metric | log-martingale | box-quadratic |
|---|---|---|
| primal V | 0.031256 | 0.0012963 |
| dual D | 0.031256 | 0.0012963 |
| relative gap | 1.7e-7 | 1.6e-5 |
| weak-duality violations (200 random dual points) | 0 | 0 |
| primal price residual | 4.2e-10 | 6.5e-12 |
| primal cost ≤ cost of reference law | true | true |
| infeasible prices: primal | infeasible | infeasible |
| infeasible prices: dual along a ray | grows 0.50→50.9 (unbounded) | grows 0.39→44.9 |

Verdict: weak duality – reproduced; strong duality V = D – reproduced (gap ≤ 1.6e-5, relative, from discretisation);
primal attainment – reproduced on the discretised problem; V = +∞ for non-admissible prices – reproduced
(infeasible primal, dual increasing along a ray). Lemma 2 (continuity of H at (0,0)): `sup|H(t,x,0,0)| = 0`, increments of
H scale linearly in the perturbation – reproduced.

## Experiment 3 – HJB Cascade Identification, Dual Attainment, and Optimality Conditions
(`results/exp3_hjb_cascade.json`, `exp3_regular_dual_gap.png`)

| Metric | log-martingale | box-quadratic |
|---|---|---|
| max discrete HJB residual / interface residual | 8.5e-14 / 2.2e-16 | 7.8e-14 / 2.2e-16 |
| comparison principle (min φ_b − φ_a for ordered data) | −2.9e-21 | 1.5e-54 |
| convexity violations of Φ₀ (200 triples) | 0 | 0 |
| max spread of λ* over 4 starts | 3.6e-10 | 1.0e-14 |
| ‖∇Φ₀(λ*) − π‖∞ | 5.8e-12 | 7.8e-16 |
| Fenchel defect V + Φ₀(λ*) − λ*·π | 5.2e-9 | 2.1e-8 |
| weighted RMS error of (α*,β*) vs ∇H feedback (relative to β scale 0.087 / 0.073) | 3.4e-6, 6.7e-6 | 2.4e-5, 9.7e-5 |
| D_HJB − D_reg at ε = 0.1 | 0.300 | 0.300 |

Verdict: cascade solvability and uniqueness (comparison) – reproduced; Φ₀ convex – reproduced; dual attainment for
π in the interior with ∇Φ₀(λ*) = π – reproduced; V = D_HJB (Fenchel defect ≈ 0) – reproduced; D_reg(ε) → D_HJB – reproduced (admissibility check only); feedback relation
(32)-(33) between primal optimizer and HJB solution – reproduced. The regular dual D_reg(ε) is evaluated at the sub-solutions `u_p = φ_p^{λ*} + ε(T−t+P−p+1)` (the core point of the
qualification condition): D_HJB − D_reg(ε) = ε(T+P) = 3ε (0.3, 0.03, 0.003, 0.0003 for ε = 0.1, …, 1e-4), so D_reg ≤ D_HJB and
D_reg(ε) → D_HJB = V as ε → 0. This holds by construction of the sub-solutions (the HJB solutions are admissible up
to the shift), so it checks admissibility of the regularised potentials rather than an independent optimisation of D_reg.

## Experiment 4 – Uniqueness of Primal Optimizers via Pathwise Uniqueness and Optimality Conditions
(`results/exp4_uniqueness.json`, `exp4_pathwise_uniqueness.png`)

| Metric | log-martingale | box-quadratic |
|---|---|---|
| spread of λ* over starts | 5.2e-10 | 2.8e-11 |
| ‖∇Φ₀(λ*) − π‖∞ | 5.8e-12 | 7.8e-16 |
| TV between primal-program flow and feedback flow at maturities | 2.0e-6, 3.1e-6 | 9.6e-6, 1.8e-5 |
| linearised pricing (75) vs finite-difference ∇Φ₀ | 2.0e-12 | 4.5e-11 |
| linearised pricing vs forward Fokker-Planck prices | 2.5e-16 | 3.3e-16 |
| max z-score MC price vs linearised price (λ*) | 3.1 | 5.2 (random λ; Euler bias) |
| strong error of Euler scheme, same Brownian path (box-quadratic, steps 25→200, RMS sup error) | – | 0.0207 → 0.0077 |

Verdict: uniqueness of the optimizer (all minimizing routes give one flow and one λ*) – reproduced; gradient formula
(76) ∂Φ₀ = E^{P^λ}[G_i(X_{τ_p})] – reproduced (agrees with finite differences to 1e-11); first-order
condition – reproduced; pathwise uniqueness/strong convergence of Euler scheme – reproduced as monotone decrease of the
strong error under refinement (rate not asserted by the paper). Monte Carlo prices differ from the PDE prices by up
to 5.2 standard errors, which is the weak error of Euler-Maruyama with 400 steps (exp1 and exp4 show that the W₁ distance to the
Fokker-Planck flow does not vanish at 400 steps); this check is "partially reproduced" at the Monte Carlo level and
exact at the PDE level.

## Experiment 5 – Local Strong Convexity, Dual Optimizer Uniqueness, and Lipschitz Stability
(`results/exp5_strong_convexity.json`, `exp5_stability.png`)

| Metric | log-martingale | box-quadratic |
|---|---|---|
| convexity gap violations in 60 random triples | 0 (min gap 7.2e-4) | 0 (min gap 4.1e-4) |
| best strong-convexity modulus on ball of radius 3 | 1.6e-3 | 6.8e-4 |
| Hessian eigenvalue range of Φ₀ | 5.1e-5 – 0.13 | 2.9e-10 – 0.91 |
| spread of λ*(π) over starts | 3.4e-10 | 5.0e-15 |
| perturbed prices calibrated (48 targets) | 48 | 48 |
| max ratio ‖λ*(π+h)−λ*(π)‖/‖h‖ (= L_U estimate) | 322 | 14.5 |
| sensitivity bound 0 ≤ V(π+h) − V(π) − λ*·h ≤ (L_U/2)‖h‖² | holds, all 48 | holds, all 48 |

Verdict: local strong convexity (strictly positive Hessian minimum eigenvalue, positive modulus) – reproduced;
uniqueness of λ* and local Lipschitz dependence on π – reproduced on the tested neighbourhoods (radius ≤ 4e-3; the
bounded-β cost leaves the admissible set for larger perturbations, so the interior is only probed locally);
sensitivity bound – reproduced. The strong-convexity modulus is tiny for the box-quadratic cost (smallest Hessian
eigenvalue 2.9e-10), so strong convexity is numerically very weak there. int(P) ≠ ∅ is evidenced only by the
existence of calibrated perturbed prices in all directions tested.

## Experiment 6 – Continuity of Optimal Laws in Adapted Wasserstein Distance AW₂
(`results/exp6_aw2_continuity.json`, `.png`)

Optimal laws at π_n = π + s_n d (s_n from 4e-3 to 2.5e-4) are coupled through the same Brownian motion;
the AW₂ upper bound is evaluated from the coupling cost `Jₙ` as in (97)-(100).

| Metric | log-martingale | box-quadratic |
|---|---|---|
| log-log slope of AW₂ bound vs ‖π_n − π‖ | 1.01 | 0.99 |
| AW₂ bound decreasing along the sequence | yes | yes |
| bound at smallest / largest distance | ratio 0.060 | ratio 0.065 |
| bound at 4e-3 / 2.5e-4 | 1.21e-2 / 7.3e-4 | 1.12e-2 / 7.3e-4 |

Verdict: AW₂(P*(π_n), P*(π)) → 0 – reproduced (empirical upper bound, monotone, empirical slope ≈ 1). The paper
asserts continuity without a rate; the observed linear rate is a property of this smooth example. Because only an upper
bound from one coupling is computed, the numbers are not exact AW₂ distances.

## Experiment 7 – Numerical Gradient-Based Calibration via the HJB Dual Formulation
(`results/exp7_calibration.json`, `.png`)

Targets: Black-Scholes (closed-form puts; check of PDE reference against closed form: 2.0e-4) and Heston (Monte Carlo prices,
standard error up to 2.9e-4). Dual objective maximised by L-BFGS-B with analytic gradient, then Newton polishing.

| Metric | log-martingale BS / Heston | box-quadratic BS / Heston |
|---|---|---|
| L-BFGS iterations | 14 / 15 | 14 / 12 |
| Newton iterations | 1 / 2 | 2 / 2 |
| cascade solves | 18 / 20 | 19 / 19 |
| ‖∇Φ₀(λ*) − π‖∞ (exact calibration) | 4.0e-12 / 1.9e-16 | 7.2e-16 / 1.5e-13 |
| Fokker-Planck price error | 4.0e-12 / 1.9e-16 | 7.2e-16 / 1.5e-13 |
| linearised vs FP prices | 8e-17 / 1e-16 | 1e-16 / 1e-16 |
| MC price error of reconstructed SDE law | 6.7e-4 / 4.7e-4 | 8.5e-4 / 4.6e-4 |
| max MC z-score | 4.4 / 2.8 | 5.7 / 2.8 |
| warm-start Newton iterations | 2 / 2 | 2 / 2 |

Verdict: dual optimisation converges in few iterations to ∇Φ₀(λ*) = π – reproduced; exact calibration at the PDE level
(Fokker-Planck prices of the optimal feedback flow equal input prices to ≤ 4e-12) – reproduced; calibration of the
simulated feedback SDE – partially reproduced: model prices from 400-step Euler paths are within 8.5e-4 of the input
prices, with z-scores up to 5.7 (log-martingale BS, box-quadratic BS), i.e. larger than Monte Carlo noise, because of the
Euler discretisation bias. The Heston targets contain their own Monte Carlo error (≤ 2.9e-4 standard error), to which the
calibration is exact.

## Experiment 8 – Stability of Model Valuations Beyond Calibration Instruments and Hedging Interpretation
(`results/exp8_valuation_stability.json`, `.png`)

Same coupling as exp6. Non-calibration instruments: puts with six extra strikes at the calibrated maturities and at two extra
times; call prices via put-call parity; lookback, time-average and Asian-put payoffs; discretised delta hedge of the
put `(K−eˣ)⁺` with `|θ| ≤ 3`.

| Metric | log-martingale | box-quadratic |
|---|---|---|
| log-log slope of max non-calibrated put difference vs ‖π_n − π‖ | 1.01 | 1.02 |
| put differences ≤ K·(E sup|X−Y|²)^{1/2} (Step 2 bound) | yes, all scales | yes, all scales |
| path-dependent payoff differences ≤ coupling bound | yes | yes |
| max put difference at ‖π_n−π‖ = 4e-3 / 2.5e-4 (log-martingale) | 3.08e-3 / 1.87e-4 | – |
| hedge-error transfer ≤ c(k+L)·AW₂ bound with c ≤ 1 | yes | yes |

Verdict: continuity of prices of non-calibration instruments and Lipschitz path-dependent payoffs – reproduced
(monotone decay with slope ≈ 1 and always below the coupling bound); call prices through put-call parity – reproduced
(convergence with fixed forwards, which converge as well); hedging transfer – partially reproduced: the paper's
statement uses an unspecified universal constant c and the adapted-Wasserstein distance AW₁; here the transfer of
the hedging error between the two calibrated laws is checked against the AW₂ coupling bound with c = 1, which holds,
but the check is empirical for one hedge and one pair of laws per scale.

## Deviations from the paper

* No data and no numerical example in the paper: all inputs are synthetic (Black-Scholes and Heston reference prices
  generated in `data/generate_synthetic.py`; one-dimensional model, two maturities, three strikes each). All numerical
  parameters (grid, steps, cost parameters, bounds `C`, `κ`, price perturbation sizes) are chosen for the replication
  and are not specified in the paper.
* The unbounded domain R^d is truncated to [−4, 4] with a 401-node grid; boundary effects are not analysed in the paper.
* The primal program of exp2 is solved on a coarser 61-node grid than the HJB dual (cvxpy), so V − D includes discretisation error.
* The smooth log-martingale Hamiltonian `h` is a replication choice (the paper only states the form `h(b−a/2)` in Remark 3.3).
* The AW₂ and Wasserstein quantities are upper bounds from a single common-Brownian-motion coupling, as in the proof of
  Theorem 3.2, not computed distances; W₁ is used for marginal comparisons in exp1.
* Price perturbations are small (≤ 4e-3) because the cost with bounded β has a narrow admissible set; larger perturbations
  leave int(P).
* Monte Carlo runs use Euler-Maruyama with 200–400 steps; the resulting weak-discretisation bias exceeds the Monte Carlo
  standard error in several price checks (z-scores up to 5.7 in exp7, 5.2 in exp4).
* Hedging transfer (exp8) uses AW₂-bound with c = 1 in place of the AW₁ estimate with the paper's unspecified universal constant.

## Not reproduced

* Verification of Assumption 5 / Assumption 1 of the companion article (uniform ellipticity, Lipschitz second derivatives) is not performed
  in general: the companion article's statement is not part of this paper; only the discretised examples are checked.
* The equality V = V_M of Proposition 1.1 is checked through the cost inequality for one path-dependent law, not by solving both
  infimum problems over their full admissible classes.
* The superposition principle (converse direction of Theorem 1.2) and the measure representation (Riesz-Markov) of the
  proof of Theorem 2.1 have no numerical counterpart and are not tested.
* Extension to random initial conditions (Remark 3.6) and dimension d > 1 are not tested.
