# Guide for coding agents

Implements numerical checks of Chassagneux, Crépey, Loeper, Ruelland, *Well-Posedness of Semimartingale Optimal
Transport with Partial Marginal Constraints for Model Calibration* (arXiv:2611.17902). The paper has no data or
numerical example; all inputs are synthetic (`data/generate_synthetic.py`).

## Layout
* `src/` flat modules: `config.py` (all parameters, module-level), `hamiltonian.py`, `hjb_solver.py` (HJB cascade,
  linearised pricing, Fokker-Planck, dual calibration), `primal_convex.py`, `sde.py`, `markov_projection.py`, `reporting.py`.
* `exp/exp1_…exp8_….py`: one experiment each; they write aggregate `.json` and `.png` files to `results/`.
* `tests/`: pytest suite (unit tests on small inputs, reduced experiment workflows).
* `results/RESULTS.md`: findings, verdicts, deviations, items not reproduced.

## Commands
* Setup: `pip install -r requirements.txt`
* Tests: `python -m pytest -q` (also `python -m pytest -m "not market_data"`; no test uses market data)
* Experiments: `python -m exp.exp1_markovian_projection`, `exp2_duality`, `exp3_hjb_cascade`, `exp4_uniqueness`,
  `exp5_strong_convexity`, `exp6_aw2_continuity`, `exp7_calibration`, `exp8_valuation_stability`; `./reproduce.sh` runs all.
  There is a single configuration (the paper has no numerical setting); it is the full one.

## Conventions
* Parameters only in `src/config.py`, each with a comment on meaning, unit and source.
* No market data is used; if added, load it only through `data/data_loader.py` with keys in an uncommitted `.env`.
* Never commit time series; `results/` holds aggregate metrics and static figures only.
* After rerunning an experiment its files in `results/` are overwritten; check the numbers and verdicts in
  `results/RESULTS.md` against the new files and update them by hand.
