"""Tests of the AW_2 / calibration / valuation-stability workflows on reduced configurations."""

import numpy as np
import pytest

from data.generate_synthetic import bs_put_price
from exp import exp6_aw2_continuity, exp7_calibration, exp8_valuation_stability
from exp.exp2_duality import hamiltonians
from src import config
from src.hjb_solver import calibrate, forward_flow, make_problem, reference_fields, solve_cascade
from src.sde import coupled_aw2_cost


@pytest.fixture()
def reduced_config(monkeypatch):
    monkeypatch.setattr(config, "GRID_POINTS", 101)
    monkeypatch.setattr(config, "STEPS_PER_INTERVAL", 20)
    monkeypatch.setattr(config, "EXP6_PATHS", 4000)
    monkeypatch.setattr(config, "EXP6_STEPS", 40)
    monkeypatch.setattr(config, "EXP6_PRICE_SCALES", (0.004, 0.001))
    monkeypatch.setattr(config, "EXP8_PATHS", 4000)
    monkeypatch.setattr(config, "EXP8_STEPS", 40)
    monkeypatch.setattr(config, "EXP8_PRICE_SCALES", (0.004, 0.001))


@pytest.fixture(scope="module")
def prob():
    return make_problem(hamiltonians()["log_martingale"], half_width=3.0, n_points=81, steps=20)


def test_closed_form_put_matches_shared_black_scholes():
    for k, v in ((0.9, 0.05), (1.0, 0.1), (1.1, 0.2)):
        assert exp7_calibration.black_scholes_put(k, v) == pytest.approx(bs_put_price(k, v), rel=1e-12)


def test_identical_models_have_zero_coupling_cost(prob):
    a, b = reference_fields(prob, config.SIGMA_REF)
    out = coupled_aw2_cost(prob, (a, b), (a, b), 10, 500, seed=1)
    assert out["aw2_squared_cost"] == 0.0 and out["E_sup_sq_distance"] == 0.0


def test_coupling_cost_shrinks_with_price_perturbation(prob):
    a, b = reference_fields(prob, config.SIGMA_REF)
    pi = forward_flow(prob, a, b)["prices"].reshape(-1)
    base = calibrate(prob, pi)
    f0 = solve_cascade(prob, base["lam"])
    costs = []
    for s in (0.004, 0.001):
        cal = calibrate(prob, pi + s * np.ones(prob.MP) / np.sqrt(prob.MP), lam0=base["lam"])
        fn = solve_cascade(prob, cal["lam"])
        costs.append(coupled_aw2_cost(prob, (fn["alpha"], fn["beta"]), (f0["alpha"], f0["beta"]), 10, 2000, seed=2)["aw2_squared_cost"])
    assert 0 < costs[1] < costs[0]


def test_hedge_delta_is_bounded_and_nonpositive_for_put():
    x = np.linspace(-3, 3, 50)
    theta = exp8_valuation_stability.hedge_delta(0.3, x, 1.0, 1.0, 0.3, 0.2)
    assert np.all(theta >= -0.2) and np.all(theta <= 0.0)


def test_exp6_workflow_runs_and_bound_decreases(reduced_config):
    out = exp6_aw2_continuity.run_one(hamiltonians()["log_martingale"])
    r = out["rows"]
    assert r[1]["aw2_upper_bound"] < r[0]["aw2_upper_bound"]
    assert all(x["calibration_grad_error"] < 1e-8 for x in r)


def test_exp8_workflow_puts_and_payoffs_within_coupling_bound(reduced_config):
    out = exp8_valuation_stability.run_one(hamiltonians()["box_quadratic"])
    assert out["put_difference_below_coupling_bound"]
    assert out["payoff_differences_below_coupling_bound"]


def test_exp7_calibration_matches_prices(reduced_config):
    p = make_problem(hamiltonians()["log_martingale"])
    res = exp7_calibration.calibrate_and_verify(p, exp7_calibration.piecewise_bs_prices(p), "black_scholes")
    assert res["tolerance_met"]
    assert res["linearised_vs_fokker_planck_sup"] < 1e-9
