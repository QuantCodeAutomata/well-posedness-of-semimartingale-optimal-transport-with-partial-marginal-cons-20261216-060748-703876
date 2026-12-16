"""Unit tests of the shared numerical components on small synthetic problems."""

import numpy as np
import pytest
from scipy.stats import norm

from data.generate_synthetic import bs_put_price, reference_prices, simulate_path_dependent_law
from src import config
from src.hamiltonian import LogMartingaleHamiltonian, QuadraticBoxHamiltonian
from src.hjb_solver import (calibrate, forward_flow, linearized_prices, make_problem,
                            phi0_and_gradient, phi0_value, reference_fields, solve_cascade)
from src.primal_convex import solve_primal
from src.sde import simulate


def log_ham() -> LogMartingaleHamiltonian:
    return LogMartingaleHamiltonian(config.BETA_MIN, config.BETA_MAX, config.BETA_CENTER, config.H_SMOOTHING)


def box_ham() -> QuadraticBoxHamiltonian:
    return QuadraticBoxHamiltonian(config.BOX_ALPHA_BOUND, config.BETA_MIN, config.BETA_MAX, config.BOX_ALPHA_REF, config.BOX_BETA_REF)


@pytest.fixture(scope="module")
def small_problem():
    return make_problem(log_ham(), half_width=3.0, n_points=61, steps=15)


def test_bs_put_price_matches_known_value():
    # ATM put with total variance 0.04 and zero rates: 2 N(sigma/2) - 1
    assert bs_put_price(1.0, 0.04) == pytest.approx(2 * norm.cdf(0.1) - 1, abs=1e-12)


def test_reference_prices_shape_and_monotone_in_strike():
    pi = reference_prices()
    assert pi.shape == (len(config.MATURITIES), len(config.STRIKES))
    assert np.all(np.diff(pi, axis=1) > 0)


@pytest.mark.parametrize("ham_factory", [log_ham, box_ham])
def test_feedback_is_gradient_of_hamiltonian(ham_factory):
    ham = ham_factory()
    a, b, e = 0.3, -0.2, 1e-6
    alpha, beta = ham.feedback(np.array(a), np.array(b))
    d_a = (ham.value(np.array(a + e), np.array(b)) - ham.value(np.array(a - e), np.array(b))) / (2 * e)
    d_b = (ham.value(np.array(a), np.array(b + e)) - ham.value(np.array(a), np.array(b - e))) / (2 * e)
    assert d_a == pytest.approx(float(alpha), abs=1e-6)
    assert d_b == pytest.approx(float(beta), abs=1e-6)


@pytest.mark.parametrize("ham_factory", [log_ham, box_ham])
def test_fenchel_equality_at_feedback(ham_factory):
    ham = ham_factory()
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=50), rng.normal(size=50)
    alpha, beta = ham.feedback(a, b)
    assert np.all(ham.in_domain(alpha, beta))
    np.testing.assert_allclose(alpha * a + beta * b - ham.cost(alpha, beta), ham.value(a, b), atol=1e-10)
    assert np.all(beta > 0)


def test_fenchel_inequality_for_random_domain_points():
    ham = box_ham()
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=200), rng.normal(size=200)
    al = rng.uniform(-ham.alpha_bound, ham.alpha_bound, 200)
    be = rng.uniform(ham.beta_min, ham.beta_max, 200)
    assert np.all(al * a + be * b - ham.cost(al, be) <= ham.value(a, b) + 1e-12)


def test_gradient_of_phi0_matches_finite_differences_and_linearized_equation(small_problem):
    lam = np.array([1.0, -2.0, 3.0, 0.5, 1.0, -1.0])
    _, grad, full = phi0_and_gradient(small_problem, lam)
    for i in range(6):
        e = np.zeros(6)
        e[i] = 1e-6
        fd = (phi0_value(small_problem, lam + e) - phi0_value(small_problem, lam - e)) / 2e-6
        assert fd == pytest.approx(grad[i], abs=1e-8)
    lin = linearized_prices(small_problem, full["alpha"], full["beta"]).reshape(-1)
    np.testing.assert_allclose(lin, grad, atol=1e-12)


def test_phi0_is_convex_along_random_segments(small_problem):
    rng = np.random.default_rng(2)
    for _ in range(10):
        l1, l2 = rng.normal(scale=3, size=6), rng.normal(scale=3, size=6)
        th = rng.uniform()
        mid = phi0_value(small_problem, (1 - th) * l1 + th * l2)
        assert mid <= (1 - th) * phi0_value(small_problem, l1) + th * phi0_value(small_problem, l2) + 1e-12


def test_zero_multiplier_gives_zero_value(small_problem):
    assert solve_cascade(small_problem, np.zeros(6))["Phi0"] == 0.0


def test_calibration_recovers_prices(small_problem):
    a, b = reference_fields(small_problem, config.SIGMA_REF)
    pi = forward_flow(small_problem, a, b)["prices"]
    res = calibrate(small_problem, pi.reshape(-1))
    assert res["grad_error"] < 1e-9
    _, grad, _ = phi0_and_gradient(small_problem, res["lam"])
    np.testing.assert_allclose(grad, pi.reshape(-1), atol=1e-9)


@pytest.mark.parametrize("ham_factory", [log_ham, box_ham])
def test_strong_duality_between_convex_primal_and_hjb_dual(ham_factory):
    pr = make_problem(ham_factory(), half_width=3.0, n_points=41, steps=8)
    a, b = reference_fields(pr, config.SIGMA_REF)
    pi = forward_flow(pr, a, b)["prices"]
    dual = calibrate(pr, pi.reshape(-1))["value"]
    primal = solve_primal(pr, pi)["value"]
    assert primal == pytest.approx(dual, rel=1e-4)


def test_common_noise_with_identical_models_gives_identical_paths(small_problem):
    a, b = reference_fields(small_problem, config.SIGMA_REF)
    x1, x2 = simulate(small_problem, [(a, b), (a, b)], 20, 500, seed=3)
    np.testing.assert_array_equal(x1, x2)


def test_simulated_log_martingale_reproduces_prices(small_problem):
    a, b = reference_fields(small_problem, config.SIGMA_REF)
    (x,) = simulate(small_problem, [(a, b)], 100, 100_000, seed=4)
    assert np.mean(np.exp(x)) == pytest.approx(1.0, abs=0.01)


def test_path_dependent_law_shapes():
    out = simulate_path_dependent_law(100, 20, 1.0, seed=0)
    assert out["paths"].shape == (21, 100) and out["alpha"].shape == (20, 100)
    assert np.all(out["beta"] > 0)
