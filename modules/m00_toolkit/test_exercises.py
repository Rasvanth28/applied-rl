import math

import numpy as np
import pytest
import torch

from rlcore import load_exercise

ex = load_exercise(__file__)


# ---------------------------------------------------------------- Part A
def test_part_a_running_mean():
    assert ex.running_mean([2, 4, 9]) == pytest.approx([2.0, 3.0, 5.0])
    assert ex.running_mean([]) == []


def test_part_a_all_argmax():
    assert ex.all_argmax([1, 5, 2, 5]) == [1, 3]
    assert ex.all_argmax([7]) == [0]


def test_part_a_discounted_sum():
    assert ex.discounted_sum([1, 1, 1], 0.5) == pytest.approx(1.75)
    assert ex.discounted_sum([0, 0, 10], 0.9) == pytest.approx(8.1)
    assert ex.discounted_sum([], 0.9) == 0


def test_part_a_one_hot():
    out = ex.one_hot([2, 0], 3)
    assert isinstance(out, np.ndarray) and out.shape == (2, 3)
    np.testing.assert_array_equal(out, [[0, 0, 1], [1, 0, 0]])


def test_part_a_normalize_rows():
    out = ex.normalize_rows([[1, 1, 2], [0, 5, 5]])
    np.testing.assert_allclose(out, [[0.25, 0.25, 0.5], [0, 0.5, 0.5]])


# ---------------------------------------------------------------- Part B
def test_part_b_estimate_pi():
    est = ex.estimate_pi(200_000, np.random.default_rng(0))
    assert est == pytest.approx(math.pi, abs=0.02)


def test_part_b_expectation_and_variance():
    # a fair die
    v, p = np.arange(1, 7), np.full(6, 1 / 6)
    assert ex.expectation(v, p) == pytest.approx(3.5)
    assert ex.variance(v, p) == pytest.approx(35 / 12)


def test_part_b_sample_categorical():
    probs = [0.1, 0.6, 0.3]
    s = ex.sample_categorical(probs, 100_000, np.random.default_rng(0))
    assert len(s) == 100_000 and set(np.unique(s)) <= {0, 1, 2}
    freq = np.bincount(s, minlength=3) / len(s)
    np.testing.assert_allclose(freq, probs, atol=0.01)


def test_part_b_beta_posterior():
    a, b, mean = ex.beta_posterior(7, 3)
    assert (a, b) == (8, 4)
    assert mean == pytest.approx(8 / 12)


def test_part_b_maximisation_bias():
    rng = np.random.default_rng(0)
    m = ex.expected_max_of_noisy([1.0, 1.0, 1.0, 1.0], 0.5, 20_000, rng)
    assert m > 1.4, "the max of noisy estimates should be clearly above the true max (1.0)"
    assert ex.expected_max_of_noisy([1.0, 1.0], 0.0, 100, rng) == pytest.approx(1.0)


def test_part_b_bootstrap_ci():
    rng = np.random.default_rng(0)
    data = rng.normal(5.0, 1.0, 200)
    lo, hi = ex.bootstrap_ci(data, 2000, rng)
    assert lo < data.mean() < hi
    assert 0.2 < hi - lo < 0.4  # ≈ 2 * 1.96 * 1/sqrt(200) = 0.28


# ---------------------------------------------------------------- Part C
def test_part_c_matvec():
    assert ex.matvec([[1, 2], [3, 4]], [5, 6]) == pytest.approx([17, 39])


def test_part_c_stationary_distribution():
    P = np.array([[0.9, 0.1], [0.5, 0.5]])
    d = ex.stationary_distribution(P)
    np.testing.assert_allclose(d, [5 / 6, 1 / 6], atol=1e-8)
    np.testing.assert_allclose(d @ P, d, atol=1e-8)


def test_part_c_ridge_regression():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    w_true = np.array([1.0, -2.0, 0.5])
    y = X @ w_true
    np.testing.assert_allclose(ex.ridge_regression(X, y, 0.0), w_true, atol=1e-8)
    w_big = ex.ridge_regression(X, y, 1e6)
    assert np.linalg.norm(w_big) < 0.01, "huge penalty should shrink weights to ~0"


def test_part_c_mrp_values():
    # two states: state 0 gives reward 1 and moves to state 1; state 1 gives 0 and stays.
    P = np.array([[0.0, 1.0], [0.0, 1.0]])
    r = np.array([1.0, 0.0])
    np.testing.assert_allclose(ex.mrp_values(P, r, 0.9), [1.0, 0.0])
    # a single state that always pays 1: v = 1 / (1 - γ)
    np.testing.assert_allclose(ex.mrp_values([[1.0]], [1.0], 0.9), [10.0])


# ---------------------------------------------------------------- Part D
def test_part_d_numerical_grad():
    f = lambda x: (x**2).sum() + 3 * x[0]
    g = ex.numerical_grad(f, np.array([1.0, -2.0]))
    np.testing.assert_allclose(g, [5.0, -4.0], atol=1e-6)


def test_part_d_gradient_descent():
    x0 = np.array([5.0, -3.0])
    x = ex.gradient_descent(lambda x: 2 * (x - np.array([1.0, 2.0])), x0, 0.1, 200)
    np.testing.assert_allclose(x, [1.0, 2.0], atol=1e-6)
    np.testing.assert_array_equal(x0, [5.0, -3.0])  # x0 must not be modified


def test_part_d_mse_and_grad():
    rng = np.random.default_rng(1)
    X, y, w = rng.normal(size=(20, 3)), rng.normal(size=20), rng.normal(size=3)
    loss, grad = ex.mse_and_grad(w, X, y)
    assert loss == pytest.approx(np.mean((X @ w - y) ** 2))
    num = ex.numerical_grad(lambda w_: np.mean((X @ w_ - y) ** 2), w)
    np.testing.assert_allclose(grad, num, atol=1e-6)


def test_part_d_softmax_and_logsumexp():
    p = ex.softmax(np.array([1000.0, 1000.0, 0.0]))
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p, [0.5, 0.5, 0.0], atol=1e-12)
    np.testing.assert_allclose(ex.softmax(np.array([[1.0, 2.0], [0.0, 0.0]])).sum(-1), [1.0, 1.0])
    assert ex.logsumexp(np.array([1000.0, 1000.0])) == pytest.approx(1000 + math.log(2))


def test_part_d_autograd_simple():
    a, b = ex.Value(2.0), ex.Value(-3.0)
    c = a * b + a          # dc/da = b + 1 = -2 ; dc/db = a = 2
    c.backward()
    assert c.data == pytest.approx(-4.0)
    assert a.grad == pytest.approx(-2.0) and b.grad == pytest.approx(2.0)


def test_part_d_autograd_neuron_matches_numerical():
    def neuron(w1, w2, b, x1=0.5, x2=-1.5):
        return (w1 * x1 + w2 * x2 + b).tanh()

    w = [ex.Value(0.3), ex.Value(-0.7), ex.Value(0.1)]
    out = neuron(*w) * neuron(*w).exp()   # reuse of the same Values: gradients must accumulate
    out.backward()
    f = lambda v: math.tanh(v[0] * 0.5 + v[1] * -1.5 + v[2]) * math.exp(math.tanh(v[0] * 0.5 + v[1] * -1.5 + v[2]))
    num = ex.numerical_grad(lambda v: f(v), np.array([0.3, -0.7, 0.1]))
    np.testing.assert_allclose([v.grad for v in w], num, atol=1e-6)


# ---------------------------------------------------------------- Part E
def test_part_e_gather_actions():
    q = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    torch.testing.assert_close(ex.gather_actions(q, torch.tensor([2, 0])), torch.tensor([3.0, 4.0]))


def test_part_e_td_target():
    next_q = torch.tensor([[1.0, 5.0], [2.0, 0.0]], requires_grad=True)
    y = ex.td_target(torch.tensor([1.0, 1.0]), next_q, torch.tensor([0.0, 1.0]), 0.5)
    torch.testing.assert_close(y, torch.tensor([3.5, 1.0]))
    assert not y.requires_grad, "targets must be detached"


def test_part_e_fit_sine():
    torch.set_num_threads(1)
    model, loss = ex.fit_sine(seed=0)
    assert isinstance(loss, float)
    assert loss < 0.01
    with torch.no_grad():
        assert abs(model(torch.tensor([[1.0]])).item() - math.sin(1.0)) < 0.1


# ---------------------------------------------------------------- Part F
def test_part_f_run_episodes():
    rets = ex.run_episodes("CartPole-v1", lambda o: 0, 5, seed=0)
    assert len(rets) == 5 and all(5 <= r <= 20 for r in rets), "always-left falls over in ~10 steps"


def test_part_f_cartpole_heuristic():
    rets = ex.run_episodes("CartPole-v1", ex.cartpole_heuristic, 20, seed=0)
    assert np.mean(rets) >= 195
