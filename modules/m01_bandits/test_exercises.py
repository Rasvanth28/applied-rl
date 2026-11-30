import numpy as np
import pytest

from rlcore import load_exercise

ex = load_exercise(__file__)


# ---------------------------------------------------------------- ε-greedy
def test_eps_greedy_sample_average_is_exact_mean():
    agent = ex.EpsilonGreedy(3, epsilon=0.0)
    rewards = [1.0, 3.0, 5.0, 2.0]
    for r in rewards:
        agent.update(1, r)
    assert agent.N[1] == 4
    assert agent.Q[1] == pytest.approx(np.mean(rewards))
    assert agent.Q[0] == 0.0 and agent.Q[2] == 0.0


def test_eps_greedy_constant_step_is_exponential_recency_weighted():
    alpha, q0 = 0.1, 5.0
    agent = ex.EpsilonGreedy(1, 0.0, step_size=alpha, initial_value=q0)
    rs = [1.0, 2.0, 0.0, 4.0]
    for r in rs:
        agent.update(0, r)
    n = len(rs)
    expected = (1 - alpha) ** n * q0 + sum(alpha * (1 - alpha) ** (n - 1 - i) * r for i, r in enumerate(rs))
    assert agent.Q[0] == pytest.approx(expected)


def test_eps_greedy_greedy_and_random_tiebreak():
    rng = np.random.default_rng(0)
    agent = ex.EpsilonGreedy(4, epsilon=0.0)
    agent.Q[:] = [0.0, 2.0, 2.0, 1.0]
    picks = {agent.select(rng) for _ in range(200)}
    assert picks == {1, 2}, "greedy must break ties randomly among maximisers only"


def test_eps_greedy_explores_at_rate_epsilon():
    rng = np.random.default_rng(1)
    agent = ex.EpsilonGreedy(10, epsilon=0.3)
    agent.Q[3] = 10.0
    picks = np.array([agent.select(rng) for _ in range(20_000)])
    # P(non-greedy) = ε * 9/10 = 0.27
    assert np.mean(picks != 3) == pytest.approx(0.27, abs=0.015)


# ---------------------------------------------------------------- UCB
def test_ucb_plays_each_arm_once_first():
    rng = np.random.default_rng(0)
    agent = ex.UCB1(5)
    order = []
    for _ in range(5):
        a = agent.select(rng)
        order.append(a)
        agent.update(a, 0.0)
    assert order == [0, 1, 2, 3, 4]


def test_ucb_formula():
    rng = np.random.default_rng(0)
    agent = ex.UCB1(2, c=1.0)
    # arm0: 1 pull, reward 0.6 ; arm1: 9 pulls, avg 0.8  -> t=10
    agent.update(0, 0.6)
    for _ in range(9):
        agent.update(1, 0.8)
    # bonus0 = sqrt(ln10/1)=1.517 -> 2.117 ; bonus1 = sqrt(ln10/9)=0.506 -> 1.306
    assert agent.select(rng) == 0


def test_ucb_beats_eps_greedy_regret():
    probs = [0.3, 0.5, 0.7]
    ucb, eg = [], []
    for s in range(10):
        ucb.append(ex.run(ex.UCB1(3, c=2.0), ex.BernoulliBandit(probs), 3000, np.random.default_rng(s))[1][-1])
        eg.append(ex.run(ex.EpsilonGreedy(3, 0.2), ex.BernoulliBandit(probs), 3000, np.random.default_rng(s))[1][-1])
    assert np.mean(ucb) < np.mean(eg)


# ---------------------------------------------------------------- Thompson
def test_thompson_conjugate_update():
    agent = ex.ThompsonBernoulli(2)
    for r in [1, 1, 0, 1]:
        agent.update(0, float(r))
    np.testing.assert_allclose(agent.alpha, [4.0, 1.0])
    np.testing.assert_allclose(agent.beta, [2.0, 1.0])


def test_thompson_low_regret():
    regrets = [ex.run(ex.ThompsonBernoulli(3), ex.BernoulliBandit([0.3, 0.5, 0.7]), 3000,
                      np.random.default_rng(s))[1][-1] for s in range(10)]
    assert np.mean(regrets) < 25


# ---------------------------------------------------------------- gradient bandit
def test_gradient_bandit_policy_is_stable_softmax():
    agent = ex.GradientBandit(3, alpha=0.1)
    agent.H[:] = [1000.0, 1000.0, 0.0]
    pi = agent.policy()
    assert np.all(np.isfinite(pi))
    np.testing.assert_allclose(pi, [0.5, 0.5, 0.0], atol=1e-9)


def test_gradient_bandit_single_update_by_hand():
    agent = ex.GradientBandit(3, alpha=0.5, use_baseline=True)
    agent.update(2, 3.0)  # pi uniform, baseline 0 before update
    expected = 0.5 * 3.0 * (np.array([0, 0, 1.0]) - 1 / 3)
    np.testing.assert_allclose(agent.H, expected)
    assert agent.baseline == pytest.approx(3.0)
    agent.update(0, 1.0)  # now baseline=3 -> (1-3) = -2
    pi = np.exp(expected - expected.max()); pi /= pi.sum()
    expected2 = expected + 0.5 * (1.0 - 3.0) * (np.array([1.0, 0, 0]) - pi)
    np.testing.assert_allclose(agent.H, expected2)


def test_gradient_bandit_learns():
    rng = np.random.default_rng(0)
    bandit = ex.GaussianBandit([4.0, 4.5, 6.0, 3.0])
    agent = ex.GradientBandit(4, alpha=0.1)
    ex.run(agent, bandit, 2000, rng)
    assert agent.policy()[2] > 0.8


# ---------------------------------------------------------------- LinUCB
def test_linucb_learns_linear_payoffs():
    rng = np.random.default_rng(0)
    d, k = 5, 4
    theta = rng.normal(size=(k, d))
    agent = ex.LinUCB(k, d, alpha=0.5)
    correct = []
    for t in range(2000):
        x = rng.normal(size=d)
        a = agent.select(x, rng)
        r = theta[a] @ x + rng.normal(0, 0.1)
        agent.update(a, x, r)
        correct.append(a == int(np.argmax(theta @ x)))
    assert np.mean(correct[-500:]) > 0.9


def test_linucb_update_shapes():
    agent = ex.LinUCB(2, 3, alpha=1.0, ridge=2.0)
    x = np.array([1.0, 0.0, 2.0])
    agent.update(1, x, 0.5)
    np.testing.assert_allclose(agent.A[1], 2 * np.eye(3) + np.outer(x, x))
    np.testing.assert_allclose(agent.b[1], 0.5 * x)
    np.testing.assert_allclose(agent.A[0], 2 * np.eye(3))
