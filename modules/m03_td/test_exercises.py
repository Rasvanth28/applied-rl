import gymnasium as gym
import numpy as np
import pytest

from rlcore import load_exercise

ex = load_exercise(__file__)
TRUE_V = np.arange(1, 6) / 6


def test_mc_first_vs_every_visit_by_hand():
    # s0 -> s1 -> s0 -> terminal(2), rewards 1, 2, 3, gamma=1
    ep = [(0, 0, 1.0, 1, False), (1, 0, 2.0, 0, False), (0, 0, 3.0, 2, True)]
    V_first = ex.mc_prediction([ep], 3, 1.0, first_visit=True)
    V_every = ex.mc_prediction([ep], 3, 1.0, first_visit=False)
    assert V_first[0] == pytest.approx(6.0)
    assert V_every[0] == pytest.approx((6.0 + 3.0) / 2)
    assert V_first[1] == pytest.approx(5.0)


def test_mc_discounting():
    ep = [(0, 0, 0.0, 1, False), (1, 0, 0.0, 2, False), (2, 0, 1.0, 3, True)]
    V = ex.mc_prediction([ep], 4, 0.5)
    np.testing.assert_allclose(V, [0.25, 0.5, 1.0, 0.0])


def test_mc_random_walk_converges():
    eps = ex.random_walk_episodes(3000, np.random.default_rng(0))
    V = ex.mc_prediction(eps, 7, 1.0)
    np.testing.assert_allclose(V[1:6], TRUE_V, atol=0.03)


def test_td0_single_transitions():
    ep = [(0, 0, 1.0, 1, False), (1, 0, 2.0, 2, True)]
    V = ex.td0_prediction([ep], 3, alpha=0.5, gamma=0.9, init_value=1.0)
    # V0 <- 1 + .5(1 + .9*1 - 1) = 1.45 ; V1 <- 1 + .5(2 + 0 - 1) = 1.5 ; terminal 2 -> 0
    np.testing.assert_allclose(V, [1.45, 1.5, 0.0])


def test_td0_random_walk_converges():
    eps = ex.random_walk_episodes(2000, np.random.default_rng(1))
    V = ex.td0_prediction(eps, 7, alpha=0.02, gamma=1.0, init_value=0.5)
    np.testing.assert_allclose(V[1:6], TRUE_V, atol=0.06)


def test_td_lambda_zero_equals_td0():
    eps = ex.random_walk_episodes(50, np.random.default_rng(2))
    a = ex.td_lambda_prediction(eps, 7, 0.1, 1.0, lam=0.0, init_value=0.5)
    b = ex.td0_prediction(eps, 7, 0.1, 1.0, init_value=0.5)
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_td_lambda_trace_by_hand():
    # one episode s0 -> s1 -> T, reward only at end. gamma=1, lam=0.5, alpha=1, init 0
    ep = [(0, 0, 0.0, 1, False), (1, 0, 1.0, 2, True)]
    V = ex.td_lambda_prediction([ep], 3, alpha=1.0, gamma=1.0, lam=0.5)
    # step1: delta=0. step2: delta=1, z=[0.5,1] -> V=[0.5, 1]
    np.testing.assert_allclose(V, [0.5, 1.0, 0.0])


def test_epsilon_greedy_tiebreak():
    rng = np.random.default_rng(0)
    picks = {ex.epsilon_greedy(np.zeros(4), 0.0, rng) for _ in range(200)}
    assert picks == {0, 1, 2, 3}


def test_q_learning_finds_optimal_cliff_path():
    env = gym.make("CliffWalking-v1")
    Q, returns = ex.q_learning(env, 500, 0.2, 1.0, 0.1, np.random.default_rng(0))
    assert len(returns) == 500
    assert ex.greedy_rollout(env, Q) == -13  # hugs the cliff edge


@pytest.mark.parametrize("algo", ["sarsa", "expected_sarsa", "double_q_learning"])
def test_finds_a_safe_path(algo):
    env = gym.make("CliffWalking-v1")
    Q, returns = getattr(ex, algo)(env, 1000, 0.2, 1.0, 0.1, np.random.default_rng(0))
    G = ex.greedy_rollout(env, Q)
    assert -17 <= G <= -13


def test_sarsa_safer_online_than_q_learning():
    env = gym.make("CliffWalking-v1")
    s = np.mean([ex.sarsa(env, 500, 0.5, 1.0, 0.1, np.random.default_rng(k))[1][-200:].mean() for k in range(3)])
    q = np.mean([ex.q_learning(env, 500, 0.5, 1.0, 0.1, np.random.default_rng(k))[1][-200:].mean() for k in range(3)])
    assert s > q, "S&B Fig 6.4: SARSA has better ONLINE return because it accounts for its own exploration"
