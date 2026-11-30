import numpy as np
import pytest

from rlcore import load_exercise

ex = load_exercise(__file__)

GAMMA = 0.9


@pytest.fixture
def mdp():
    return ex.random_mdp(12, 3, np.random.default_rng(0))


def random_policy(S, A, rng):
    pi = rng.random((S, A))
    return pi / pi.sum(1, keepdims=True)


def test_exact_evaluation_satisfies_bellman(mdp):
    P, R = mdp
    pi = random_policy(12, 3, np.random.default_rng(1))
    V = ex.policy_evaluation_exact(P, R, GAMMA, pi)
    r_pi = (pi * R).sum(1)
    P_pi = np.einsum("sa,sat->st", pi, P)
    np.testing.assert_allclose(V, r_pi + GAMMA * P_pi @ V, atol=1e-10)


def test_iterative_matches_exact(mdp):
    P, R = mdp
    pi = random_policy(12, 3, np.random.default_rng(2))
    np.testing.assert_allclose(ex.policy_evaluation(P, R, GAMMA, pi),
                               ex.policy_evaluation_exact(P, R, GAMMA, pi), atol=1e-7)


def test_q_from_v_and_greedy(mdp):
    P, R = mdp
    V = np.arange(12, dtype=float)
    Q = ex.q_from_v(P, R, GAMMA, V)
    assert Q.shape == (12, 3)
    np.testing.assert_allclose(Q[4, 1], R[4, 1] + GAMMA * P[4, 1] @ V)
    pi = ex.greedy_policy(Q)
    assert pi.shape == (12, 3)
    np.testing.assert_allclose(pi.sum(1), 1.0)
    assert np.all(pi.argmax(1) == Q.argmax(1))


def test_vi_and_pi_agree_and_are_optimal(mdp):
    P, R = mdp
    V_vi, pi_vi, _ = ex.value_iteration(P, R, GAMMA)
    pi_pi, V_pi, n = ex.policy_iteration(P, R, GAMMA)
    np.testing.assert_allclose(V_vi, V_pi, atol=1e-6)
    assert ex.bellman_optimality_residual(P, R, GAMMA, V_vi) < 1e-8
    # optimal policy's value must dominate random policies everywhere
    rng = np.random.default_rng(3)
    for _ in range(20):
        V_rand = ex.policy_evaluation_exact(P, R, GAMMA, random_policy(12, 3, rng))
        assert np.all(V_pi >= V_rand - 1e-9)
    assert n < 20, "policy iteration typically converges in very few iterations"


def test_value_iteration_is_a_gamma_contraction(mdp):
    P, R = mdp
    _, _, deltas = ex.value_iteration(P, R, GAMMA, tol=1e-9)
    assert len(deltas) > 10
    big = deltas > 1e-6  # below this, float round-off dominates
    d = deltas[big]
    assert np.all(d[1:] <= GAMMA * d[:-1] + 1e-12)


def test_policy_iteration_terminates_with_ties():
    # two identical actions everywhere -> Q ties; naive implementations loop forever
    P = np.zeros((3, 2, 3))
    P[:, :, 0] = 1.0
    R = np.ones((3, 2))
    pi, V, n = ex.policy_iteration(P, R, 0.5)
    assert n < 10
    np.testing.assert_allclose(V, 2.0)


def test_gridworld_policy_goes_to_goal():
    layout = ["...G",
              ".#.X",
              "S..."]
    P, R, info = ex.gridworld(layout, slip=0.0, step_reward=-0.04)
    V, pi, _ = ex.value_iteration(P, R, 0.99)
    idx = info["idx"]
    assert pi[idx[(0, 2)]].argmax() == 1  # next to goal -> go right
    assert pi[idx[(2, 0)]].argmax() == 0  # start -> go up (shortest safe path)
    assert V[idx[(0, 2)]] > V[idx[(2, 0)]]
