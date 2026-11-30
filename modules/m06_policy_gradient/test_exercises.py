import numpy as np
import pytest
import torch
from torch.distributions import Normal

from rlcore import load_exercise

ex = load_exercise(__file__)


def test_discounted_returns():
    np.testing.assert_allclose(ex.discounted_returns([1.0, 0.0, 2.0], 0.5), [1.5, 1.0, 2.0])
    np.testing.assert_allclose(ex.discounted_returns([1.0] * 4, 1.0), [4, 3, 2, 1])


def test_categorical_policy():
    torch.manual_seed(0)
    pi = ex.CategoricalPolicy(4, 3)
    d = pi(torch.randn(5, 4))
    a = d.sample()
    assert a.shape == (5,)
    assert d.log_prob(a).shape == (5,)
    torch.testing.assert_close(d.probs.sum(-1), torch.ones(5))


def test_gaussian_policy_log_prob_sums_over_dims():
    torch.manual_seed(0)
    pi = ex.GaussianPolicy(3, 2, init_log_std=-0.5)
    assert isinstance(pi.log_std, torch.nn.Parameter) and pi.log_std.shape == (2,)
    torch.testing.assert_close(pi.log_std.data, torch.full((2,), -0.5))
    obs = torch.randn(6, 3)
    d = pi(obs)
    a = d.sample()
    assert a.shape == (6, 2) and d.log_prob(a).shape == (6,)
    mean = d.mean
    manual = Normal(mean, pi.log_std.exp()).log_prob(a).sum(-1)
    torch.testing.assert_close(d.log_prob(a), manual)


def test_reinforce_loss_blocks_advantage_gradient():
    logp = torch.tensor([-1.0, -2.0], requires_grad=True)
    adv = torch.tensor([2.0, -1.0], requires_grad=True)
    loss = ex.reinforce_loss(logp, adv)
    assert loss.item() == pytest.approx(-(-2.0 + 2.0) / 2)
    loss.backward()
    torch.testing.assert_close(logp.grad, torch.tensor([-1.0, 0.5]))
    assert adv.grad is None or torch.all(adv.grad == 0)


def test_policy_gradient_estimator_is_unbiased():
    """The score-function estimator, averaged over many samples, must match the analytic gradient
    of J(θ) = Σ_a softmax(θ)_a r_a, which is  π ⊙ (r - πᵀr)."""
    torch.manual_seed(0)
    theta = torch.tensor([0.2, -0.3, 0.5], requires_grad=True)
    r = torch.tensor([1.0, 3.0, 2.0])
    dist = torch.distributions.Categorical(logits=theta)
    a = dist.sample((200_000,))
    loss = ex.reinforce_loss(dist.log_prob(a), r[a])
    loss.backward()
    pi = torch.softmax(theta.detach(), 0)
    analytic = pi * (r - pi @ r)
    torch.testing.assert_close(-theta.grad, analytic, atol=0.01, rtol=0)


def test_gae_by_hand():
    r = [1.0, 1.0, 1.0]
    v = [0.5, 0.5, 0.5]
    adv, ret = ex.compute_gae(r, v, [0, 0, 0], last_value=0.5, gamma=0.9, lam=0.5)
    d = 1 + 0.9 * 0.5 - 0.5  # every delta = 0.95
    a2 = d; a1 = d + 0.45 * a2; a0 = d + 0.45 * a1
    np.testing.assert_allclose(adv, [a0, a1, a2])
    np.testing.assert_allclose(ret, np.array([a0, a1, a2]) + 0.5)


def test_gae_lambda_limits_and_termination():
    rng = np.random.default_rng(0)
    r, v = rng.normal(size=6), rng.normal(size=6)
    term = np.array([0, 0, 1, 0, 0, 0])
    last, g = 0.7, 0.95
    # λ = 0  -> one-step TD errors
    adv0, _ = ex.compute_gae(r, v, term, last, g, 0.0)
    nv = np.append(v[1:], last) * (1 - term)
    np.testing.assert_allclose(adv0, r + g * nv - v)
    # λ = 1  -> discounted returns (bootstrapped at the end, cut at termination) minus V
    adv1, ret1 = ex.compute_gae(r, v, term, last, g, 1.0)
    G = np.zeros(6); nxt = last
    for t in reversed(range(6)):
        nxt = r[t] + g * nxt * (1 - term[t]); G[t] = nxt
    np.testing.assert_allclose(adv1, G - v)
    np.testing.assert_allclose(ret1, G)


@pytest.mark.slow
def test_reinforce_solves_cartpole():
    torch.set_num_threads(1)
    out = ex.train_reinforce(ex.PGConfig(seed=0))
    assert out["episode_returns"][-20:].mean() >= 400
