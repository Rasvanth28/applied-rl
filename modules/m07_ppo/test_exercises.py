import math

import numpy as np
import pytest
import torch

from rlcore import load_exercise

ex = load_exercise(__file__)


def test_clip_loss_values():
    old = torch.zeros(4)
    new = torch.log(torch.tensor([1.5, 0.5, 0.5, 1.5]))
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])
    # per-sample objective: min(1.5, 1.2)=1.2 ; min(0.5, 0.8)=0.5 ; min(-0.5, -0.8)=-0.8 ; min(-1.5, -1.2)=-1.5
    loss = ex.ppo_clip_loss(new, old, adv, 0.2)
    assert loss.item() == pytest.approx(-(1.2 + 0.5 - 0.8 - 1.5) / 4, abs=1e-6)


def test_clip_loss_zero_gradient_when_clipped():
    old = torch.zeros(2)
    new = torch.log(torch.tensor([1.5, 0.5])).requires_grad_()
    adv = torch.tensor([1.0, -1.0])  # both already moved "too far" in the improving direction
    ex.ppo_clip_loss(new, old, adv, 0.2).backward()
    torch.testing.assert_close(new.grad, torch.zeros(2))


def test_value_loss():
    nv, ov, ret = torch.tensor([2.0]), torch.tensor([0.0]), torch.tensor([3.0])
    assert ex.value_loss(nv, ov, ret).item() == pytest.approx(0.5)
    # clipped prediction = 0.2 -> (0.2-3)^2 = 7.84 > 1 -> max picks the clipped one
    assert ex.value_loss(nv, ov, ret, clip_coef=0.2).item() == pytest.approx(0.5 * 7.84)


def test_approx_kl_estimator():
    torch.manual_seed(0)
    p = torch.distributions.Categorical(logits=torch.tensor([0.0, 0.3, -0.2]))
    q = torch.distributions.Categorical(logits=torch.tensor([0.1, 0.2, -0.1]))
    a = p.sample((200_000,))
    est = ex.approx_kl(p.log_prob(a), q.log_prob(a))
    true = torch.distributions.kl_divergence(p, q)
    assert est.item() == pytest.approx(true.item(), rel=0.1)
    assert ex.approx_kl(p.log_prob(a), p.log_prob(a)).item() == pytest.approx(0.0)


def test_clip_fraction():
    old = torch.zeros(4)
    new = torch.log(torch.tensor([1.0, 1.1, 1.3, 0.7]))
    assert ex.clip_fraction(old, new, 0.2).item() == pytest.approx(0.5)


def test_actor_critic_interface_and_init():
    torch.manual_seed(0)
    ac = ex.ActorCritic(4, 3)
    obs = torch.randn(10, 4)
    a, logp, ent, v = ac.get_action_and_value(obs)
    assert a.shape == logp.shape == ent.shape == v.shape == (10,)
    assert ac.get_value(obs).shape == (10,)
    # small actor init -> near-uniform policy
    assert torch.allclose(ent, torch.full((10,), math.log(3)), atol=0.01)
    # re-evaluating a given action must reproduce its log-prob
    _, logp2, _, _ = ac.get_action_and_value(obs, a)
    torch.testing.assert_close(logp, logp2)


def test_gae_vec_matches_per_env_loop():
    g = torch.Generator().manual_seed(0)
    T, N = 7, 3
    r, v = torch.randn(T, N, generator=g), torch.randn(T, N, generator=g)
    term = (torch.rand(T, N, generator=g) < 0.2).float()
    last = torch.randn(N, generator=g)
    adv, ret = ex.compute_gae_vec(r, v, term, last, 0.99, 0.95)
    for n in range(N):
        gae, exp = 0.0, torch.zeros(T)
        for t in reversed(range(T)):
            nv = last[n] if t == T - 1 else v[t + 1, n]
            d = r[t, n] + 0.99 * nv * (1 - term[t, n]) - v[t, n]
            gae = d + 0.99 * 0.95 * (1 - term[t, n]) * gae
            exp[t] = gae
        torch.testing.assert_close(adv[:, n], exp)
    torch.testing.assert_close(ret, adv + v)


@pytest.mark.slow
def test_ppo_solves_cartpole():
    torch.set_num_threads(1)
    out = ex.train_ppo(ex.PPOConfig(seed=0))
    for k in ["approx_kl", "clipfrac", "explained_var", "entropy"]:
        assert k in out["stats"]
    assert ex.evaluate(out["agent"], "CartPole-v1") >= 400
