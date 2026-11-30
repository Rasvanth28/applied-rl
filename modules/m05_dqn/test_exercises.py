import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from rlcore import load_exercise

ex = load_exercise(__file__)


class FixedNet(nn.Module):
    """Returns a fixed Q table indexed by the first obs feature (an int id)."""

    def __init__(self, table):
        super().__init__()
        self.table = torch.as_tensor(table, dtype=torch.float32)

    def forward(self, x):
        return self.table[x[:, 0].long()]


def test_replay_buffer_wraps_and_samples():
    buf = ex.ReplayBuffer(capacity=5, obs_dim=2, seed=0)
    for i in range(7):
        buf.add(np.array([i, i], dtype=np.float32), i % 2, float(i), np.array([i + 1, i + 1]), i == 6)
    assert len(buf) == 5
    b = buf.sample(256)
    assert b["obs"].shape == (256, 2) and b["obs"].dtype == torch.float32
    assert b["actions"].dtype == torch.int64 and b["actions"].shape == (256,)
    assert b["terminated"].dtype == torch.float32
    seen = set(b["rewards"].tolist())
    assert seen == {2.0, 3.0, 4.0, 5.0, 6.0}, "oldest two entries must be overwritten"
    # consistency of a stored transition
    i = int(torch.argmax(b["rewards"]))
    assert b["next_obs"][i, 0] == 7 and b["terminated"][i] == 1.0


def test_replay_partial_fill_only_samples_filled():
    buf = ex.ReplayBuffer(100, 1)
    for i in range(3):
        buf.add([i], 0, float(i), [i], False)
    assert set(buf.sample(500)["rewards"].tolist()) == {0.0, 1.0, 2.0}


def test_qnetwork_shapes():
    net = ex.QNetwork(4, 3, hidden=32)
    assert net(torch.zeros(7, 4)).shape == (7, 3)


def test_dueling_decomposition():
    torch.manual_seed(0)
    net = ex.DuelingQNetwork(4, 5, hidden=32)
    x = torch.randn(8, 4)
    v, a = net.streams(x)
    assert v.shape == (8, 1) and a.shape == (8, 5)
    q = net(x)
    torch.testing.assert_close(q.mean(1, keepdim=True), v)
    torch.testing.assert_close(q, v + a - a.mean(1, keepdim=True))


def test_linear_schedule():
    assert ex.linear_schedule(1.0, 0.1, 100, 0) == pytest.approx(1.0)
    assert ex.linear_schedule(1.0, 0.1, 100, 50) == pytest.approx(0.55)
    assert ex.linear_schedule(1.0, 0.1, 100, 10_000) == pytest.approx(0.1)


def test_dqn_targets_respect_termination():
    target = FixedNet([[1.0, 5.0], [2.0, -1.0]])
    r = torch.tensor([1.0, 1.0, 0.0])
    nxt = torch.tensor([[0.0], [1.0], [0.0]])
    term = torch.tensor([0.0, 0.0, 1.0])
    y = ex.dqn_targets(r, nxt, term, target, 0.5)
    torch.testing.assert_close(y, torch.tensor([1 + 0.5 * 5, 1 + 0.5 * 2, 0.0]))


def test_double_dqn_selects_with_online_evaluates_with_target():
    online = FixedNet([[10.0, 0.0]])  # online prefers action 0
    target = FixedNet([[1.0, 100.0]])  # target would pick action 1
    y = ex.double_dqn_targets(torch.tensor([0.0]), torch.tensor([[0.0]]), torch.tensor([0.0]), online, target, 1.0)
    torch.testing.assert_close(y, torch.tensor([1.0]))


def test_td_loss_matches_huber_and_only_taken_actions_get_gradient():
    torch.manual_seed(0)
    net = nn.Linear(3, 4, bias=False)
    obs, acts = torch.randn(5, 3), torch.tensor([0, 2, 2, 1, 0])
    y = torch.randn(5)
    loss = ex.td_loss(net, obs, acts, y)
    expected = F.smooth_l1_loss(net(obs)[torch.arange(5), acts], y)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert net.weight.grad[3].abs().sum() == 0, "action 3 was never taken -> no gradient"


def test_soft_update():
    a, b = nn.Linear(2, 2), nn.Linear(2, 2)
    wa, wb = a.weight.clone(), b.weight.clone()
    ex.soft_update(a, b, 0.0)
    torch.testing.assert_close(a.weight, wa)
    ex.soft_update(a, b, 0.25)
    torch.testing.assert_close(a.weight, 0.75 * wa + 0.25 * wb)
    ex.soft_update(a, b, 1.0)
    torch.testing.assert_close(a.weight, wb)


@pytest.mark.slow
def test_dqn_solves_cartpole():
    torch.set_num_threads(1)
    out = ex.train_dqn(ex.DQNConfig(seed=0))
    assert len(out["episode_returns"]) > 50
    score = ex.evaluate(out["q_net"], "CartPole-v1")
    assert score >= 400, f"greedy eval return {score:.0f} < 400"
