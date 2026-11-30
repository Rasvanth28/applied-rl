"""Module 5 — Deep Q-Networks: replay, target networks, Double & Dueling DQN.

Run:  pytest modules/m05_dqn            (fast unit tests)
      pytest modules/m05_dqn -m slow    (trains on CartPole, ~20 s)
      python modules/m05_dqn/exercises.py

Small MLPs train faster on CPU than on MPS/GPU (kernel-launch overhead dominates). Stay on CPU here.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================ Problem 1: replay buffer
class ReplayBuffer:
    """Fixed-capacity circular buffer stored in pre-allocated numpy arrays (never Python lists of tuples:
    too slow and too much memory at 1M transitions).

    add(obs, action, reward, next_obs, terminated)  — overwrite the oldest entry when full.
    sample(batch_size) -> dict of torch tensors with keys
        obs (B, obs_dim) float32, actions (B,) int64, rewards (B,) float32,
        next_obs (B, obs_dim) float32, terminated (B,) float32
    Sample uniformly WITH replacement from the filled part only, using self.rng.
    """

    def __init__(self, capacity: int, obs_dim: int, seed: int = 0):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        raise NotImplementedError("allocate arrays, set ptr/size")

    def add(self, obs, action, reward, next_obs, terminated) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def sample(self, batch_size: int) -> dict:
        raise NotImplementedError


# ============================================================================ Problem 2: networks
class QNetwork(nn.Module):
    """MLP: obs_dim -> hidden -> hidden -> n_actions, ReLU activations. Output: Q(s, ·)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError


class DuelingQNetwork(nn.Module):
    """Wang et al. (2016). Shared body -> value head V(s) (B,1) and advantage head A(s,·) (B,nA).
    Q = V + A - mean_a A   (the mean makes the decomposition identifiable — written question W3).
    streams(x) must return (V, A) BEFORE combining.
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        raise NotImplementedError

    def streams(self, x):
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError


# ============================================================================ Problem 3: targets & loss
def linear_schedule(start: float, end: float, duration: int, t: int) -> float:
    """Linear interpolation from start (t=0) to end (t=duration), constant afterwards."""
    raise NotImplementedError


@torch.no_grad()
def dqn_targets(rewards, next_obs, terminated, target_net, gamma):
    """y = r + γ (1 - terminated) max_a' Q_target(s', a')   -> shape (B,)"""
    raise NotImplementedError


@torch.no_grad()
def double_dqn_targets(rewards, next_obs, terminated, online_net, target_net, gamma):
    """van Hasselt et al. (2016): select with the ONLINE net, evaluate with the TARGET net.
    y = r + γ (1 - terminated) Q_target(s', argmax_a' Q_online(s', a'))"""
    raise NotImplementedError


def td_loss(q_net, obs, actions, targets):
    """Huber (smooth L1) loss between Q(s, a) for the TAKEN actions and the targets.
    Hint: q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)"""
    raise NotImplementedError


@torch.no_grad()
def soft_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    """Polyak averaging, in place:  θ_target ← (1 - τ) θ_target + τ θ_online.  τ=1 is a hard copy."""
    raise NotImplementedError


# ============================================================================ Problem 4: training loop
@dataclass
class DQNConfig:
    env_id: str = "CartPole-v1"
    total_steps: int = 40_000
    seed: int = 0
    lr: float = 2.5e-4
    gamma: float = 0.99
    buffer_size: int = 50_000
    batch_size: int = 64
    learning_starts: int = 1_000
    train_freq: int = 1
    target_tau: float = 0.005
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_duration: int = 10_000
    double: bool = True
    dueling: bool = False
    hidden: int = 128
    max_grad_norm: float = 10.0


def train_dqn(cfg: DQNConfig) -> dict:
    """The full DQN loop. Return {"q_net": ..., "episode_returns": np.array, "losses": np.array}.

    1. Seed torch and a numpy rng with cfg.seed; env.reset(seed=cfg.seed) for the first reset only.
    2. Build q_net and target_net (Dueling if cfg.dueling); copy weights into the target.
    3. For t in range(total_steps):
         ε = linear_schedule(...); act ε-greedily (torch.no_grad for the forward pass)
         step the env; store (obs, a, r, next_obs, TERMINATED) — not truncated!
         track the undiscounted episode return; on term or trunc reset the env
         if t >= learning_starts and t % train_freq == 0:
             sample, compute (double) targets, td_loss, Adam step with grad-norm clipping,
             soft_update(target, online, cfg.target_tau)
    """
    raise NotImplementedError


@torch.no_grad()
def evaluate(q_net, env_id: str, n_episodes: int = 10, seed: int = 10_000) -> float:
    env = gym.make(env_id)
    total = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done, G = False, 0.0
        while not done:
            a = int(q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax())
            obs, r, term, trunc, _ = env.step(a)
            G += r
            done = term or trunc
        total.append(G)
    return float(np.mean(total))


# ============================================================================ experiments
if __name__ == "__main__":
    from pathlib import Path

    from rlcore import plot_curves

    out = Path(__file__).parent / "figures"
    torch.set_num_threads(1)

    # E1 — DQN vs Double DQN vs Dueling Double DQN on CartPole, 5 seeds each
    curves = {}
    for name, kw in {"DQN": dict(double=False), "Double": dict(), "Dueling+Double": dict(dueling=True)}.items():
        runs = [train_dqn(DQNConfig(seed=s, **kw))["episode_returns"] for s in range(5)]
        n = min(map(len, runs))
        curves[name] = [r[:n] for r in runs]
    plot_curves(curves, "CartPole-v1", "episode", "return", out / "e1_dqn_variants.png", smooth=10)

    # E2 — YOUR TURN: learning-rate sensitivity. lr ∈ {1e-4, 2.5e-4, 5e-4, 1e-3} × 5 seeds.
    #      Report final eval mean ± 95% CI. You'll find DQN is brittle — that IS the lesson.
    # E3 — YOUR TURN: overestimation. Log mean max_a Q(s,a) on a fixed batch of states vs the true
    #      discounted return from those states, for DQN vs Double DQN (van Hasselt 2016, Fig 3).
    # E4 — YOUR TURN: set done = term or trunc when storing transitions. Does CartPole get worse? Why?
    # E5 — STRETCH: n-step returns + prioritized replay (sum-tree). Then MinAtar Breakout (uv sync --extra atari).
