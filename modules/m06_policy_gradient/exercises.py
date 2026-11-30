"""Module 6 — Policy gradients: REINFORCE, baselines, actor-critic, GAE.

Run:  pytest modules/m06_policy_gradient           (fast)
      pytest modules/m06_policy_gradient -m slow   (CartPole, ~15 s)
      python modules/m06_policy_gradient/exercises.py
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Independent, Normal


def mlp(inp, out, hidden=64, act=nn.Tanh):
    """Given. Tanh is the traditional choice for on-policy PG (bounded activations, smoother)."""
    return nn.Sequential(nn.Linear(inp, hidden), act(), nn.Linear(hidden, hidden), act(), nn.Linear(hidden, out))


# ============================================================================ Problem 1: reward-to-go
def discounted_returns(rewards, gamma):
    """G_t = Σ_{k>=t} γ^{k-t} r_k  for one complete episode. O(T), one backward pass. -> np.ndarray (T,)"""
    raise NotImplementedError


# ============================================================================ Problem 2: policies
class CategoricalPolicy(nn.Module):
    """Discrete actions. forward(obs) returns a torch.distributions.Categorical built from logits = mlp(obs)."""

    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        raise NotImplementedError

    def forward(self, obs):
        raise NotImplementedError


class GaussianPolicy(nn.Module):
    """Continuous actions. Mean = mlp(obs); log_std = STATE-INDEPENDENT nn.Parameter of shape (act_dim,),
    initialised to init_log_std. forward(obs) returns Independent(Normal(mean, std), 1) so that
    log_prob sums over action dimensions -> shape (B,)."""

    def __init__(self, obs_dim, act_dim, hidden=64, init_log_std=-0.5):
        super().__init__()
        raise NotImplementedError

    def forward(self, obs):
        raise NotImplementedError


# ============================================================================ Problem 3: the surrogate loss
def reinforce_loss(log_probs, advantages):
    """Surrogate whose gradient is the (negated) policy-gradient estimate:
        L = - mean_t [ log π(a_t|s_t) · Â_t ]
    Advantages are constants: make sure no gradient flows into them."""
    raise NotImplementedError


# ============================================================================ Problem 4: GAE
def compute_gae(rewards, values, terminated, last_value, gamma, lam):
    """Generalized Advantage Estimation (Schulman et al., 2016) over a rollout segment of length T
    that may contain several episodes.
        δ_t = r_t + γ V(s_{t+1}) (1 - terminated_t) - V(s_t)
        Â_t = δ_t + γ λ (1 - terminated_t) Â_{t+1}
    V(s_{t+1}) is values[t+1], or last_value for the final step.
    Return (advantages, returns) with returns = advantages + values  (the critic's regression target).
    """
    raise NotImplementedError


# ============================================================================ Problem 5: REINFORCE with a learned baseline
@dataclass
class PGConfig:
    env_id: str = "CartPole-v1"
    iterations: int = 60
    episodes_per_iter: int = 10
    gamma: float = 0.99
    lr_policy: float = 1e-2
    lr_value: float = 1e-2
    value_steps: int = 20
    use_baseline: bool = True
    normalize_adv: bool = True
    seed: int = 0


def train_reinforce(cfg: PGConfig) -> dict:
    """Batch REINFORCE with a learned state-value baseline.
    Per iteration:
      1. Sample `episodes_per_iter` complete episodes with the current policy (no_grad for acting).
         (Seed only the very first env.reset with cfg.seed.)
      2. Reward-to-go G_t for every step (discounted_returns per episode).
      3. Advantages Â = G - V(s) if use_baseline else G; normalise (mean 0, std 1) if normalize_adv.
      4. ONE Adam step on reinforce_loss(policy(O).log_prob(A), Â).
      5. If use_baseline: `value_steps` Adam steps of MSE(V(s), G).
    Return {"policy", "value", "episode_returns": np.array of undiscounted returns}.
    """
    raise NotImplementedError


# ============================================================================ experiments
if __name__ == "__main__":
    from pathlib import Path

    from rlcore import plot_curves

    out = Path(__file__).parent / "figures"
    torch.set_num_threads(1)

    # E1 — ablation: no baseline / baseline / baseline + normalisation  (5 seeds)
    curves = {}
    for name, kw in {"vanilla": dict(use_baseline=False, normalize_adv=False),
                     "baseline": dict(normalize_adv=False),
                     "baseline+norm": dict()}.items():
        runs = [train_reinforce(PGConfig(seed=s, **kw))["episode_returns"] for s in range(5)]
        n = min(map(len, runs)); curves[name] = [r[:n] for r in runs]
    plot_curves(curves, "REINFORCE ablation, CartPole", "episode", "return", out / "e1_ablation.png", smooth=20)

    # E2 — YOUR TURN: measure gradient VARIANCE directly. Freeze a policy; estimate the PG 200 times from
    #      fresh batches with/without baseline; plot the per-parameter variance. Quantify the reduction.
    # E3 — YOUR TURN: one-step actor-critic (S&B §13.5) with TD(0) advantages. Compare sample efficiency.
    # E4 — YOUR TURN: GaussianPolicy on Pendulum-v1. Why is it so much harder than CartPole?
