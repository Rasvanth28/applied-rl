"""Module 7 — Proximal Policy Optimization from scratch (vectorised envs, GAE, clipping, diagnostics).

Run:  pytest modules/m07_ppo            (fast)
      pytest modules/m07_ppo -m slow    (CartPole in ~10 s)
      python modules/m07_ppo/exercises.py
Target: a single-file PPO you fully understand, at the quality of CleanRL's ppo.py.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


# ============================================================================ Problem 1: losses & diagnostics
def ppo_clip_loss(new_logp, old_logp, adv, clip_coef):
    """L^CLIP = - mean[ min( r Â, clip(r, 1-ε, 1+ε) Â ) ],  r = exp(new_logp - old_logp).
    (Negated because optimisers minimise.)"""
    raise NotImplementedError


def value_loss(new_v, old_v, returns, clip_coef=None):
    """0.5 * MSE(new_v, returns). If clip_coef is given, also compute
    v_clipped = old_v + clip(new_v - old_v, -ε, ε) and use 0.5 * mean(max(unclipped_sq, clipped_sq))."""
    raise NotImplementedError


@torch.no_grad()
def approx_kl(old_logp, new_logp):
    """Low-variance, always-non-negative estimator of KL(old || new) from samples of the old policy:
    mean( (r - 1) - log r ),  r = exp(new_logp - old_logp)    (Schulman's "k3" estimator)."""
    raise NotImplementedError


@torch.no_grad()
def clip_fraction(old_logp, new_logp, clip_coef):
    """Fraction of samples where |r - 1| > ε. Healthy PPO: roughly 0.05–0.2."""
    raise NotImplementedError


# ============================================================================ Problem 2: actor-critic network
def layer_init(layer, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class ActorCritic(nn.Module):
    """Separate actor and critic MLPs (64-64, Tanh), all layers initialised with layer_init:
       hidden layers std=√2; critic output std=1.0; actor output std=0.01 (=> near-uniform initial policy).
    get_value(obs) -> (B,)
    get_action_and_value(obs, action=None) -> (action, log_prob, entropy, value), sampling if action is None.
    """

    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        raise NotImplementedError

    def get_value(self, obs):
        raise NotImplementedError

    def get_action_and_value(self, obs, action=None):
        raise NotImplementedError


# ============================================================================ Problem 3: vectorised GAE
def compute_gae_vec(rewards, values, terminated, last_value, gamma, lam):
    """Same as Module 6's GAE, but every input is a (T, N) tensor over N parallel envs and
    last_value is (N,). Loop over time only — vectorise across envs. Return (advantages, returns)."""
    raise NotImplementedError


# ============================================================================ Problem 4: the PPO loop
@dataclass
class PPOConfig:
    env_id: str = "CartPole-v1"
    seed: int = 0
    total_steps: int = 100_000
    num_envs: int = 4
    num_steps: int = 128
    lr: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None


def make_envs(env_id, n, seed):
    envs = gym.vector.SyncVectorEnv(
        [lambda: gym.wrappers.RecordEpisodeStatistics(gym.make(env_id)) for _ in range(n)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    envs.reset(seed=seed)
    return envs


def train_ppo(cfg: PPOConfig, logger=None) -> dict:
    """Return {"agent", "episode_returns": np.array, "stats": dict of the last update's diagnostics}.

    Setup: seed torch & numpy; envs = make_envs(...); Adam(lr, eps=1e-5); storage tensors of shape (T, N, ...).
    batch_size = num_steps * num_envs; minibatch = batch_size // num_minibatches;
    n_updates = total_steps // batch_size.

    For each update:
      0. If anneal_lr: lr = cfg.lr * (1 - update / n_updates).
      1. ROLLOUT num_steps steps in all envs (no_grad): store obs, action, logp, value, reward, terminated.
         - TRUNCATION: when trunc & ~term for env i, the true future isn't zero. Add
           γ · V(info["final_obs"][i]) to that reward (and keep terminated=0).
         - Episode returns are in info["final_info"]["episode"]["r"][i] where info["final_info"]["_episode"][i].
      2. Bootstrap last_value = V(obs); GAE -> advantages, returns.
      3. OPTIMISE for update_epochs epochs over shuffled minibatches:
           normalise advantages PER MINIBATCH;
           loss = ppo_clip_loss - ent_coef * entropy.mean() + vf_coef * value_loss(clipped if clip_vloss)
           backward, clip_grad_norm_(max_grad_norm), step.
         Early-stop epochs if target_kl is set and approx_kl > target_kl.
      4. Diagnostics -> stats (and logger.log(**stats) if given): pg_loss, v_loss, entropy, approx_kl,
         clipfrac, explained_variance = 1 - Var[returns - values]/Var[returns], steps/sec, recent return.
    """
    raise NotImplementedError


@torch.no_grad()
def evaluate(agent, env_id, n_episodes=10, seed=10_000):
    env = gym.make(env_id)
    out = []
    for i in range(n_episodes):
        o, _ = env.reset(seed=seed + i)
        done, G = False, 0.0
        while not done:
            logits = agent.actor(torch.as_tensor(o, dtype=torch.float32))
            o, r, te, tr, _ = env.step(int(logits.argmax()))
            G += r
            done = te or tr
        out.append(G)
    return float(np.mean(out))


# ============================================================================ experiments
if __name__ == "__main__":
    from pathlib import Path

    from rlcore import CSVLogger, plot_curves

    out = Path(__file__).parent / "figures"
    torch.set_num_threads(1)

    # E1 — learning curves, 5 seeds, plus a diagnostics log you should actually read
    runs = []
    for s in range(5):
        log = CSVLogger(str(out / f"ppo_seed{s}.csv"))
        runs.append(train_ppo(PPOConfig(seed=s), logger=log)["episode_returns"]); log.close()
    n = min(map(len, runs))
    plot_curves({"PPO": [r[:n] for r in runs]}, "PPO CartPole-v1", "episode", "return", out / "e1_ppo.png", smooth=10)

    # E2 — YOUR TURN: ablate the "37 implementation details" one at a time (Huang et al., 2022):
    #      adv normalisation, value clipping, orthogonal init, lr annealing, grad clipping, entropy.
    #      Which ones matter on CartPole? On Acrobot-v1? Write up with CIs.
    # E3 — YOUR TURN: set clip_coef=10 (≈ no clipping) and update_epochs=20. Plot approx_kl and return.
    #      You have just rediscovered why trust regions exist.
    # E4 — YOUR TURN: add a Gaussian head and solve Pendulum-v1 / then MuJoCo HalfCheetah (Module 8 env).
