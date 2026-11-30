"""Module 3 — Model-free prediction & control: Monte Carlo, TD(0), TD(λ), SARSA, Q-learning.

No more P and R: you only get samples. Everything here is a sampled version of Module 2.

Run:  pytest modules/m03_td      and      python modules/m03_td/exercises.py
All randomness from `rng`. When resetting envs use  env.reset(seed=int(rng.integers(2**31))).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

# An episode is a list of transitions (s, a, r, s_next, terminated).


# ============================================================================ given
def random_walk_episodes(n_episodes: int, rng: np.random.Generator, n_states: int = 5):
    """S&B Example 6.2. States 0..n_states+1; 0 and n_states+1 are terminal; start in the middle.
    Reward +1 on reaching the right terminal, else 0. True V(i) = i / (n_states + 1)."""
    episodes = []
    for _ in range(n_episodes):
        s, ep = (n_states + 1) // 2, []
        while True:
            a = int(rng.integers(2))
            s2 = s + (1 if a == 1 else -1)
            done = s2 in (0, n_states + 1)
            r = 1.0 if s2 == n_states + 1 else 0.0
            ep.append((s, a, r, s2, done))
            s = s2
            if done:
                break
        episodes.append(ep)
    return episodes


def greedy_rollout(env: gym.Env, Q: np.ndarray, max_steps: int = 200, seed: int = 0) -> float:
    s, _ = env.reset(seed=seed)
    total = 0.0
    for _ in range(max_steps):
        s, r, term, trunc, _ = env.step(int(np.argmax(Q[s])))
        total += r
        if term or trunc:
            break
    return total



# ============================================================================ Problem 1: Monte Carlo prediction
def mc_prediction(episodes, n_states, gamma, first_visit=True):
    """Estimate V^π from complete episodes by averaging returns.
    Compute G backwards: G_t = r_{t+1} + γ G_{t+1}. Use incremental sample averages.
    first_visit=True  -> only the first occurrence of s in an episode counts.
    first_visit=False -> every occurrence counts.
    States never visited keep value 0. Return V of shape (n_states,).
    """
    raise NotImplementedError


# ============================================================================ Problem 2: TD(0) prediction
def td0_prediction(episodes, n_states, alpha, gamma, init_value=0.0):
    """Online TD(0): for each transition in order,
        V[s] += α (r + γ V[s'] (1 - terminated) - V[s])
    Initialise all V to init_value; at the end, set terminal states (those that appear as s'
    with terminated=True) to 0 — they have no future by definition.
    """
    raise NotImplementedError


# ============================================================================ Problem 3: TD(λ) with eligibility traces
def td_lambda_prediction(episodes, n_states, alpha, gamma, lam, init_value=0.0):
    """Backward-view TD(λ) with ACCUMULATING traces, reset to zero at the start of each episode:
        δ = r + γ V[s'](1-terminated) - V[s]
        z ← γ λ z ;  z[s] += 1
        V ← V + α δ z
    With λ=0 this must reproduce td0_prediction exactly (tested). Terminal states -> 0 at the end.
    """
    raise NotImplementedError


# ============================================================================ Problem 4: control
def epsilon_greedy(q_row: np.ndarray, eps: float, rng: np.random.Generator) -> int:
    """Random action w.p. eps, else greedy with RANDOM tie-breaking (Q starts at all-zeros!)."""
    raise NotImplementedError


def sarsa(env, n_episodes, alpha, gamma, eps, rng, max_steps=1000):
    """On-policy TD control. Target: r + γ Q[s', a'] with a' ~ ε-greedy(Q[s']) — the action
    you will ACTUALLY take next. Bootstrap only if not `terminated` (truncation is not death!).
    Return (Q of shape (nS, nA), np.array of undiscounted episode returns).
    """
    raise NotImplementedError


def expected_sarsa(env, n_episodes, alpha, gamma, eps, rng, max_steps=1000):
    """Target: r + γ Σ_a' π(a'|s') Q[s', a'] where π is ε-greedy w.r.t. Q (split the greedy
    mass equally among tied maximisers)."""
    raise NotImplementedError


def q_learning(env, n_episodes, alpha, gamma, eps, rng, max_steps=1000):
    """Off-policy TD control. Target: r + γ max_a' Q[s', a']. Behaviour: ε-greedy."""
    raise NotImplementedError


def double_q_learning(env, n_episodes, alpha, gamma, eps, rng, max_steps=1000):
    """Van Hasselt (2010). Two tables. Act ε-greedily on Q1+Q2. With prob 0.5 update Q1 using
    target r + γ Q2[s', argmax Q1[s']], else the symmetric update. Return ((Q1+Q2)/2, returns)."""
    raise NotImplementedError


# ============================================================================ experiments
if __name__ == "__main__":
    from pathlib import Path

    import matplotlib.pyplot as plt

    from rlcore import plot_curves

    out = Path(__file__).parent / "figures"
    out.mkdir(parents=True, exist_ok=True)
    true_v = np.arange(1, 6) / 6

    # E1 — S&B Example 6.2: RMS error vs episodes for MC and TD(0) at several α (averaged over 50 runs)
    fig, ax = plt.subplots()
    for name, fn, alphas in [("TD", td0_prediction, [0.05, 0.1, 0.15]), ("MC", None, [0.01, 0.02, 0.04])]:
        for alpha in alphas:
            errs = np.zeros(100)
            for run in range(50):
                rng = np.random.default_rng(run)
                eps = random_walk_episodes(100, rng)
                V = np.full(7, 0.5); V[[0, 6]] = 0
                for i, ep in enumerate(eps):
                    if name == "TD":
                        for (s, a, r, s2, d) in ep:
                            V[s] += alpha * (r + (0 if d else V[s2]) - V[s])
                    else:  # constant-α MC
                        G = sum(t[2] for t in ep)
                        for (s, *_r) in ep:
                            V[s] += alpha * (G - V[s])
                    errs[i] += np.sqrt(np.mean((V[1:6] - true_v) ** 2)) / 50
            ax.plot(errs, label=f"{name} α={alpha}")
    ax.set(xlabel="episodes", ylabel="RMS error", title="Random walk: TD vs MC"); ax.legend()
    fig.savefig(out / "e1_td_vs_mc.png", dpi=130); print("saved e1")

    # E2 — S&B Example 6.6: cliff walking. SARSA vs Q-learning online returns.
    env = gym.make("CliffWalking-v1")
    curves = {}
    for name, algo in [("SARSA", sarsa), ("Q-learning", q_learning), ("Expected SARSA", expected_sarsa)]:
        curves[name] = [algo(env, 500, 0.5, 1.0, 0.1, np.random.default_rng(s))[1] for s in range(10)]
    for k in curves:
        curves[k] = np.maximum(curves[k], -100)
    plot_curves(curves, "Cliff walking (ε=0.1)", "episode", "return", out / "e2_cliff.png", smooth=10)

    # E3 — YOUR TURN: S&B Fig 6.5 maximisation bias. Build the 2-state MDP as a gym.Env and show
    #      Q-learning picks 'left' far more than Double Q early on.
    # E4 — YOUR TURN: TD(λ) on the 19-state random walk; RMS error vs α for λ ∈ {0, .4, .8, .9, .95, 1}
    #      (S&B Fig 12.3). Where is the sweet spot and why?
