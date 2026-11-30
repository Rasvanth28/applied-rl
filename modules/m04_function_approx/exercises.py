"""Module 4 — Function approximation: tile coding, semi-gradient methods, the deadly triad.

Run:  pytest modules/m04_function_approx      and      python modules/m04_function_approx/exercises.py
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np


# ============================================================================ Problem 1: tile coding
class TileCoder:
    """Coarse coding with `n_tilings` overlapping grids, each `tiles_per_dim` wide per dimension,
    over the box [low, high]. Each tiling gets one extra tile per dim to absorb the offset, so a
    tiling has (tiles_per_dim + 1) ** dims tiles and the feature vector has
    n_features = n_tilings * (tiles_per_dim + 1) ** dims  binary features.

    active_tiles(x) returns an int array of length n_tilings: the index of the single active tile
    in each tiling, offset by tiling_number * tiles_per_tiling so indices never collide.

    Recipe:
      1. normalise x to [0, 1] per dim (clip outside the box), multiply by tiles_per_dim
      2. tiling i is shifted by offsets[i] (in tile units, in [0, 1)) — use ASYMMETRIC offsets:
         offsets[i, d] = (i * (2d + 1) / n_tilings) % 1      (displacement 1, 3, 5, ...)
      3. coords = floor(scaled + offsets[i]) -> np.ravel_multi_index -> add i * tiles_per_tiling
    """

    def __init__(self, n_tilings: int, tiles_per_dim: int, low, high):
        self.n_tilings = n_tilings
        self.tiles_per_dim = tiles_per_dim
        self.low = np.asarray(low, dtype=float)
        self.high = np.asarray(high, dtype=float)
        self.dims = len(self.low)
        self.tiles_per_tiling = (tiles_per_dim + 1) ** self.dims
        self.n_features = n_tilings * self.tiles_per_tiling
        raise NotImplementedError("compute self.offsets, shape (n_tilings, dims)")

    def active_tiles(self, x) -> np.ndarray:
        raise NotImplementedError


# ============================================================================ Problem 2: linear Q
class LinearQ:
    """q(s, a) = w[a] · x(s) with binary sparse x, so q(s,a) = Σ_{i in active} w[a, i].
    Semi-gradient update toward a (fixed) target:  w[a, active] += α (target - q(s,a)).
    Note ∇_w q = x(s): the gradient of a linear function is its features.
    """

    def __init__(self, n_features: int, n_actions: int, init: float = 0.0):
        self.w = np.full((n_actions, n_features), init, dtype=float)

    def value(self, active: np.ndarray, a: int) -> float:
        raise NotImplementedError

    def values(self, active: np.ndarray) -> np.ndarray:
        """All actions at once -> shape (n_actions,)."""
        raise NotImplementedError

    def update(self, active: np.ndarray, a: int, target: float, alpha: float) -> None:
        raise NotImplementedError


# ============================================================================ Problem 3: semi-gradient SARSA
def semi_gradient_sarsa(env, coder, n_episodes, alpha, gamma, eps, rng, max_steps=1000):
    """Episodic semi-gradient SARSA (S&B §10.1) with a TileCoder + LinearQ.
    Target r + γ q(s', a') — treated as a constant (that's the "semi" in semi-gradient).
    On `terminated`: target is just r. On `truncated`: update with the bootstrapped target, then stop.
    Use ε-greedy with random tie-breaking. Return (LinearQ, np.array(steps per episode)).
    For Mountain Car use α = 0.5 / n_tilings — WHY divide by n_tilings? (written question W2)
    """
    raise NotImplementedError


# ============================================================================ Problem 4: Baird's counterexample
BAIRD_FEATURES = np.zeros((7, 8))
for _i in range(6):
    BAIRD_FEATURES[_i, _i] = 2.0
    BAIRD_FEATURES[_i, 7] = 1.0
BAIRD_FEATURES[6, 6] = 1.0
BAIRD_FEATURES[6, 7] = 2.0


def baird_off_policy_td(n_steps, alpha, gamma, rng):
    """S&B Example 11.1. 7 states, features above, all rewards 0 ⇒ true v ≡ 0 is representable (w=0)!
    Behaviour b: 'dashed' w.p. 6/7 -> next state uniform in {0..5}; 'solid' w.p. 1/7 -> state 6.
    Target π: always 'solid'. Importance ratio ρ = π(a|s)/b(a|s): solid -> 7, dashed -> 0.
    Start s ~ uniform{0..6}, w0 = [1,1,1,1,1,1,10,1].
    Off-policy semi-gradient TD(0):  w += α ρ (γ wᵀx(s') - wᵀx(s)) x(s)
    Return the weight history, shape (n_steps + 1, 8). A CORRECT implementation DIVERGES.
    """
    raise NotImplementedError


# ============================================================================ experiments
if __name__ == "__main__":
    from pathlib import Path

    import matplotlib.pyplot as plt

    from rlcore import plot_curves

    out = Path(__file__).parent / "figures"
    out.mkdir(parents=True, exist_ok=True)

    # E1 — Mountain Car: steps/episode for different numbers of tilings (S&B Fig 10.2)
    env = gym.make("MountainCar-v0", max_episode_steps=1000)
    curves = {}
    for n_til in [1, 4, 8, 16]:
        coder = TileCoder(n_til, 8, env.observation_space.low, env.observation_space.high)
        curves[f"{n_til} tilings"] = [semi_gradient_sarsa(env, coder, 200, 0.5 / n_til, 1.0, 0.0,
                                                          np.random.default_rng(s))[1] for s in range(5)]
    plot_curves(curves, "Mountain Car — semi-gradient SARSA", "episode", "steps (lower is better)",
                out / "e1_mountain_car.png", smooth=5)

    # E2 — the cost-to-go function  -max_a q(s, a)  as a surface over (position, velocity)
    coder = TileCoder(8, 8, env.observation_space.low, env.observation_space.high)
    q, _ = semi_gradient_sarsa(env, coder, 300, 0.5 / 8, 1.0, 0.0, np.random.default_rng(0))
    P, V = np.meshgrid(np.linspace(-1.2, 0.6, 60), np.linspace(-0.07, 0.07, 60))
    Z = np.array([[-q.values(coder.active_tiles([p, v])).max() for p, v in zip(pr, vr)] for pr, vr in zip(P, V)])
    fig = plt.figure(); ax = fig.add_subplot(projection="3d"); ax.plot_surface(P, V, Z, cmap="viridis")
    ax.set(xlabel="position", ylabel="velocity", zlabel="cost-to-go")
    fig.savefig(out / "e2_cost_to_go.png", dpi=130); print("saved e2")

    # E3 — Baird divergence
    h = baird_off_policy_td(1000, 0.01, 0.99, np.random.default_rng(0))
    fig, ax = plt.subplots(); ax.plot(h); ax.set(title="Baird: off-policy semi-gradient TD diverges", xlabel="step")
    fig.savefig(out / "e3_baird.png", dpi=130); print("saved e3")

    # E4 — YOUR TURN: implement TDC / gradient-TD (S&B §11.7) on Baird and show it converges.
    # E5 — YOUR TURN: replace tiles with a small torch MLP for Mountain Car. What breaks? (preview of DQN)
