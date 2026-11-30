"""Module 2 — MDPs and dynamic programming.

Conventions (used everywhere in this module):
    P : (S, A, S)  P[s, a, s'] = Pr(s' | s, a)
    R : (S, A)     expected immediate reward r(s, a)
    pi: (S, A)     pi[s, a] = Pr(a | s)   (deterministic policies are one-hot rows)
    V : (S,)       Q : (S, A)

Run:  pytest modules/m02_mdp_dp      and      python modules/m02_mdp_dp/exercises.py
Vectorise with numpy (einsum / @). No Python loops over states in P1–P5 except the outer iteration.
"""
from __future__ import annotations

import numpy as np


# ============================================================================ MDP builders (given)
def random_mdp(n_states: int, n_actions: int, rng: np.random.Generator):
    P = rng.random((n_states, n_actions, n_states)) ** 3
    P /= P.sum(-1, keepdims=True)
    R = rng.normal(size=(n_states, n_actions))
    return P, R


ACTIONS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}  # up, right, down, left
ARROWS = "↑→↓←"


def gridworld(layout: list[str], slip: float = 0.1, step_reward: float = -0.04):
    """Build (P, R, info) from an ASCII layout.
    '.' free, '#' wall, 'G' goal (+1, terminal), 'X' pit (-1, terminal), 'S' start.
    Intended move with prob 1-slip, each perpendicular move with prob slip/2.
    Terminal states are absorbing with zero reward.
    """
    H, W = len(layout), len(layout[0])
    cells = [(r, c) for r in range(H) for c in range(W) if layout[r][c] != "#"]
    idx = {rc: i for i, rc in enumerate(cells)}
    S, A = len(cells), 4
    P = np.zeros((S, A, S))
    R = np.zeros((S, A))
    terminal = np.zeros(S, dtype=bool)
    for (r, c), s in idx.items():
        ch = layout[r][c]
        if ch in "GX":
            terminal[s] = True
            P[s, :, s] = 1.0
            continue
        for a in range(A):
            outcomes = [(a, 1 - slip), ((a + 1) % 4, slip / 2), ((a + 3) % 4, slip / 2)]
            for a2, p in outcomes:
                dr, dc = ACTIONS[a2]
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W) or layout[nr][nc] == "#":
                    nr, nc = r, c
                s2 = idx[(nr, nc)]
                P[s, a, s2] += p
                bonus = {"G": 1.0, "X": -1.0}.get(layout[nr][nc], 0.0)
                R[s, a] += p * (step_reward + bonus)
    start = next((idx[rc] for rc in cells if layout[rc[0]][rc[1]] == "S"), 0)
    info = dict(cells=cells, idx=idx, shape=(H, W), terminal=terminal, start=start, layout=layout)
    return P, R, info



# ============================================================================ Problem 1: iterative policy evaluation
def policy_evaluation(P, R, gamma, pi, tol=1e-10, max_iters=100_000):
    """Repeatedly apply the Bellman expectation operator  V <- r_pi + γ P_pi V
    until ||V_new - V||_inf < tol. Start from V = 0. Return V.
    Hint: r_pi[s] = Σ_a pi[s,a] R[s,a] ;  P_pi[s,s'] = Σ_a pi[s,a] P[s,a,s'].
    """
    raise NotImplementedError


# ============================================================================ Problem 2: exact policy evaluation
def policy_evaluation_exact(P, R, gamma, pi):
    """Solve the linear system  (I - γ P_pi) V = r_pi  directly (np.linalg.solve, never inv)."""
    raise NotImplementedError


# ============================================================================ Problem 3: Q from V, greedy policy
def q_from_v(P, R, gamma, V):
    """Q[s,a] = R[s,a] + γ Σ_s' P[s,a,s'] V[s']   -> shape (S, A)."""
    raise NotImplementedError


def greedy_policy(Q):
    """One-hot deterministic policy (S, A) picking argmax_a Q[s, a] (first max on ties is fine)."""
    raise NotImplementedError


# ============================================================================ Problem 4: policy iteration
def policy_iteration(P, R, gamma):
    """Start from the uniform random policy. Loop: evaluate (exactly) -> improve greedily.
    Stop when the policy no longer changes. Return (pi, V, n_iters).

    Subtle bug to avoid: with ties in Q, flipping between equally good actions can loop
    forever. Only switch action if the new one is *strictly* better than the current one.
    """
    raise NotImplementedError


# ============================================================================ Problem 5: value iteration
def value_iteration(P, R, gamma, tol=1e-10, max_iters=100_000):
    """V_{k+1}(s) = max_a [ R(s,a) + γ Σ_s' P(s'|s,a) V_k(s') ], starting from V_0 = 0.
    Record delta_k = ||V_{k+1} - V_k||_inf each iteration; stop when delta_k < tol.
    Return (V, greedy pi w.r.t. V, np.array(deltas)).
    The tests check the contraction property: delta_{k+1} <= γ delta_k.
    """
    raise NotImplementedError


def bellman_optimality_residual(P, R, gamma, V):
    """||T*V - V||_inf  where T* is the Bellman optimality operator."""
    raise NotImplementedError


# ============================================================================ visualisation (given)
def plot_gridworld(V, pi, info, title="", path=None):
    import matplotlib.pyplot as plt

    H, W = info["shape"]
    grid = np.full((H, W), np.nan)
    for s, (r, c) in enumerate(info["cells"]):
        grid[r, c] = V[s]
    fig, ax = plt.subplots(figsize=(W * 0.9 + 1, H * 0.9))
    im = ax.imshow(grid, cmap="RdYlGn")
    for s, (r, c) in enumerate(info["cells"]):
        ch = info["layout"][r][c]
        label = ch if ch in "GX" else ARROWS[int(pi[s].argmax())]
        ax.text(c, r, f"{label}\n{V[s]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130); print(f"saved {path}")
    else:
        plt.show()
    plt.close(fig)


LAYOUT = [
    "S...#....",
    ".##.#.##.",
    ".#.....#.",
    ".#.##X.#.",
    "...#...#G",
]

if __name__ == "__main__":
    from pathlib import Path

    import matplotlib.pyplot as plt

    out = Path(__file__).parent / "figures"
    out.mkdir(parents=True, exist_ok=True)
    P, R, info = gridworld(LAYOUT, slip=0.1)

    # E1 — optimal values/policy for different discount factors. Watch the policy near the pit change.
    for gamma in [0.5, 0.9, 0.99]:
        V, pi, _ = value_iteration(P, R, gamma)
        plot_gridworld(V, pi, info, f"value iteration, gamma={gamma}", out / f"e1_gamma{gamma}.png")

    # E2 — contraction: delta_k vs gamma^k on a log scale
    fig, ax = plt.subplots()
    for gamma in [0.5, 0.9, 0.99]:
        _, _, deltas = value_iteration(P, R, gamma)
        ax.semilogy(deltas, label=f"VI gamma={gamma}")
        ax.semilogy(deltas[0] * gamma ** np.arange(len(deltas)), "--", alpha=0.5)
    ax.set(xlabel="iteration k", ylabel="||V_k+1 - V_k||_inf"); ax.legend()
    fig.savefig(out / "e2_contraction.png", dpi=130); print(f"saved {out / 'e2_contraction.png'}")

    # E3 — YOUR TURN: policy iteration vs value iteration. Count iterations AND wall-clock time
    #      on random_mdp(S, 4) for S in [10, 100, 1000]. Which wins where, and why?
    # E4 — YOUR TURN: set slip=0.3 and step_reward=-0.5 / +0.1. Explain each optimal policy.
