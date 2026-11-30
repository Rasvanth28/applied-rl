"""Module 1 — Multi-armed & contextual bandits.

Fill in every `raise NotImplementedError`. Then:
    pytest modules/m01_bandits            # autograder
    python modules/m01_bandits/exercises.py   # experiments -> figures/

Interfaces are fixed by the tests: don't rename methods/arguments.
All randomness MUST come from the `rng` argument (reproducibility is a research skill).
"""
from __future__ import annotations

import numpy as np


# ============================================================================ environments (given)
class BernoulliBandit:
    def __init__(self, probs):
        self.probs = np.asarray(probs, dtype=float)
        self.n_arms = len(self.probs)
        self.best_mean = self.probs.max()

    def pull(self, arm: int, rng: np.random.Generator) -> float:
        return float(rng.random() < self.probs[arm])

    def mean(self, arm: int) -> float:
        return self.probs[arm]


class GaussianBandit:
    def __init__(self, means, std: float = 1.0):
        self.means = np.asarray(means, dtype=float)
        self.std = std
        self.n_arms = len(self.means)
        self.best_mean = self.means.max()

    def pull(self, arm: int, rng: np.random.Generator) -> float:
        return float(rng.normal(self.means[arm], self.std))

    def mean(self, arm: int) -> float:
        return self.means[arm]


def argmax_random_tiebreak(x: np.ndarray, rng: np.random.Generator) -> int:
    """np.argmax always picks the first max — a silent exploration bug. Break ties randomly."""
    best = np.flatnonzero(x == x.max())
    return int(rng.choice(best))


# ============================================================================ Problem 1: ε-greedy
class EpsilonGreedy:
    """Action-value method with ε-greedy exploration.

    Q[a] estimates E[R | A=a]. N[a] counts pulls.
    - step_size=None  -> sample-average update  Q += (r - Q) / N[a]
    - step_size=alpha -> constant step size     Q += alpha (r - Q)   (tracks non-stationary arms)
    `initial_value` lets you try optimistic initialisation (S&B §2.6).
    """

    def __init__(self, n_arms: int, epsilon: float, step_size: float | None = None, initial_value: float = 0.0):
        self.epsilon = epsilon
        self.step_size = step_size
        self.Q = np.full(n_arms, initial_value, dtype=float)
        self.N = np.zeros(n_arms, dtype=int)

    def select(self, rng: np.random.Generator) -> int:
        # With prob ε: uniform random arm. Otherwise: greedy w.r.t. Q (random tie-break).
        raise NotImplementedError

    def update(self, arm: int, reward: float) -> None:
        raise NotImplementedError


# ============================================================================ Problem 2: UCB1
class UCB1:
    """Upper Confidence Bound (Auer et al., 2002).

    - First, play every arm once (in index order 0,1,2,...).
    - Then pick argmax_a  Q[a] + c * sqrt( ln t / N[a] ),  t = total number of updates so far.
    Q is the sample average.
    """

    def __init__(self, n_arms: int, c: float = 2.0):
        self.c = c
        self.Q = np.zeros(n_arms)
        self.N = np.zeros(n_arms, dtype=int)
        self.t = 0

    def select(self, rng: np.random.Generator) -> int:
        raise NotImplementedError

    def update(self, arm: int, reward: float) -> None:
        raise NotImplementedError


# ============================================================================ Problem 3: Thompson sampling
class ThompsonBernoulli:
    """Beta-Bernoulli Thompson sampling.

    Posterior for arm a is Beta(alpha[a], beta[a]). To act: sample θ_a ~ posterior for each arm,
    play argmax. Update is conjugate: success -> alpha += 1, failure -> beta += 1.
    """

    def __init__(self, n_arms: int, prior_alpha: float = 1.0, prior_beta: float = 1.0):
        self.alpha = np.full(n_arms, prior_alpha, dtype=float)
        self.beta = np.full(n_arms, prior_beta, dtype=float)

    def select(self, rng: np.random.Generator) -> int:
        raise NotImplementedError

    def update(self, arm: int, reward: float) -> None:
        raise NotImplementedError


# ============================================================================ Problem 4: gradient bandit
class GradientBandit:
    """Softmax policy over preferences H (S&B §2.8) — your first policy gradient.

    π(a) = exp(H[a]) / Σ_b exp(H[b])
    H[b] += α (R - baseline) (1{b=A} - π(b))      for all b
    baseline = running average of ALL rewards seen so far, *updated after* the H step.
    If use_baseline is False, baseline is 0.
    Implement `policy()` in a numerically stable way (subtract max before exp).
    """

    def __init__(self, n_arms: int, alpha: float, use_baseline: bool = True):
        self.alpha = alpha
        self.use_baseline = use_baseline
        self.H = np.zeros(n_arms)
        self.baseline = 0.0
        self.t = 0

    def policy(self) -> np.ndarray:
        raise NotImplementedError

    def select(self, rng: np.random.Generator) -> int:
        raise NotImplementedError

    def update(self, arm: int, reward: float) -> None:
        raise NotImplementedError


# ============================================================================ Problem 5: LinUCB (contextual)
class LinUCB:
    """Disjoint LinUCB (Li et al., 2010 — the Yahoo! news recommendation paper).

    Each arm a keeps a ridge regression:  A_a = λI + Σ x xᵀ,  b_a = Σ r x,  θ_a = A_a⁻¹ b_a.
    score_a(x) = θ_aᵀ x + alpha * sqrt(xᵀ A_a⁻¹ x)
    Shapes: self.A is (n_arms, dim, dim), self.b is (n_arms, dim).
    (Stretch: replace the per-step inverse with a Sherman–Morrison rank-1 update.)
    """

    def __init__(self, n_arms: int, dim: int, alpha: float = 1.0, ridge: float = 1.0):
        self.alpha = alpha
        self.A = np.stack([ridge * np.eye(dim) for _ in range(n_arms)])
        self.b = np.zeros((n_arms, dim))

    def scores(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def select(self, x: np.ndarray, rng: np.random.Generator) -> int:
        raise NotImplementedError

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        raise NotImplementedError


# ============================================================================ harness (given)
def run(agent, bandit, steps: int, rng: np.random.Generator):
    """Returns (rewards, cumulative pseudo-regret) arrays of length `steps`."""
    rewards = np.empty(steps)
    regret = np.empty(steps)
    for t in range(steps):
        a = agent.select(rng)
        r = bandit.pull(a, rng)
        agent.update(a, r)
        rewards[t] = r
        regret[t] = bandit.best_mean - bandit.mean(a)
    return rewards, np.cumsum(regret)


# ============================================================================ experiments
if __name__ == "__main__":
    from pathlib import Path

    from rlcore import plot_curves

    out = Path(__file__).parent / "figures"
    seeds, steps = 50, 2000

    # E1 — 10-armed testbed (S&B Fig 2.2): average reward of ε-greedy for ε ∈ {0, 0.01, 0.1}
    curves = {}
    for eps in [0.0, 0.01, 0.1]:
        runs = []
        for s in range(seeds):
            rng = np.random.default_rng(s)
            bandit = GaussianBandit(rng.normal(0, 1, 10))
            r, _ = run(EpsilonGreedy(10, eps), bandit, steps, rng)
            runs.append(r)
        curves[f"eps={eps}"] = runs
    plot_curves(curves, "10-armed testbed", "step", "avg reward", out / "e1_testbed.png", smooth=20)

    # E2 — regret on a hard Bernoulli bandit: who achieves logarithmic regret?
    curves = {}
    probs = [0.45, 0.5, 0.55]
    for name, make in {
        "eps-greedy 0.1": lambda: EpsilonGreedy(3, 0.1),
        "UCB1 c=2": lambda: UCB1(3, 2.0),
        "Thompson": lambda: ThompsonBernoulli(3),
    }.items():
        regs = [run(make(), BernoulliBandit(probs), 10_000, np.random.default_rng(s))[1] for s in range(20)]
        curves[name] = regs
    plot_curves(curves, "Cumulative regret, Bernoulli(0.45,0.5,0.55)", "step", "regret", out / "e2_regret.png")

    # E3 — YOUR TURN: reproduce S&B Fig 2.5 (gradient bandit with/without baseline, true means ~ N(4,1)).
    # E4 — YOUR TURN: non-stationary arms (random walk means). Show sample-average fails, α=0.1 tracks.
