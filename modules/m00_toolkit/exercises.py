"""Module 0 — Prerequisites on-ramp: Python/NumPy, probability, linear algebra, gradients, PyTorch, Gymnasium.

You learn the math by CODING it. Read the matching section in README / pdf/m00_toolkit.pdf first,
then fill in one function at a time and run only its tests, e.g.:

    pytest modules/m00_toolkit -v -k running_mean
    pytest modules/m00_toolkit -v -k "part_a"         # a whole part
    pytest modules/m00_toolkit -v                     # everything

Rules: replace each `raise NotImplementedError`. Don't rename functions or arguments.
When stuck: print things! `print(x, type(x), np.shape(x))` solves half of all bugs.
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn


# ============================================================================ Part A — Python & NumPy  (week 1)
def running_mean(xs):
    """Mean of the first 1, 2, 3, ... elements.   running_mean([2, 4, 9]) -> [2.0, 3.0, 5.0]
    Use a plain for-loop and keep a running total. (This is how a bandit tracks an arm's average.)""" 
    running_mean_array = np.cumsum(np.asarray(xs))/np.arange(1,len(xs)+1)
    return running_mean_array.tolist()
   

def all_argmax(xs):
    """Indices of ALL maximal elements, in order.   all_argmax([1, 5, 2, 5]) -> [1, 3]
    Hint: max(xs), then a list comprehension with enumerate."""
    arr = np.asarray(xs)
    return np.flatnonzero(arr == arr.max()).tolist()
 

def discounted_sum(rewards, gamma):
    """r0 + γ r1 + γ² r2 + ...     discounted_sum([1, 1, 1], 0.5) -> 1.75
    This number is the 'return' — the thing every RL agent maximises."""
    G = 0
    for r in reversed(rewards):
        G = r + gamma*G
    return G
    


def one_hot(indices, n):
    """NumPy, no Python loop.  one_hot([2, 0], 3) -> [[0,0,1],[1,0,0]]   shape (len(indices), n)
    Hint: start from np.zeros, then 'fancy indexing': out[np.arange(k), indices] = 1."""
    one_hot_array = np.zeros((len(indices),n))
    one_hot_array[np.arange(len(indices)),indices] = 1
    return one_hot_array
   


def normalize_rows(M):
    """Divide each row by its sum so every row sums to 1 (turns counts into probabilities).
    NumPy broadcasting, no loop. Hint: M.sum(axis=1, keepdims=True) has shape (rows, 1)."""
    M = np.asarray(M,dtype=float)
    row_sum = M.sum(axis=1,keepdims=True)
    normalized = M/row_sum
    return normalized


# ============================================================================ Part B — probability by simulation  (week 2)
def estimate_pi(n, rng):
    """Throw n random points into the unit square (rng.random((n, 2))). The fraction landing inside
    the quarter circle x² + y² <= 1 approaches π/4. Return 4 * fraction.
    This is the Monte Carlo idea: estimate an expectation by averaging random samples."""
    square_points = rng.random((n,2))
    square_points_square = square_points ** 2
    square_points_square_sum = square_points_square.sum(axis=1)
    fraction = (square_points_square_sum <= 1).mean()     
    return 4*fraction


def expectation(values, probs):
    """E[X] = Σ_i p_i x_i  for a discrete random variable."""
    expected = (values * probs).sum()
    return expected 
    raise NotImplementedError


def variance(values, probs):
    """Var[X] = E[(X - E[X])²] = Σ_i p_i (x_i - μ)²."""
    var = (probs * ((values - expectation(values,probs))**2)).sum()
    return var
   


def sample_categorical(probs, n, rng):
    """Draw n samples from a categorical distribution WITHOUT rng.choice.
    Inverse-CDF method: cdf = np.cumsum(probs); draw u ~ Uniform(0,1); the sample is the first index i
    with cdf[i] > u. Vectorised: np.searchsorted(cdf, u, side="right"). Return an int array of length n."""
    cdf = np.cumsum(probs)
    u = rng.uniform(low=0.0,high=1.0,size=n)
    array = np.searchsorted(cdf,u,side="right")
    return array
   


def beta_posterior(successes, failures, a=1.0, b=1.0):
    """Bayesian coin. Prior Beta(a, b). After observing the data the posterior is
    Beta(a + successes, b + failures). Return (a_new, b_new, posterior_mean) where mean = a/(a+b).
    (Thompson sampling in Module 1 is literally this, once per arm.)"""
    a_new = a + successes
    b_new = b + failures
    mean = a_new/(a_new+b_new)
    return (a_new,b_new,mean)
    


def expected_max_of_noisy(means, noise_std, n_trials, rng):
    """Simulate: add Gaussian noise (std noise_std) to every mean, take the max, repeat n_trials times,
    return the average max. You'll see it is LARGER than max(means): picking the best of noisy
    estimates is optimistic. This 'maximisation bias' is why Double Q-learning exists (Module 3)."""
    noise = rng.normal(loc=0,scale=noise_std,size=(n_trials,len(means)))
    noisy_means = means + noise
    max_noisy_means = noisy_means.max(axis=1)
    avg_max_noisy_means = max_noisy_means.mean()
    return avg_max_noisy_means
    raise NotImplementedError


def bootstrap_ci(data, n_boot, rng, alpha=0.05):
    """Bootstrap confidence interval for the mean: resample `data` WITH replacement n_boot times
    (rng.integers for indices), compute each resample's mean, return the (alpha/2, 1-alpha/2) quantiles
    as a tuple (low, high). You'll use this to report every RL result in this course."""
    resample_pos = rng.integers(low=0,high=len(data),size=(n_boot,len(data)))
    resamples = data[resample_pos]
    resamples_avg = resamples.mean(axis=1)
    low,high = np.quantile(resamples_avg,[alpha/2,1-(alpha/2)])
    return (low,high)
    

# ============================================================================ Part C — linear algebra  (week 2–3)
def matvec(A, x):
    """Matrix-vector product with plain Python loops (A is a list of rows). Return a list.
    Entry i is the dot product of row i with x. (Then appreciate that numpy's A @ x does this in C.)"""
    return np.array(A)@np.array(x) 
    

def stationary_distribution(P, iters=10_000, tol=1e-12):
    """P is a Markov chain's transition matrix: P[i, j] = Pr(next = j | now = i), rows sum to 1.
    Start from the uniform distribution d and repeat d <- d @ P until it stops changing (max abs change
    < tol). The result satisfies d = d P: the long-run fraction of time spent in each state."""
    n = len(P)
    d = np.full(shape=n,fill_value = 1/n)
    for i in range(iters):
        d_new = d @ P
        if np.abs(d_new-d).max() < tol:
            return d_new
        d = d_new
    return d


def ridge_regression(X, y, lam):
    """Least squares with an L2 penalty:  w = argmin ||X w - y||² + lam ||w||²  has the closed form
    w = (XᵀX + lam I)⁻¹ Xᵀ y.  Use np.linalg.solve(A, b), never np.linalg.inv."""
    b = X.T @ y
    A = X.T @ X
    A += lam * np.eye(X.shape[1])
    w = np.linalg.solve(A,b)
    return w
  


def mrp_values(P, r, gamma):
    """Value of every state in a Markov *reward* process: v = r + γ P v  (the Bellman equation!).
    Rearrange to (I - γP) v = r and solve. This one line is the heart of Module 2."""
    P = np.asarray(P,float)
    r = np.asarray(r,float)
    A = np.eye(P.shape[1]) - gamma*P
    v = np.linalg.solve(A,r)
    return v
 


# ============================================================================ Part D — calculus & gradients  (week 3)
def numerical_grad(f, x, eps=1e-5):
    """Gradient of a scalar function f at array x by central differences:
    ∂f/∂x_i ≈ (f(x + eps e_i) - f(x - eps e_i)) / (2 eps), with e_i the i-th unit vector.
    Return an array shaped like x. Your best friend for checking any gradient you derive by hand."""
    raise NotImplementedError


def gradient_descent(grad_fn, x0, lr, steps):
    """Repeat x <- x - lr * grad_fn(x) `steps` times starting from x0. Return final x (don't mutate x0)."""
    raise NotImplementedError


def mse_and_grad(w, X, y):
    """Loss L(w) = mean((X w - y)²) and its gradient ∇L = (2/n) Xᵀ (X w - y).  Return (loss_float, grad).
    Derive the gradient on paper first (chain rule), then check it with numerical_grad."""
    raise NotImplementedError


def softmax(z):
    """softmax(z)_i = exp(z_i) / Σ_j exp(z_j), along the last axis. Subtract the max first, otherwise
    exp(1000) overflows to inf. Every discrete policy in this course is a softmax over 'logits'."""
    raise NotImplementedError


def logsumexp(z):
    """log Σ_i exp(z_i) for a 1-D array, computed stably:  m + log Σ exp(z_i - m),  m = max(z)."""
    raise NotImplementedError


class Value:
    """Your own tiny autograd engine (after Karpathy's 'micrograd'). A Value holds a number (.data),
    its gradient (.grad), the Values it was computed from (._prev) and a function (._backward) that
    pushes out.grad back to its inputs using the chain rule.

    Implement __add__, __mul__, tanh, exp and backward. Rules for each `_backward`:
        out = a + b   ->  a.grad += out.grad;          b.grad += out.grad
        out = a * b   ->  a.grad += b.data * out.grad; b.grad += a.data * out.grad
        out = tanh(a) ->  a.grad += (1 - out.data**2) * out.grad
        out = exp(a)  ->  a.grad += out.data * out.grad
    Use += (not =): a Value used twice must accumulate gradient from both uses.
    backward(): topologically sort the graph (children before parents), set self.grad = 1,
    then call ._backward() on each node in REVERSE order.
    Once this works you understand what loss.backward() does in PyTorch.
    """

    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        raise NotImplementedError

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        raise NotImplementedError

    def tanh(self):
        raise NotImplementedError

    def exp(self):
        raise NotImplementedError

    def backward(self):
        raise NotImplementedError

    # given: these reuse your + and *
    __radd__ = __add__
    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other


# ============================================================================ Part E — PyTorch  (week 4)
def gather_actions(q, actions):
    """q: (B, A) tensor of Q-values for every action. actions: (B,) ints. Return (B,) with q[i, actions[i]].
    No Python loop. Hint: q.gather(1, actions.unsqueeze(1)).squeeze(1)  — work out WHY each step is needed."""
    raise NotImplementedError


def td_target(rewards, next_q, terminated, gamma):
    """y = r + γ (1 - terminated) max_a next_q[:, a]   shapes: (B,), (B, A), (B,) -> (B,)
    Return it DETACHED from the graph (.detach()): targets are constants, we never backprop through them."""
    raise NotImplementedError


def fit_sine(seed=0, steps=2000):
    """Supervised warm-up. Data: x = 256 points in [-3, 3] (shape (256, 1)), y = sin(x) + 0.05 noise.
    Model: MLP 1 -> 64 -> 64 -> 1 with Tanh. Adam, lr 1e-2, MSE loss, `steps` steps.
    The training loop is always:  loss = ...; opt.zero_grad(); loss.backward(); opt.step()
    Call torch.manual_seed(seed) first. Return (model, final_loss_as_python_float)."""
    raise NotImplementedError


# ============================================================================ Part F — Gymnasium  (week 4)
def run_episodes(env_id, policy, n_episodes, seed):
    """Run `policy` (a function obs -> action) for n_episodes in gym.make(env_id). Reset episode i with
    seed=seed + i. An episode ends when terminated OR truncated. Return the list of total rewards.
    This loop — reset, act, step, repeat — is the skeleton of every RL algorithm."""
    raise NotImplementedError


def cartpole_heuristic(obs):
    """Your first controller, no learning. obs = [cart position, cart velocity, pole angle, pole angular
    velocity]; action 0 pushes left, 1 pushes right. Design a rule that keeps the pole up.
    Target: average return >= 195 over 20 episodes (random policy gets ~22).
    Hint: pushing toward the side the pole is falling works a little. What if you also look at where
    the pole is GOING (its angular velocity)?"""
    raise NotImplementedError


# ============================================================================ playground
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("π ≈", estimate_pi(100_000, rng))
    print("max of means = 1.0, E[max of noisy] =", expected_max_of_noisy([1.0, 1.0, 1.0, 1.0], 0.5, 10_000, rng))
    print("CartPole random:   ", np.mean(run_episodes("CartPole-v1", lambda o: int(rng.integers(2)), 20, 0)))
    print("CartPole heuristic:", np.mean(run_episodes("CartPole-v1", cartpole_heuristic, 20, 0)))
