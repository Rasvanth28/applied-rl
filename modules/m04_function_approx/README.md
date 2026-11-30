# Module 4 — Function approximation & the deadly triad

**Time:** 1 week (~10 h) · **Prereqs:** Module 3, gradients · **Code:** `exercises.py`

> Tables don't scale. The moment you approximate, you trade guarantees for generalisation —
> and learn exactly which guarantees you lost. This module is the bridge to deep RL.

## Learning outcomes
1. Derive semi-gradient TD from the mean-squared value error and say precisely why it is *not* a true gradient.
2. Implement tile coding and explain its generalisation/discrimination trade-off.
3. Solve Mountain Car with linear semi-gradient SARSA.
4. Reproduce divergence on Baird's counterexample and name the three ingredients of the deadly triad.
5. Know the convergence landscape: what is guaranteed for (on/off-policy) × (linear/nonlinear) × (MC/TD).

---

## 1. Lecture notes

### 1.1 Objective
Approximate $\hat v(s;\mathbf w)\approx v_\pi(s)$. Minimise the on-policy-weighted error
$\overline{VE}(\mathbf w)=\sum_s\mu(s)\,[v_\pi(s)-\hat v(s;\mathbf w)]^2$, $\mu$ = on-policy state distribution.
SGD with an unbiased target $U_t$ (e.g. $G_t$): $\mathbf w\leftarrow\mathbf w+\alpha[U_t-\hat v(S_t)]\nabla\hat v(S_t)$ — a true gradient method, converges to a local optimum.

### 1.2 Semi-gradient TD
Use $U_t=R+\gamma\hat v(S';\mathbf w)$, but **ignore its dependence on $\mathbf w$**. Not a gradient of any objective; it converges anyway in the linear on-policy case, to the **TD fixed point**
$\mathbf w_{TD}=A^{-1}b,\ A=\mathbb E[\mathbf x(\mathbf x-\gamma\mathbf x')^\top],\ b=\mathbb E[R\mathbf x]$, with
$\overline{VE}(\mathbf w_{TD})\le\frac{1}{1-\gamma}\min_{\mathbf w}\overline{VE}(\mathbf w)$ (Tsitsiklis & Van Roy, 1997).
Key step in that proof: $A$ is positive definite **because states are weighted by the on-policy distribution**. Break that (off-policy) and $A$ can have negative eigenvalues → divergence.

### 1.3 Features
- **State aggregation**, **polynomials/Fourier basis**, **RBFs**, **tile coding**: multiple offset grids; each tiling contributes one active binary feature. Width controls generalisation, #tilings controls resolution. Sparse ⇒ O(n_tilings) updates. Still a superb baseline for low-dimensional control (robotics joints, process control).
- **Neural networks**: learned features. All the instabilities below get worse.
- Step size: with binary features and $n$ active, $\alpha=\frac{1}{n}$ ≈ "move all the way to the target in one step". Hence $\alpha=0.5/n_{\text{tilings}}$.

### 1.4 The deadly triad
Instability can arise when you combine **(1) function approximation, (2) bootstrapping, (3) off-policy training**. Any two are fine. Baird's counterexample: all rewards 0, the true value (0) is exactly representable, yet the weights blow up.
Fixes and their descendants:
| Fix | Idea | Where you'll see it |
|---|---|---|
| Gradient-TD (GTD2, TDC) | true SGD on the projected Bellman error | theory, linear off-policy |
| Emphatic TD | reweight updates to restore stability | theory |
| Target networks | freeze the bootstrap target | DQN (Module 5) |
| Experience replay near-on-policy | keep data distribution close to current policy | DQN, SAC |
| Avoid off-policy bootstrap (n-step, λ) | less bootstrapping | Rainbow, PPO+GAE |
| Conservatism | penalise OOD actions | Offline RL (Module 11) |

### 1.5 Control with approximation
Episodic semi-gradient SARSA works well; continuing tasks need the **average-reward** formulation (discounting is ill-posed with approximation — S&B §10.4; important for real always-on systems such as data-centre cooling or traffic control).

---

## 2. Readings
- **Required:** S&B Ch. 9 (§9.1–9.5), Ch. 10 (§10.1–10.4), Ch. 11 (§11.1–11.3, skim rest).
- **Required:** van Hasselt et al. (2018) *Deep RL and the Deadly Triad*.
- Optional: Tsitsiklis & Van Roy (1997). Sutton, Maei et al. (2009) *Fast gradient-descent methods for TD learning with linear FA* (TDC).

## 3. Problem set
```bash
pytest modules/m04_function_approx -v
```
P1 `TileCoder` · P2 `LinearQ` · P3 semi-gradient SARSA on Mountain Car · P4 Baird divergence.

## 4. Experiments
E1 #tilings sweep (S&B Fig 10.2) · E2 cost-to-go surface · E3 Baird plot · **E4** TDC converges on Baird · **E5** swap tiles for an MLP — observe instability (motivates Module 5).

## 5. Written questions
- **W1.** Compute $\nabla_{\mathbf w}$ of the *true* squared TD error $\mathbb E[(R+\gamma\hat v(S')-\hat v(S))^2]$. Why does minimising it give the wrong answer in stochastic environments (the double-sampling problem)?
- **W2.** Justify $\alpha=0.5/n_{\text{tilings}}$.
- **W3.** For Baird, compute $A$ under the behaviour distribution and show it has an eigenvalue with negative real part.
- **W4.** Which of the triad does DQN have? Which does PPO have? Which does offline RL have?

## 6. Project — "Classic control on real hardware specs"
Model a **DC motor or a heating system** (first-order thermal ODE with real parameters from a datasheet or your room) as a Gymnasium env with continuous state, discretised actions. Solve with tile-coded SARSA. Compare to a tuned PID controller on (a) tracking error, (b) energy, (c) robustness to a 20% parameter change. Most industrial control is still PID: understanding *when RL actually beats it* is the applied researcher's edge.

## 7. You're done when
- [ ] All tests green · [ ] E1–E5 · [ ] W1–W4 · [ ] RL-vs-PID report
