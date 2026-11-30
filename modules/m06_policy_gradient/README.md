# Module 6 — Policy gradients & actor–critic

**Time:** 1.5 weeks (~15 h) · **Prereqs:** Modules 1 (gradient bandit), 3, 5 · **Code:** `exercises.py`

> Stop learning values and deriving a policy from them — optimise the policy directly.
> This is the family behind PPO, SAC, AlphaStar, robot locomotion, and RLHF for LLMs.

## Learning outcomes
1. Derive the policy gradient theorem (likelihood-ratio form) from scratch, including why dynamics drop out.
2. Prove baselines are unbiased and show empirically how much variance they remove.
3. Implement categorical and Gaussian policies; REINFORCE with a learned baseline.
4. Derive GAE as an exponentially-weighted sum of TD errors and connect it to TD(λ).
5. Explain the bias/variance knobs: γ, λ, n-step, critic quality.

---

## 1. Lecture notes

### 1.1 The objective and the log-derivative trick
$J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)]$, $p_\theta(\tau)=\rho(s_0)\prod_t\pi_\theta(a_t|s_t)P(s_{t+1}|s_t,a_t)$.
$\nabla_\theta J=\mathbb E[R(\tau)\nabla_\theta\log p_\theta(\tau)]$ and $\nabla_\theta\log p_\theta(\tau)=\sum_t\nabla_\theta\log\pi_\theta(a_t|s_t)$ — **the dynamics vanish**. You can optimise a policy in a system you can't model or differentiate (a simulator binary, a real robot, a user).

### 1.2 Causality → reward-to-go
Actions can't affect past rewards: $\nabla J=\mathbb E\big[\sum_t\nabla\log\pi(a_t|s_t)\,G_t\big]$ with $G_t=\sum_{k\ge t}\gamma^{k-t}r_k$. Fewer noise terms, same expectation.

### 1.3 Baselines
For any $b(s_t)$: $\mathbb E_{a\sim\pi}[\nabla\log\pi(a|s)\,b(s)]=b(s)\nabla\sum_a\pi(a|s)=b(s)\nabla 1=0$. Unbiased, and choosing $b\approx V^\pi$ removes most variance. Then $G_t-V(s_t)$ estimates the **advantage** $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$.

### 1.4 The policy gradient theorem (general form)
$\nabla J(\theta)=\frac{1}{1-\gamma}\mathbb E_{s\sim d^\pi,a\sim\pi}\big[\nabla\log\pi_\theta(a|s)\,A^\pi(s,a)\big]$,
$d^\pi$ = discounted state-visitation distribution. Note: in practice nearly everyone drops the $\gamma^t$ weighting on states — the resulting estimator is technically biased (Thomas, 2014; Nota & Thomas, 2020). Know this when reading theory papers.

### 1.5 Actor–critic
Replace Monte Carlo $G_t$ with a learned critic: one-step advantage $\hat A_t=r_t+\gamma V(s_{t+1})-V(s_t)=\delta_t$. Lower variance, more bias. This is GPI again: the critic evaluates, the actor improves.

### 1.6 Generalized Advantage Estimation
$\hat A^{(n)}_t=\sum_{k=0}^{n-1}\gamma^k\delta_{t+k}$ (n-step advantage). Exponentially average:
$$\hat A^{\text{GAE}(\gamma,\lambda)}_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}.$$
λ=0 → TD (low var, biased by critic); λ=1 → MC minus baseline (unbiased, high var). Typical: γ=0.99, λ=0.95. Computed with one backward pass — exactly the λ-return from Module 3.

### 1.7 Practicalities that matter
- **Advantage normalisation** per batch: crude but very effective (changes effective step size).
- **Entropy bonus** $+\beta\,\mathcal H[\pi(\cdot|s)]$ to delay premature collapse.
- **Continuous actions**: Gaussian with state-independent log-std; squash with tanh *and correct the log-prob* (Module 8) or clip at the env.
- **Step size is everything**: a too-large step changes the policy so much the data you collected is useless, and there's no replay to recover. → Module 7 (trust regions).

---

## 2. Readings
- **Required:** S&B Ch. 13. OpenAI Spinning Up — *Intro to Policy Optimization* (parts 1–3). Levine CS285 Lectures 5–6.
- **Required:** Schulman et al. (2016) *High-Dimensional Continuous Control Using GAE*.
- Optional: Williams (1992) REINFORCE. Sutton et al. (2000) *Policy gradient methods for RL with function approximation*. Mnih et al. (2016) A3C. Agarwal et al. (2021) *On the theory of policy gradient methods* (global convergence of softmax PG).

## 3. Problem set
```bash
pytest modules/m06_policy_gradient -v
pytest modules/m06_policy_gradient -m slow -v
```
P1 reward-to-go · P2 categorical & Gaussian policies · P3 surrogate loss (incl. an **unbiasedness test** of your estimator against the analytic gradient) · P4 GAE · P5 REINFORCE with baseline.

## 4. Experiments
E1 baseline/normalisation ablation (given) · **E2** measure gradient variance directly · **E3** one-step actor–critic · **E4** Pendulum with a Gaussian policy.

## 5. Written questions
- **W1.** Derive the policy gradient theorem (1.4) including the $1/(1-\gamma)$ factor.
- **W2.** Show $\hat A^{\text{GAE}}$ with λ=1 equals $G_t-V(s_t)$, and with λ=0 equals $\delta_t$.
- **W3.** What is the optimal (variance-minimising) constant baseline? (Hint: it weights returns by $\|\nabla\log\pi\|^2$.)
- **W4.** Why can't REINFORCE reuse old data, while DQN can? What would you need to do to reuse it? (→ importance sampling → PPO.)

## 6. Project — "Policy gradient for a non-differentiable system"
Pick a black-box system where you **cannot** compute gradients: e.g. tune the parameters of a **video encoder** (ffmpeg CRF/preset per scene) for quality-vs-bitrate, a **compiler pass ordering** (CompilerGym-style, via LLVM `opt` flags) for code size, or a **database knob tuner** (SQLite PRAGMAs on a benchmark). Frame it as an episodic MDP, train REINFORCE/actor-critic, compare against random search and Bayesian optimisation. This is precisely how RL enters real software stacks.

## 7. You're done when
- [ ] All tests green (incl. slow) · [ ] E1–E4 · [ ] W1–W4 · [ ] Black-box optimisation project vs baselines
