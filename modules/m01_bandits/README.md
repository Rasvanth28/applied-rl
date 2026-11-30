# Module 1 — Bandits: the exploration–exploitation core

**Time:** 1 week (~10 h) · **Prereqs:** Module 0 · **Code:** `exercises.py`

> Bandits are RL with the state removed. Everything hard about exploration lives here, and it is
> also the most *deployed* form of RL on earth (recommendation, ads, pricing, clinical trials, A/B testing).

## Learning outcomes
1. Define regret and explain why "average reward" is the wrong yardstick during learning.
2. Implement ε-greedy, UCB1, Thompson sampling, gradient bandits and LinUCB from scratch.
3. Explain *why* UCB / Thompson achieve O(log T) regret while fixed-ε greedy is linear.
4. Derive the gradient-bandit update as stochastic gradient ascent — your first policy gradient.
5. Frame a real product decision as a contextual bandit, including logging for later offline evaluation.

---

## 1. Lecture notes

### 1.1 Setup
K arms. Pulling arm $a$ yields $R \sim \mathcal{D}_a$ with unknown mean $\mu_a$. Let $\mu^* = \max_a \mu_a$, gap $\Delta_a = \mu^* - \mu_a$.
**Pseudo-regret** after $T$ steps:
$$\bar{\mathcal{R}}_T = T\mu^* - \mathbb{E}\Big[\sum_{t=1}^T \mu_{A_t}\Big] = \sum_a \Delta_a\, \mathbb{E}[N_a(T)].$$
The second form is the key identity: **regret = Σ gap × how often you pulled the bad arm**. Good algorithms pull a bad arm only $O(\log T / \Delta_a^2)$ times.

**Lower bound (Lai & Robbins, 1985).** For any consistent algorithm,
$\liminf_T \mathbb{E}[N_a(T)]/\log T \ge 1/\mathrm{KL}(\mathcal{D}_a \,\|\, \mathcal{D}^*)$. So $\Omega(\log T)$ regret is unavoidable; the question is the constant.

### 1.2 Incremental estimation
Sample average $Q_{n+1} = Q_n + \tfrac{1}{n}(R_n - Q_n)$ — the template **NewEstimate ← Old + StepSize·(Target − Old)** that you will see in every RL algorithm in this course (TD, Q-learning, DQN loss, critic updates…).
With constant $\alpha$: $Q_{n+1} = (1-\alpha)^n Q_1 + \sum_i \alpha(1-\alpha)^{n-i} R_i$ — an exponential recency-weighted average. Robbins–Monro conditions $\sum \alpha_n = \infty,\ \sum \alpha_n^2 < \infty$ guarantee convergence; constant α violates the second on purpose to *track non-stationarity*.

### 1.3 ε-greedy
Explore uniformly with prob ε. Simple, robust, and **linear regret** for fixed ε (you keep paying ε·avg-gap forever). Decaying $\varepsilon_t \propto 1/t$ fixes this in theory but needs knowledge of the gaps.

### 1.4 Optimism in the face of uncertainty — UCB1
By Hoeffding, for rewards in [0,1]: $P(\mu_a > \hat\mu_a + u) \le e^{-2 N_a u^2}$. Setting the RHS to $t^{-4}$ gives $u = \sqrt{2\ln t / N_a}$.
$$A_t = \arg\max_a\ \hat\mu_a + c\sqrt{\tfrac{\ln t}{N_a}}$$
**Proof sketch of $O(\log T)$:** a suboptimal arm is pulled only if its upper bound exceeds $\mu^*$'s — once $N_a \gtrsim 8\ln T/\Delta_a^2$ that needs a confidence-interval failure, which is summably rare. (Work through the full proof in Lattimore & Szepesvári ch. 7.)

### 1.5 Thompson sampling (probability matching)
Maintain a posterior over $\mu_a$; sample $\tilde\mu_a$ from each; play argmax. For Bernoulli rewards with a Beta(1,1) prior the posterior is Beta(1+successes, 1+failures). It matches Lai–Robbins asymptotically, is trivially parallel/batched, and is what most production systems actually use.

### 1.6 Gradient bandits — the seed of policy gradients
Parameterise a policy $\pi_H(a) = \mathrm{softmax}(H)_a$. Maximise $J(H) = \sum_a \pi_H(a)\mu_a$. Using $\partial \pi(a)/\partial H_b = \pi(a)(\mathbb{1}_{a=b} - \pi(b))$:
$$\frac{\partial J}{\partial H_b} = \mathbb{E}_{A\sim\pi}\big[(R - B)(\mathbb{1}_{A=b} - \pi(b))\big]$$
for any baseline $B$ independent of $A$. **Exercise W2** asks you to prove this. The baseline doesn't change the expectation but slashes variance — the same trick reappears as the critic in actor–critic (Module 6).

### 1.7 Contextual bandits
Each round you see context $x_t$ (user features), choose $a$, see reward only for $a$ (**bandit feedback**). LinUCB assumes $\mathbb{E}[r\mid x,a] = \theta_a^\top x$ and uses the ridge-regression confidence ellipsoid
$\hat\theta_a^\top x + \alpha \sqrt{x^\top A_a^{-1}x}$.
This is a one-step MDP: actions don't affect future contexts. Remove that assumption and you have full RL.

### 1.8 From lab to production (read this twice)
- **Log propensities.** Always store $\pi(a_t\mid x_t)$ at decision time. Without it, you can never evaluate a new policy offline (inverse propensity scoring, Module 15). This is the #1 mistake teams make.
- **Delayed / batched feedback.** Real rewards arrive late and decisions are made in batches → Thompson is more robust than UCB (UCB is deterministic, so a batch all picks the same arm).
- **Non-stationarity.** User preferences drift; use discounting or sliding windows.
- **Guardrails.** Cap exploration on risky arms; monitor regret proxies.

---

## 2. Readings
- **Required:** Sutton & Barto (S&B) 2nd ed., Ch. 2. Lattimore & Szepesvári, *Bandit Algorithms*, Ch. 1, 4, 6–7 (free PDF).
- **Required:** Li, Chu, Langford, Schapire (2010), *A Contextual-Bandit Approach to Personalized News Article Recommendation*.
- Optional: Russo et al., *A Tutorial on Thompson Sampling* (2018). Agarwal et al., *Making Contextual Decisions with Low Technical Debt* (2016) — the Microsoft Decision Service paper; read it before the project.

## 3. Problem set (autograded)
```bash
pytest modules/m01_bandits -v
```
| # | Implement | Tests |
|---|---|---|
| P1 | `EpsilonGreedy` (sample-avg + constant α, random tie-break) | 4 |
| P2 | `UCB1` | 3 |
| P3 | `ThompsonBernoulli` | 2 |
| P4 | `GradientBandit` (stable softmax, baseline) | 3 |
| P5 | `LinUCB` | 2 |

## 4. Experiments (`python modules/m01_bandits/exercises.py`)
- E1 reproduce S&B Fig 2.2; E2 regret curves (given).
- **E3** reproduce S&B Fig 2.5 (gradient bandit ± baseline). **E4** non-stationary testbed (S&B Ex. 2.5).
- **E5** plot regret on a log-x axis. Which curves become straight lines? What does that tell you?

## 5. Written questions (answer in `journal/m01.md`)
- **W1.** Prove the regret decomposition $\bar{\mathcal{R}}_T = \sum_a \Delta_a\mathbb{E}[N_a(T)]$.
- **W2.** Derive the gradient-bandit update; prove that any action-independent baseline leaves the gradient unbiased.
- **W3.** Why does UCB's deterministic choice hurt with batched feedback but Thompson doesn't?
- **W4.** Optimistic initial values (Q₀=5) help on the stationary testbed but not on the non-stationary one. Why?

## 6. Project — "Ship a bandit" (applied)
Build a **contextual-bandit recommendation microservice**:
1. A simulator: users with latent features, items with latent features, click prob = sigmoid(uᵀv) + drift over time.
2. A FastAPI service with `POST /choose {context} -> {arm, propensity}` and `POST /reward {event_id, reward}`.
3. A logger writing `(context, arm, propensity, reward)` to Parquet/CSV.
4. Compare LinUCB vs Thompson (linear-Gaussian) vs random **online in the simulator**, and **offline** using IPS on the random-policy logs: does the offline estimate agree with the online truth?

Deliverable: repo + 1-page write-up with the regret plot and the offline/online agreement plot. This is a miniature of systems running at Microsoft, Netflix, Spotify.

## 7. You're done when
- [ ] All tests green · [ ] E3–E5 figures in `figures/` · [ ] W1–W4 written · [ ] Project service runs and logs propensities
