# Module 3 — Learning from experience: Monte Carlo, TD, SARSA, Q-learning

**Time:** 1.5 weeks (~15 h) · **Prereqs:** Module 2 · **Code:** `exercises.py`

> Temporal-difference learning is "the one idea central and novel to RL" (Sutton & Barto).
> Every deep RL algorithm you will build — DQN, actor-critic, PPO, SAC — is a TD method underneath.

## Learning outcomes
1. Derive MC and TD as stochastic approximations of the Bellman expectation equation.
2. Explain the bias–variance trade-off between MC, n-step and TD, and how λ interpolates.
3. Implement eligibility traces and verify the forward/backward view equivalence (for λ=0 exactly).
4. Distinguish on-policy (SARSA) and off-policy (Q-learning) control and predict their behaviour.
5. Explain maximisation bias and fix it with Double Q-learning.
6. Handle `terminated` vs `truncated` correctly — a bug that silently ruins real projects.

---

## 1. Lecture notes

### 1.1 Monte Carlo: average the returns
$V^\pi(s) = \mathbb E[G_t\mid S_t=s]$ ⇒ estimate it by averaging sampled returns. **Unbiased**, but variance grows with episode length and stochasticity; needs episodes to *end*.

### 1.2 TD(0): bootstrap
Replace $G_t$ with the one-step target $R_{t+1}+\gamma V(S_{t+1})$:
$$V(S_t)\leftarrow V(S_t)+\alpha\underbrace{\big[R_{t+1}+\gamma V(S_{t+1})-V(S_t)\big]}_{\delta_t\ \text{(TD error)}}$$
This is a stochastic, sampled application of $T^\pi$ from Module 2. **Biased** (the target uses your own current guess) but **low variance** and **online**. On the random-walk (E1) TD wins for every α you try — understand why.
*Batch view:* on a fixed dataset, batch-MC finds the minimum-MSE fit to observed returns; batch-TD finds the value function of the **maximum-likelihood Markov model** — the "certainty-equivalence" estimate (S&B §6.3). That is the real reason TD tends to win on Markov problems.

### 1.3 n-step returns and λ-returns
$G^{(n)}_t = R_{t+1}+\dots+\gamma^{n-1}R_{t+n}+\gamma^nV(S_{t+n})$. n=1 is TD, n=∞ is MC.
The λ-return averages all of them: $G^\lambda_t=(1-\lambda)\sum_{n\ge1}\lambda^{n-1}G^{(n)}_t$.
**Backward view (eligibility traces):** $z\leftarrow\gamma\lambda z+\nabla V(S_t)$; $V\leftarrow V+\alpha\delta_t z$. One step of credit assignment, smeared back over recently visited states. Offline, forward and backward views are equivalent; True-Online TD(λ) makes it exact online.
**Why you care:** GAE (Module 6/7), the heart of PPO, *is* the λ-return applied to advantages.

### 1.4 Control: GPI with samples
We need $Q$, not $V$ (no model to look ahead). Exploration needed ⇒ ε-greedy.
- **SARSA** (on-policy): target $R+\gamma Q(S',A')$, $A'\sim\pi_\varepsilon$. Learns the value of the policy *including* its exploration. Converges to $Q^*$ under GLIE (ε→0).
- **Q-learning** (off-policy): target $R+\gamma\max_{a'}Q(S',a')$. Learns $Q^*$ regardless of behaviour (given sufficient coverage). Stochastic approximation of $T^*$; converges w.p.1 with Robbins–Monro steps and infinite visits (Watkins & Dayan, 1992).
- **Expected SARSA:** target $R+\gamma\sum_{a'}\pi(a'|S')Q(S',a')$. Removes the sampling variance of $A'$; generalises both.

**Cliff walking** makes the difference visible: Q-learning learns the optimal cliff-edge path but *falls off during training*; SARSA learns a safer path because it knows it will sometimes explore. In a real system (a robot, a trading bot, a dosing policy) **online performance is what you pay for**. This is the doorway to *safe RL*.

### 1.5 Maximisation bias
$\mathbb E[\max_a \hat Q(a)] \ge \max_a \mathbb E[\hat Q(a)]$ (Jensen). Q-learning's max over noisy estimates is optimistic, and the bias propagates through bootstrapping. **Double Q-learning** decouples selection from evaluation: $A^*=\arg\max_a Q_1(S',a)$, evaluate with $Q_2(S',A^*)$. Double DQN (Module 5) is this idea with a target network.

### 1.6 Terminated vs truncated (production-grade detail)
Gymnasium returns `terminated` (the MDP actually ended: goal, death) and `truncated` (time limit, external cut-off). Only `terminated` means "future value = 0". If you zero the bootstrap on truncation you teach the agent that time limits are death — a classic silent bug (Pardo et al., 2018, *Time Limits in RL*). Every target in this course uses `(1 - terminated)`.

### 1.7 The deadly triad preview
Off-policy + bootstrapping + function approximation ⇒ possible divergence. Tabular is safe. Module 4 shows the counterexample.

---

## 2. Readings
- **Required:** S&B Ch. 5 (§5.1–5.4), Ch. 6, Ch. 7 (§7.1–7.2), Ch. 12 (§12.1–12.2).
- **Required:** Silver UCL Lectures 4–5. Berkeley CS285 Lecture on value-based methods (Levine).
- Optional: van Hasselt (2010) *Double Q-learning*. Pardo et al. (2018) *Time Limits in Reinforcement Learning*. Seijen & Sutton (2014) *True Online TD(λ)*.

## 3. Problem set
```bash
pytest modules/m03_td -v
```
P1 MC (first/every visit) · P2 TD(0) · P3 TD(λ) traces · P4 ε-greedy, SARSA, Expected SARSA, Q-learning, Double Q.

## 4. Experiments
E1 TD vs MC on random walk (given) · E2 cliff walking (given) · **E3** maximisation bias (S&B Fig 6.5) · **E4** TD(λ) α–λ sweep (S&B Fig 12.3).

## 5. Written questions
- **W1.** Show TD(0) on a fixed batch converges to the certainty-equivalence estimate. Construct a 2-state example where batch-MC and batch-TD disagree (S&B Example 6.4) and argue which is "right".
- **W2.** Show that the sum of TD errors along an episode equals the MC error, if V is held fixed: $G_t-V(S_t)=\sum_k\gamma^{k-t}\delta_k$.
- **W3.** Why does SARSA with fixed ε not converge to $Q^*$? What does it converge to?
- **W4.** A delivery robot gets `truncated=True` at 500 steps. Write down the correct target for the final transition and explain what goes wrong if you use `done = terminated or truncated`.

## 6. Project — "Tabular agent for a real-ish system"
Write your own **Gymnasium environment** (this is the most important practical skill of the course: wrapping a real problem as an env). Options:
- **Elevator dispatch** for a 6-floor building with Poisson arrivals (state: car position, direction, hall-call bitmap).
- **Traffic signal** at one intersection with queue-length buckets.
- **Taxi-v4** extended with fuel and refuelling stations.
Requirements: pass `gymnasium.utils.env_checker.check_env`; solve it with Q-learning and SARSA; compare against a hand-written heuristic; plot learning curves with 10 seeds and 95% CIs. Keep the env — you will return to it with DQN (Module 5) and PPO (Module 7) when you make the state space too big for a table.

## 7. You're done when
- [ ] All tests green · [ ] E1–E4 · [ ] W1–W4 · [ ] Custom env passes `check_env` and beats your heuristic
