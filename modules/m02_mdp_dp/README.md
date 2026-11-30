# Module 2 — MDPs, Bellman equations & dynamic programming

**Time:** 1 week (~12 h) · **Prereqs:** Module 1, linear algebra · **Code:** `exercises.py`

> If you know the model, RL is "just" solving the Bellman equation. Every algorithm after this
> module is an approximation of what you implement here — with samples instead of P, and
> networks instead of tables. Master this and the rest is engineering + statistics.

## Learning outcomes
1. Formalise a decision problem as an MDP $(\mathcal S,\mathcal A,P,r,\gamma)$ and write its Bellman equations.
2. Prove the Bellman operators are γ-contractions in $\|\cdot\|_\infty$ and what that buys you.
3. Prove the policy improvement theorem.
4. Implement policy evaluation (iterative + exact), policy iteration, value iteration — fully vectorised.
5. Reason about when DP is feasible and what breaks at scale (motivating Modules 3–5).

---

## 1. Lecture notes

### 1.1 The MDP
State $s$, action $a$, transition $P(s'\mid s,a)$, reward $r(s,a)$, discount $\gamma\in[0,1)$. **Markov property**: the future depends on the past only through $s_t$. Return $G_t = \sum_{k\ge0}\gamma^k R_{t+k+1}$.
Policy $\pi(a\mid s)$. Values:
$$V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s],\qquad Q^\pi(s,a)=\mathbb E_\pi[G_t\mid S_t=s,A_t=a].$$

**Modelling is the job.** In applied work, *you* choose the state (what must be observed for Markov to hold?), the action space (what can the system actually actuate?), the reward (what do we actually want?) and γ (what horizon matters?). Bad modelling cannot be fixed by a better algorithm.

### 1.2 Bellman equations
Expectation: $V^\pi = r_\pi + \gamma P_\pi V^\pi$ where $r_\pi(s)=\sum_a\pi(a|s)r(s,a)$, $P_\pi(s,s')=\sum_a \pi(a|s)P(s'|s,a)$.
So $V^\pi = (I-\gamma P_\pi)^{-1} r_\pi$ — the inverse exists because $\|\gamma P_\pi\|_\infty=\gamma<1$ (Neumann series).

Optimality: $V^*(s) = \max_a \big[r(s,a)+\gamma\sum_{s'}P(s'|s,a)V^*(s')\big]$, $\ Q^*(s,a) = r(s,a)+\gamma\sum_{s'}P(s'|s,a)\max_{a'}Q^*(s',a')$.

### 1.3 Operators and contraction (the theorem everything rests on)
Define $T^\pi V = r_\pi + \gamma P_\pi V$ and $T^* V(s) = \max_a [r(s,a)+\gamma P(\cdot|s,a)^\top V]$.

**Claim.** $\|T^*U - T^*V\|_\infty \le \gamma\|U-V\|_\infty$.
*Proof.* Use $|\max_a f(a)-\max_a g(a)|\le\max_a|f(a)-g(a)|$:
$|T^*U(s)-T^*V(s)| \le \max_a \gamma\big|\sum_{s'}P(s'|s,a)(U(s')-V(s'))\big| \le \gamma\|U-V\|_\infty.$ ∎

By **Banach's fixed-point theorem**: unique fixed point $V^*$, and iterating $V_{k+1}=T^*V_k$ converges geometrically: $\|V_k - V^*\|_\infty \le \gamma^k\|V_0-V^*\|_\infty$. Your test suite checks exactly this ($\delta_{k+1}\le\gamma\delta_k$).
Corollary: to reach accuracy ε you need $O\big(\frac{\log(1/\varepsilon)}{1-\gamma}\big)$ iterations — the **effective horizon** $1/(1-\gamma)$ shows up in every sample-complexity bound you will meet.

### 1.4 Policy improvement theorem
If $Q^\pi(s,\pi'(s))\ge V^\pi(s)$ for all $s$, then $V^{\pi'}\ge V^\pi$.
*Proof.* Unroll: $V^\pi(s)\le Q^\pi(s,\pi'(s)) = \mathbb E[R_1+\gamma V^\pi(S_1)\mid \pi'] \le \mathbb E[R_1+\gamma Q^\pi(S_1,\pi'(S_1))\mid\pi'] \le\dots\le V^{\pi'}(s)$. ∎
Greedy improvement $\pi'(s)=\arg\max_a Q^\pi(s,a)$ satisfies the premise; if nothing improves, $V^\pi$ satisfies the optimality equation ⇒ $\pi$ is optimal.

### 1.5 Algorithms
| | Per-iteration cost | Iterations | Notes |
|---|---|---|---|
| Policy evaluation (iterative) | $O(S^2A)$ | $O(\log(1/\varepsilon)/(1-\gamma))$ | |
| Policy evaluation (exact) | $O(S^3)$ | 1 | linear solve |
| Policy iteration | $O(S^3+S^2A)$ | finite, usually tiny | ≤ $A^S$ policies, strongly polynomial for fixed γ (Ye 2011) |
| Value iteration | $O(S^2A)$ | $O(\log(1/\varepsilon)/(1-\gamma))$ | |

**Generalised Policy Iteration (GPI):** any interleaving of (partial) evaluation and (partial) improvement converges. Q-learning, SARSA, actor–critic, PPO… are all GPI with sampled, approximate steps. Keep this picture in your head for the whole course.

**LP view.** $V^*$ is the solution of $\min_V \sum_s\mu(s)V(s)$ s.t. $V(s)\ge r(s,a)+\gamma P(\cdot|s,a)^\top V\ \forall s,a$. Its dual variables are discounted state–action occupancy measures — this duality powers constrained RL and much of offline RL theory.

### 1.6 Why we can't stop here
1. **Unknown P** → learn from samples (Module 3). 2. **Huge S** (images, continuous) → function approximation (Modules 4–5). 3. **Huge/continuous A** → the max is itself an optimisation (Modules 6–8).

---

## 2. Readings
- **Required:** S&B Ch. 3–4. MIT 6.7920 (Cathy Wu) lectures on MDPs & DP (OCW/course site). David Silver's UCL Lectures 2–3 (video).
- **Reference:** Puterman, *Markov Decision Processes* Ch. 6. Bertsekas, *Dynamic Programming and Optimal Control* Vol. II Ch. 1–2. Agarwal, Jiang, Kakade, Sun — *RL: Theory and Algorithms* (the "AJKS" monograph, free) Ch. 1.

## 3. Problem set
```bash
pytest modules/m02_mdp_dp -v
```
P1 iterative policy evaluation · P2 exact evaluation · P3 `q_from_v`, `greedy_policy` · P4 policy iteration (with the tie-breaking trap) · P5 value iteration + Bellman residual.

## 4. Experiments (`python modules/m02_mdp_dp/exercises.py`)
E1 optimal policies for γ ∈ {0.5, 0.9, 0.99} · E2 contraction plot (given) · **E3** PI vs VI scaling (iterations vs wall-clock) · **E4** reward shaping effects on the optimal policy.

## 5. Written questions
- **W1.** Prove $T^\pi$ is a γ-contraction and that $V^\pi$ is its unique fixed point.
- **W2.** Show that if $\|V-V^*\|_\infty\le\varepsilon$, the greedy policy $\pi_V$ satisfies $\|V^{\pi_V}-V^*\|_\infty \le \frac{2\gamma\varepsilon}{1-\gamma}$. (This bound tells you how *value error* turns into *decision error* — it reappears in deep RL theory.)
- **W3.** Write the LP for $V^*$ and its dual. Interpret the dual variables.
- **W4.** An inventory problem: state = stock, action = order quantity, demand ~ Poisson. Specify the MDP fully. What is γ for a business that cares about ~1 quarter of daily decisions?

## 6. Project — "Optimise a real operation with DP"
Pick one and **solve it exactly**: (a) inventory control for a small shop with real demand data (Kaggle retail datasets), (b) EV charging scheduling against hourly electricity prices (download real day-ahead prices), (c) a maintenance/replacement policy for a machine with degradation states.
Deliverable: MDP spec, solved policy visualised, comparison against the heuristic people use in practice (e.g. "order up to S"), sensitivity analysis to γ and to model misspecification (perturb P by 10%, how much value is lost?). That last question is the seed of **robust RL** and **sim-to-real**.

## 7. You're done when
- [ ] All tests green · [ ] E1–E4 · [ ] W1–W4 (W2 is the important one) · [ ] Project with model-misspecification analysis
