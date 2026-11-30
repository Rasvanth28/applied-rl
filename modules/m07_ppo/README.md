# Module 7 — Trust regions & PPO

**Time:** 2 weeks (~20 h) · **Prereqs:** Module 6 · **Code:** `exercises.py`

> PPO is the default RL algorithm in industry: robotics (Isaac Gym/Lab), games (OpenAI Five),
> chip design, and the RL stage of LLM training. You will build it, instrument it, and learn to read
> its diagnostics like a doctor reads vitals.

## Learning outcomes
1. Derive the surrogate objective from the performance-difference lemma and see why step size must be controlled.
2. Explain natural gradient / TRPO, then PPO-clip as a first-order approximation.
3. Implement PPO with vectorised envs, GAE, minibatch epochs, value clipping, entropy bonus, lr annealing.
4. Correctly bootstrap on truncation in a vectorised setting.
5. Diagnose runs from approx-KL, clip fraction, entropy, explained variance.

---

## 1. Lecture notes

### 1.1 Performance difference lemma (Kakade & Langford, 2002)
$J(\pi')-J(\pi)=\frac{1}{1-\gamma}\mathbb E_{s\sim d^{\pi'},a\sim\pi'}[A^\pi(s,a)]$.
We can't sample $d^{\pi'}$ (new policy's states), so approximate with $d^\pi$ and importance-weight the actions:
$$L_\pi(\pi')=\mathbb E_{s\sim d^\pi,a\sim\pi}\Big[\tfrac{\pi'(a|s)}{\pi(a|s)}A^\pi(s,a)\Big].$$
$L$ matches $J$ to first order at $\pi'=\pi$, and the error is bounded by $\max_s \mathrm{KL}(\pi\|\pi')$ (Schulman et al., 2015). **So: maximise L while staying close in KL** — that's a trust region.

### 1.2 Natural gradient & TRPO
Maximise $g^\top\Delta\theta$ s.t. $\tfrac12\Delta\theta^\top F\Delta\theta\le\delta$ ($F$ = Fisher information) ⇒ $\Delta\theta\propto F^{-1}g$: steepest ascent in *distribution space*, invariant to parameterisation. TRPO solves $F^{-1}g$ with conjugate gradient + line search. Correct but heavy.

### 1.3 PPO-clip
$$L^{\text{CLIP}}=\mathbb E\big[\min(r_t\hat A_t,\ \mathrm{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t)\big],\quad r_t=\tfrac{\pi_\theta(a_t|s_t)}{\pi_{\text{old}}(a_t|s_t)}.$$
The `min` makes it a pessimistic bound: once the ratio has moved past $1\pm\epsilon$ *in the improving direction*, the gradient is zero (your test checks exactly this). It is **not** a hard KL constraint — the policy can still drift, which is why practitioners monitor approx-KL and often early-stop.

Full loss: $-L^{\text{CLIP}}+c_v L^{V}-c_e\mathcal H[\pi]$.

### 1.4 The implementation details that actually matter
Huang et al. (2022) list 37. The essential ones (you implement all of these):
vectorised envs · GAE(λ=0.95) · minibatch epochs (4×4) · per-minibatch advantage normalisation · value clipping (debated) · orthogonal init with 0.01 actor head · Adam eps=1e-5 · lr annealing · global grad-norm clipping 0.5 · entropy 0.01 · **truncation bootstrap**.
Engstrom et al. (2020) showed many of PPO's gains over TRPO come from these "code-level optimisations", not the clip. Lesson for a researcher: **ablate your tricks**.

### 1.5 Reading the vitals
| Metric | Healthy | If not |
|---|---|---|
| approx_kl | ~0.005–0.03 | ↑ lr too high / too many epochs; ↓ not learning |
| clipfrac | ~0.05–0.2 | >0.3: updates too aggressive |
| entropy | slowly decreasing | collapses early → premature convergence; increase ent_coef |
| explained_variance | → 0.5–1 | ≤0: critic useless, advantages are noise |
| value loss | stable/decreasing | spikes: reward scale — normalise rewards |

### 1.6 Scaling up
Reward/observation normalisation wrappers; continuous actions (Gaussian head, state-independent log-std); thousands of GPU-parallel envs (Isaac Lab, Brax, MJX, EnvPool) — PPO's simplicity makes it the best citizen of massively parallel simulation. LLM-RLHF PPO (Module 14) is the same algorithm with tokens as actions.

---

## 2. Readings
- **Required:** Schulman et al. (2017) *PPO*. Schulman et al. (2015) *TRPO* (§2–4). Huang et al. (2022) *The 37 Implementation Details of PPO* (ICLR blog track).
- **Required:** Engstrom et al. (2020) *Implementation Matters in Deep Policy Gradients*. Andrychowicz et al. (2021) *What Matters in On-Policy RL? A Large-Scale Empirical Study*.
- **Code reading:** CleanRL `ppo.py`, `ppo_continuous_action.py`.
- Optional: Kakade (2001) *Natural policy gradient*. Achiam (2017) *Constrained Policy Optimization*.

## 3. Problem set
```bash
pytest modules/m07_ppo -v
pytest modules/m07_ppo -m slow -v
```
P1 clip loss, value loss, approx-KL, clip fraction · P2 ActorCritic with proper init · P3 vectorised GAE · P4 full PPO loop with diagnostics.

## 4. Experiments
E1 5-seed curves + CSV diagnostics (given) · **E2** ablation study of implementation details · **E3** "remove the trust region" · **E4** continuous control (Pendulum → MuJoCo).

## 5. Written questions
- **W1.** Prove the performance difference lemma.
- **W2.** Show that the gradient of $L_\pi(\pi')$ at $\pi'=\pi$ equals the policy gradient.
- **W3.** Construct a case where PPO-clip's ratio leaves $[1-\epsilon,1+\epsilon]$ by a lot after several epochs. Why does it happen?
- **W4.** Why does the actor's final layer use std 0.01?

## 6. Project — "PPO for a production decision system"
Choose a domain where PPO fits and the env must be engineered by you:
- **Autoscaling** a simulated microservice cluster (queueing model with real request traces, e.g. Azure Functions / Alibaba public traces): action = replicas, reward = −cost − SLA-violation penalty.
- **HVAC control** of a building zone using real weather data (or Sinergym if you want EnergyPlus).
- **Order execution** (split a large order over time against a limit-order-book replay).
Deliver: env with tests, PPO agent with ≥5 seeds, the industry baseline (HPA-style threshold scaler / rule-based thermostat / TWAP), and a robustness test under distribution shift (a traffic spike / heatwave / volatility regime the agent never saw).

## 7. You're done when
- [ ] All tests green (incl. slow) · [ ] E1–E4 · [ ] W1–W4 · [ ] Project beats the industry baseline *and* you can explain when it doesn't
