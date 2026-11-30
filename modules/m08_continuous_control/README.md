# Module 8 — Continuous control: DDPG, TD3, SAC

**Time:** 2 weeks (~20 h) · **Prereqs:** Modules 5–7 · **Setup:** `uv pip install -e ".[mujoco]"`

> Robots, vehicles, process plants, power electronics: real actuators are continuous.
> SAC is the workhorse off-policy algorithm for them, and the maximum-entropy view behind it
> reappears in imitation learning, offline RL and LLM fine-tuning.

**From here on, scaffolding fades.** There is no `exercises.py`: you write each algorithm from an
empty file, against the spec and acceptance tests below. That's how real research code gets written.

## Learning outcomes
1. Derive the deterministic policy gradient and explain why DDPG needs off-policy exploration noise.
2. Identify the three failure modes TD3 fixes (overestimation, target variance, actor-critic coupling).
3. Derive soft (max-entropy) Bellman equations and SAC's actor loss with the reparameterisation trick.
4. Implement the tanh-squashed Gaussian log-prob correction correctly.
5. Tune automatic temperature α against a target entropy.

---

## 1. Lecture notes

### 1.1 DDPG
For a deterministic policy $\mu_\theta$: $\nabla_\theta J=\mathbb E_{s\sim\mathcal D}\big[\nabla_a Q(s,a)|_{a=\mu(s)}\nabla_\theta\mu_\theta(s)\big]$ (Silver et al., 2014). It's "DQN for continuous actions": the actor approximates $\arg\max_a Q$. Exploration = add Gaussian noise. Brittle.

### 1.2 TD3 (Fujimoto et al., 2018)
1. **Clipped double Q**: two critics, target uses $\min(Q_1',Q_2')$ — fights overestimation.
2. **Target policy smoothing**: $a'=\mu'(s')+\mathrm{clip}(\epsilon,-c,c)$ — Q shouldn't have sharp peaks.
3. **Delayed actor updates** (every 2 critic steps) — let the critic settle before the actor exploits it.

### 1.3 Maximum-entropy RL & SAC (Haarnoja et al., 2018)
Objective $J=\sum_t\mathbb E[r_t+\alpha\mathcal H(\pi(\cdot|s_t))]$. Soft Bellman backup:
$Q(s,a)=r+\gamma\mathbb E_{s'}\big[\min_{i}Q_i'(s',a')-\alpha\log\pi(a'|s')\big]$, $a'\sim\pi(\cdot|s')$.
Actor: minimise $\mathbb E_{s,\ \xi}\big[\alpha\log\pi(\tilde a|s)-\min_iQ_i(s,\tilde a)\big]$, $\tilde a=\tanh(\mu+\sigma\odot\xi)$ — **reparameterised**, so gradients flow through Q into the policy (lower variance than likelihood-ratio).
**Tanh correction:** $\log\pi(a|s)=\log\mathcal N(u;\mu,\sigma)-\sum_i\log(1-\tanh^2u_i)$; use the stable form $2(\log2-u-\mathrm{softplus}(-2u))$.
**Auto-α:** minimise $\mathbb E[-\alpha(\log\pi(a|s)+\bar{\mathcal H})]$ with $\bar{\mathcal H}=-\dim(\mathcal A)$.

### 1.4 Practical notes
Action rescaling to env bounds; `learning_starts` with uniform random actions; UTD (update-to-data) ratio and why high UTD needs resets/LayerNorm (REDQ, DroQ, BRO, SimBa, CrossQ); observation normalisation; MuJoCo tasks: Hopper (falls), HalfCheetah (no termination — tests pure locomotion), Ant, Humanoid (hard).

---

## 2. Readings
- **Required:** Silver et al. (2014) *DPG*. Lillicrap et al. (2016) *DDPG*. Fujimoto et al. (2018) *TD3*. Haarnoja et al. (2018) *SAC* + *SAC: Algorithms and Applications*.
- **Required:** Spinning Up docs for DDPG/TD3/SAC. CleanRL `sac_continuous_action.py`, `td3_continuous_action.py`.
- Optional: Chen et al. (2021) *REDQ*. Bhatt et al. (2024) *CrossQ*. Nauman et al. (2024) *BRO*.

## 3. Problem set (spec-driven)
Create `modules/m08_continuous_control/sac.py` and `td3.py` (single file each, ≤ 350 lines) and `test_sac.py`. Required unit tests (you write them — test-writing is part of the grade):
1. `squashed_gaussian_logprob(mu, log_std, u)` matches a Monte-Carlo estimate through `torch.distributions.TransformedDistribution` to 1e-4.
2. Soft target: with α=0, the target reduces to the TD3 clipped-double-Q target.
3. The actor loss gradient is non-zero w.r.t. policy params and zero w.r.t. critic params (critics frozen for the actor step).
4. Auto-α increases when policy entropy < target and decreases otherwise.

**Acceptance (5 seeds, report mean ± 95% CI):** Pendulum-v1 ≥ −200 within 20k steps (both). HalfCheetah-v5 ≥ 5000 (SAC) within 300k steps. Hopper-v5 ≥ 2500 (TD3 or SAC).

## 4. Experiments
E1 SAC vs TD3 vs your PPO (Module 7 + Gaussian head) on HalfCheetah: sample efficiency vs wall-clock. E2 fixed α ∈ {0, 0.05, 0.2} vs auto-α. E3 UTD ∈ {1, 4, 16} with and without LayerNorm in the critic.

## 5. Written questions
- **W1.** Derive the DPG from the stochastic PG in the limit σ→0 (sketch).
- **W2.** Derive the tanh log-det-Jacobian correction and its numerically stable form.
- **W3.** Show that the soft-optimal policy is $\pi^*(a|s)\propto\exp(Q^*_{\text{soft}}(s,a)/\alpha)$.

## 6. Project — "Sim-to-real-ready controller"
Pick a robot in MuJoCo (`gymnasium` envs or **MuJoCo Menagerie** models). Train SAC with **domain randomisation** (mass ±30%, friction ±50%, actuator delay 0–40 ms, observation noise). Evaluate on a held-out set of perturbed physics. Export policy to ONNX, run it in a 100 Hz control loop in a separate process reading observations over a socket — the exact deployment shape of a real robot controller. Bonus: a $100 robot arm (e.g. SO-100 with LeRobot) or a Raspberry Pi balance bot.
