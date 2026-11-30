# Module 5 — Deep Q-Networks

**Time:** 1.5 weeks (~15 h) · **Prereqs:** Modules 3–4, PyTorch · **Code:** `exercises.py`

> DQN (Mnih et al., 2015) is where deep RL started working. Learn it by building every piece,
> then by breaking each piece on purpose and watching what fails.

## Learning outcomes
1. Explain each DQN ingredient as a fix for a specific instability (correlated samples, moving targets, overestimation, scale).
2. Implement replay, target networks (hard & Polyak), Double DQN, Dueling heads, Huber loss, grad clipping.
3. Run a multi-seed experiment and report it honestly (mean, CI, number of seeds).
4. Debug deep RL: know which plots to look at when "it doesn't learn".

---

## 1. Lecture notes

### 1.1 Fitted Q-iteration → DQN
Q-learning with a network $Q_\theta$ minimises $\mathbb E_{(s,a,r,s')\sim\mathcal D}\big[\ell\big(y - Q_\theta(s,a)\big)\big]$, $y=r+\gamma(1-d)\max_{a'}Q_{\bar\theta}(s',a')$.
Three problems and their fixes:
| Problem | Fix | Why it works |
|---|---|---|
| Consecutive samples are correlated; SGD assumes i.i.d. | **Experience replay** | breaks correlation, reuses data (sample efficiency) |
| Target moves with every update (chasing your own tail) | **Target network** $\bar\theta$ (hard copy every C steps, or Polyak $\tau$) | makes each phase approx. supervised regression |
| Reward scale / outlier TD errors explode gradients | **Huber loss**, reward clipping, grad-norm clipping | bounded gradients |

DQN is off-policy + bootstrapping + function approximation — the full deadly triad. It works *in practice* because the target network and replay keep it "close enough" to the stable regime. Not guaranteed.

### 1.2 Overestimation & Double DQN
Max over noisy $Q$ is biased upward (Module 3). Double DQN: $y=r+\gamma Q_{\bar\theta}(s',\arg\max_{a'}Q_\theta(s',a'))$ — one line of code, big gains on Atari.

### 1.3 Dueling architecture
$Q(s,a)=V(s)+A(s,a)-\frac1{|\mathcal A|}\sum_{a'}A(s,a')$. Learns state value without needing every action tried; helps when many actions are irrelevant in many states.

### 1.4 The Rainbow ingredients (know them, implement two)
Double, Dueling, **Prioritized replay** (sample ∝ |δ|^α, correct with importance weights), **n-step returns**, **Distributional RL** (C51/QR-DQN: learn the return *distribution*), **Noisy nets** (parametric exploration). Hessel et al. (2018) ablate each. Modern descendants: **BBF / SR-SPR** (data-efficient Atari), **PQN** (2024: parallel Q-learning without replay or targets, using LayerNorm).

### 1.5 How to debug deep RL (the most valuable section in this course)
1. **Start where it must work:** CartPole before your env. Your env with a trivial reward before the real one.
2. **Log everything:** episode return, TD loss, mean Q, max Q, ε, grad norm, buffer size, steps/sec.
3. **Q-values should be ≈ discounted return.** For CartPole with γ=0.99, Q→~100 (≈1/(1−γ) for long episodes). Q exploding to 10⁶ ⇒ divergence; Q stuck at 0 ⇒ not learning.
4. **Seeds:** never trust one run. 5 minimum, report CIs (Henderson et al., 2018; Agarwal et al., 2021 *rliable*).
5. **Overfit a tiny problem:** can your network fit fixed targets on 100 transitions? If not, it's a supervised bug.
6. **Common silent bugs:** `done=term or trunc` in targets; forgetting `.detach()`/`no_grad` on targets; `gather` on wrong dim; broadcasting (B,) with (B,1) → (B,B)!; observation dtype float64; not resetting after termination.

---

## 2. Readings
- **Required:** Mnih et al. (2015) *Human-level control through deep RL* (Nature). van Hasselt et al. (2016) *Double DQN*. Wang et al. (2016) *Dueling*.
- **Required:** Hessel et al. (2018) *Rainbow*. Henderson et al. (2018) *Deep RL that Matters*.
- **Code reading:** CleanRL `dqn.py` (single file, ~200 lines). Compare line by line with yours *after* you finish.
- Optional: Schaul et al. (2016) *Prioritized Experience Replay*. Bellemare et al. (2017) *C51*. Agarwal et al. (2021) *Deep RL at the Edge of the Statistical Precipice*.

## 3. Problem set
```bash
pytest modules/m05_dqn -v          # 9 unit tests, < 2 s
pytest modules/m05_dqn -m slow -v  # trains DQN on CartPole; must reach ≥ 400 greedy return
```
P1 replay buffer · P2 Q / Dueling nets · P3 schedule, targets, Double targets, Huber loss, Polyak · P4 the full `train_dqn` loop.

## 4. Experiments
E1 DQN vs Double vs Dueling (given) · **E2** learning-rate sensitivity across seeds · **E3** overestimation plot · **E4** the truncation bug, on purpose · **E5** stretch: n-step + PER, then MinAtar.

## 5. Written questions
- **W1.** Why is the replay buffer only valid for *off-policy* algorithms? What would go wrong using it with SARSA's target?
- **W2.** Show that with a hard target update every C steps, each inner phase is a supervised regression problem. What is being regressed?
- **W3.** Why is $Q=V+A$ (without the mean subtraction) unidentifiable?
- **W4.** Write the importance-sampling correction in PER and explain why it's annealed to 1.

## 6. Project — "DQN on your own env"
Return to your Module 3 env and **scale it up** so tables fail (e.g. 20-floor elevator with 4 cars, or a 4-way intersection with continuous queue lengths). Solve with your DQN. Then **package the trained policy**: export to TorchScript/ONNX, write a `Policy.act(obs) -> action` class with no training dependencies, and benchmark inference latency (target: < 1 ms on CPU). That's the artifact an engineering team can actually integrate.

## 7. You're done when
- [ ] All tests green (incl. slow) · [ ] E1–E4 with ≥5 seeds and CIs · [ ] W1–W4 · [ ] Exported, benchmarked policy
