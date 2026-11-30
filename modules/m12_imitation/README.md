# Module 12 — Imitation & inverse RL

**Time:** 1.5 weeks (~14 h) · **Prereqs:** Modules 6–8, 11

> Often you can't write the reward, but you can show what good behaviour looks like. This is how
> self-driving stacks, robot foundation models (RT-2, π0, ACT, Diffusion Policy) and LLM SFT actually start.

## Learning outcomes
1. Quantify compounding error in behaviour cloning ($O(\epsilon T^2)$) and how DAgger fixes it ($O(\epsilon T)$).
2. Implement BC (MLP, then a diffusion or action-chunking policy), DAgger, and GAIL.
3. Derive max-entropy IRL and its connection to GAIL (occupancy-measure matching) and to the RLHF reward model.

## 1. Lecture notes
- **BC** = supervised learning on (s, a). Covariate shift: errors take you to states the expert never visited. Ross & Bagnell: cost $\le T\epsilon$ per step compounding to $O(T^2\epsilon)$.
- **DAgger:** roll out the learner, have the expert label the states visited, aggregate, retrain ⇒ $O(T\epsilon)$. Needs an interactive expert (a human, a planner, a privileged "teacher" policy — the teacher–student trick used in legged locomotion).
- **Modern BC:** multimodality kills MSE regression (averaging two ways around an obstacle = crash). Fixes: mixture/categorical heads, **Diffusion Policy** (Chi et al., 2023), **action chunking** (ACT, Zhao et al., 2023), VLA models (RT-2, OpenVLA, π0).
- **IRL:** find r such that the expert is optimal. Ill-posed (r=0). MaxEnt IRL (Ziebart 2008): $p(\tau)\propto e^{r(\tau)}$; gradient = expert feature counts − learner feature counts.
- **GAIL** (Ho & Ermon 2016): IRL ∘ RL = occupancy-measure matching via a discriminator $D(s,a)$; policy reward $-\log(1-D)$. AIRL recovers rewards that transfer across dynamics.
- **Link to RLHF:** the Bradley–Terry reward model in Module 14 is IRL from *preferences* instead of demonstrations.

## 2. Readings
Required: Ross, Gordon, Bagnell (2011) *DAgger*. Ho & Ermon (2016) *GAIL*. Ziebart et al. (2008) *MaxEnt IRL*. Chi et al. (2023) *Diffusion Policy*. Optional: Zhao et al. (2023) *ACT/ALOHA*. Fu et al. (2018) *AIRL*. Black et al. (2024) *π0*.

## 3. Problem set (spec-driven)
1. Expert: your best SAC/PPO policy on Hopper or LunarLanderContinuous. Collect 1, 5, 25 expert trajectories.
2. `bc.py` and `dagger.py`: plot return vs #expert trajectories / #expert queries. Show the compounding-error gap.
3. `gail.py` built on **your** PPO. Acceptance: ≥ 80% of expert return with 5 trajectories.
4. Multimodal task: a 2D point-mass that must go around an obstacle (left or right, 50/50 in the demos). Show MSE-BC crashes; a mixture-density or diffusion head doesn't.

## 4. Written questions
- W1. Prove the $O(T^2\epsilon)$ BC bound.
- W2. Show GAIL's objective minimises the Jensen–Shannon divergence between occupancy measures.

## 5. Project — "Learn a skill from human demos"
Record your own demonstrations: teleoperate a sim robot with keyboard/gamepad (MuJoCo or PyBullet), **or** record yourself playing a small game, **or** collect UI-interaction traces for a repetitive desktop task. Train a diffusion/ACT policy, then fine-tune with RL (BC → RL is the modern robotics recipe). Deliver a video and success rate over 50 trials.
