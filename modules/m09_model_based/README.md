# Module 9 — Model-based RL & planning: Dyna, MPC, MCTS, AlphaZero, world models

**Time:** 2.5 weeks (~25 h) · **Prereqs:** Modules 2, 5, 7

> Learn a model of the world, then plan in it. The most sample-efficient RL — and the route to
> AlphaGo/AlphaZero/MuZero, Dreamer, and most robotics that actually works on hardware.

## Learning outcomes
1. Implement Dyna-Q and explain when planning with a learned model helps or hurts.
2. Implement CEM-based MPC with a learned probabilistic ensemble dynamics model (PETS).
3. Implement MCTS with UCT, then AlphaZero (policy/value net + PUCT + self-play) for a board game.
4. Explain model exploitation / compounding error and the fixes (ensembles, short rollouts as in MBPO, latent models).
5. Read and explain the Dreamer and MuZero architectures.

## 1. Lecture notes

### 1.1 Why models
Data efficiency: a model turns one real transition into many imagined ones. Planning: reason about consequences at decision time. Transfer: a dynamics model is reusable across reward functions.
**Cost:** compounding error — an h-step rollout with per-step error ε has error growing like $O(h\varepsilon)$ or worse, and the policy will **exploit** model errors (it optimises against the model's mistakes).

### 1.2 Dyna (Sutton, 1990)
Interleave: real step → Q update → model update → n imagined Q updates from the model. The skeleton of MBPO (Janner et al., 2019), which uses short (k=1–5) model rollouts branched from real states to feed SAC.

### 1.3 Model-predictive control
At each step, optimise an action sequence over horizon H in the model, execute only the first action, replan. Optimiser: random shooting or **CEM** (sample, keep elites, refit Gaussian). PETS (Chua et al., 2018): ensemble of probabilistic NNs ⇒ captures epistemic (ensemble disagreement) and aleatoric (predicted variance) uncertainty. MPC is how industrial process control already works — learned models slot straight in.

### 1.4 MCTS and AlphaZero
UCT: selection by $Q(s,a)+c\sqrt{\ln N(s)/N(s,a)}$ (it's UCB1 from Module 1 on every node!). AlphaZero's PUCT: $Q(s,a)+c\,P(s,a)\frac{\sqrt{N(s)}}{1+N(s,a)}$ with prior $P$ from a policy net, leaf value from a value net (no rollouts). Train by self-play: policy target = MCTS visit distribution, value target = game outcome. **MCTS is a policy-improvement operator**; the net distils it — GPI yet again.
MuZero: learn a latent model (representation, dynamics, prediction) trained only to predict reward, value and policy — no pixel reconstruction. Planning without knowing the rules.

### 1.5 World models in latent space
Dreamer (v1–v3): RSSM latent dynamics, actor-critic trained entirely in imagination. DreamerV3 (Hafner et al., 2023/2025) works across domains with fixed hyperparameters (symlog, two-hot, free bits). TD-MPC2: latent model + MPPI planning + learned value, strong on continuous control.

## 2. Readings
- **Required:** S&B Ch. 8. Silver et al. (2017) *AlphaGo Zero*; Silver et al. (2018) *AlphaZero*. Chua et al. (2018) *PETS*. Janner et al. (2019) *MBPO*.
- **Required:** Schrittwieser et al. (2020) *MuZero*. Hafner et al. *DreamerV3*.
- Optional: Moerland et al. (2023) *Model-based RL: A Survey*. Hansen et al. (2024) *TD-MPC2*. Danihelka et al. (2022) *Gumbel MuZero*.

## 3. Problem set (spec-driven)
1. `dyna.py`: Dyna-Q on a gridworld maze (S&B Fig 8.2) and the "shortcut maze" (Fig 8.5) with Dyna-Q+. Reproduce both figures.
2. `pets.py`: ensemble (5) of Gaussian MLPs + CEM-MPC on Pendulum-v1 and `InvertedPendulum-v5`. Acceptance: solve Pendulum (≥ −200) in < 3k real env steps.
3. `alphazero/`: Connect-4 (write the game engine with bitboards, with tests), MCTS + PUCT, ResNet-lite policy/value net, self-play loop, arena evaluation. Acceptance: ≥ 90% win rate vs pure MCTS with 200 rollouts; beat **you**.

## 4. Experiments
E1 Dyna planning steps n ∈ {0, 5, 50}. E2 PETS: ensemble vs single model vs deterministic — plot model error vs rollout horizon. E3 AlphaZero: Elo vs training time; MCTS simulations at test time vs strength.

## 5. Written questions
- **W1.** Show PUCT reduces to UCB-like exploration when the prior is uniform.
- **W2.** Why does MBPO use *short* rollouts branched from real states? Formalise the trade-off (Janner et al., Thm 4.2).
- **W3.** MuZero's model isn't trained to reconstruct observations. What can it then not be used for?

## 6. Project — "Planning agent in a real product"
Build an AlphaZero-style or MPC agent for a problem with a **known simulator**: (a) a puzzle/board game you deploy as a web app where people can play it (FastAPI + simple frontend; ONNX in-browser for bonus), (b) **job-shop scheduling** on a real benchmark (Taillard instances) with MCTS + learned value, compared to OR-Tools, (c) MPC for battery charge/discharge against real price data with a learned demand model. Ship it: something other people can use.
