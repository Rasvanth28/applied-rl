# Applied Reinforcement Learning — from Bellman to production

![autograder](../../actions/workflows/autograder.yml/badge.svg) · **[My progress →](PROGRESS.md)** · [Lab journal](journal/)

A graduate-level, implementation-first RL course. It's modelled on MIT 6.7920 (*Reinforcement Learning:
Foundations & Methods*), Berkeley CS285, Stanford CS234 and the Sutton & Barto / Silver lineage.
It is built for one goal: **being able to build, invent, deploy and research RL systems that run live.**

Every module has lecture notes with derivations, an **autograded problem set** in which you implement the
algorithms from scratch, experiments that reproduce classic results, proof-style written questions,
and an **applied project** aimed at a real system.

---

## How to work
```bash
cd ~/Documents/RL
source .venv/bin/activate                  # Python 3.12 + torch + gymnasium (already installed)
python modules/m00_toolkit/check_setup.py

# for each module:
open modules/m01_bandits/README.md         # 1. read the notes + required readings
$EDITOR modules/m01_bandits/exercises.py   # 2. replace every NotImplementedError
pytest modules/m01_bandits -v              # 3. autograder (fast unit tests)
pytest modules/m05_dqn -m slow -v          #    end-to-end training tests (Modules 5–7)
python modules/m01_bandits/exercises.py    # 4. experiments -> figures/
                                           # 5. written questions + experiment notes -> journal/mXX.md
                                           # 6. project
```
- `solutions/` holds verified reference implementations. `RL_SOLUTIONS=1 pytest modules/...` checks the
  autograder against them. **Rule:** only look after 45 minutes of honest struggle, and write down in your
  journal what you missed.
- `rlcore/` is deliberately tiny (seeding, plotting with CIs, CSV logging). All the RL is yours.
- **The scaffolding fades as you go.** Modules 1–7 give you stubs and tests. From Module 8 on you get a spec
  and acceptance criteria and you start from an empty file, the way research code is actually written.

## Syllabus (~36 weeks at 10–15 h/week; ~32 if you already have the math)

| # | Module | Weeks | You implement | Project (toward live systems) |
|---|---|---|---|---|
| **I** | **Foundations** | | | |
| 0 | [Prerequisites on-ramp](modules/m00_toolkit/README.md) | 4 | 26 exercises: NumPy, probability by simulation, linear algebra, your own autograd engine, PyTorch, a hand-written CartPole controller | — |
| 1 | [Bandits](modules/m01_bandits/README.md) | 1 | ε-greedy, UCB1, Thompson, gradient bandit, LinUCB | Contextual-bandit recommender **microservice** with propensity logging |
| 2 | [MDPs & dynamic programming](modules/m02_mdp_dp/README.md) | 1 | policy eval (iterative/exact), PI, VI, contraction | Exact DP for inventory / EV charging + model-misspecification study |
| 3 | [MC, TD, SARSA, Q-learning](modules/m03_td/README.md) | 1.5 | MC, TD(0), TD(λ), SARSA, Expected SARSA, Q, Double Q | **Your own Gymnasium env** (elevator / traffic / …) |
| 4 | [Function approximation](modules/m04_function_approx/README.md) | 1 | tile coding, linear SARSA, Baird divergence | RL vs PID on a real thermal/motor model |
| **II** | **Deep RL core** | | | |
| 5 | [DQN family](modules/m05_dqn/README.md) | 1.5 | replay, target nets, Double, Dueling, full loop | Scale your env; **export & benchmark** the policy |
| 6 | [Policy gradients](modules/m06_policy_gradient/README.md) | 1.5 | REINFORCE, baselines, Gaussian policies, GAE | Optimise a black-box software system (encoder/compiler/DB knobs) |
| 7 | [Trust regions & PPO](modules/m07_ppo/README.md) | 2 | PPO with vector envs, diagnostics, truncation bootstrap | Autoscaler / HVAC / order execution vs the industry baseline |
| 8 | [Continuous control: DDPG, TD3, SAC](modules/m08_continuous_control/README.md) | 2 | TD3, SAC from blank files | Domain-randomised, ONNX-served 100 Hz controller |
| **III** | **Frontiers** | | | |
| 9 | [Model-based RL & planning](modules/m09_model_based/README.md) | 2.5 | Dyna, PETS + CEM-MPC, **AlphaZero** | Deployed planning agent (game app / scheduler / battery MPC) |
| 10 | [Exploration](modules/m10_exploration/README.md) | 1 | Bootstrapped DQN, RND on your PPO | Curiosity-driven automated software testing |
| 11 | [Offline RL & OPE](modules/m11_offline_rl/README.md) | 2 | BC, TD3+BC, IQL, CQL, IS/WIS/DR/FQE | Learn from real logs + a ship/don't-ship memo |
| 12 | [Imitation & inverse RL](modules/m12_imitation/README.md) | 1.5 | BC, DAgger, GAIL, multimodal policies | Learn a skill from your own demonstrations |
| 13 | [Multi-agent & self-play](modules/m13_multi_agent/README.md) | 1.5 | CFR, self-play PPO, MAPPO | Fleet dispatch / SUMO traffic network / auctions |
| 14 | [RL for LLMs](modules/m14_rl_for_llms/README.md) | 2.5 | reward model, DPO, **GRPO with verifiable rewards** | Post-train a small model for a checkable task and serve it |
| **IV** | **Shipping & research** | | | |
| 15 | [RL in production](modules/m15_rl_in_production/README.md) | 2 | env template, PPO-Lagrangian, policy server, OPE gate | Production-grade end-to-end RL service |
| 16 | [Research methods](modules/m16_research_methods/README.md) | 1 | rliable analysis, paper reproduction | Capstone proposal |
| ★ | [**Capstone**](capstone/README.md) | 6–8 | your research | **Applied research, shipped live** |

**Applied fast track (~20 weeks):** 0 → 7, 8, 11, 15, 16, capstone. Come back for 9, 10, 12–14 when your capstone needs them.

### Dependency map
```
M0 ─ M1 ─ M2 ─ M3 ─ M4 ─ M5 ─┬─ M8 ─┬─ M11 ─ M12
                 └─── M6 ─ M7 ┤      └─ M9
                              ├─ M10, M13
                              └─ M14
M1 + M7 + M11 ─ M15 ─ M16 ─ Capstone
```

## Recurring threads (watch them appear again and again)
- **NewEstimate ← Old + α(Target − Old):** bandits → TD → DQN loss → critics.
- **Generalised policy iteration:** DP → SARSA/Q → actor–critic → PPO → AlphaZero (MCTS as improvement operator).
- **Baselines and variance reduction:** gradient bandit → REINFORCE → GAE → GRPO group baselines.
- **The deadly triad and how each method handles it:** M4 → DQN → SAC → offline RL.
- **KL / entropy regularisation:** trust regions → SAC → max-ent IRL → RLHF/DPO.
- **Propensity logging → OPE → safe deployment:** M1 → M11 → M15 → capstone.

## Core texts (all free or standard)
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed. (free PDF) — the spine of Part I.
- Agarwal, Jiang, Kakade, Sun, *RL: Theory and Algorithms* — theory backbone.
- Lattimore & Szepesvári, *Bandit Algorithms* — Module 1 and exploration.
- Lectures: MIT 6.7920 (Wu), Berkeley CS285 (Levine), Stanford CS234 (Brunskill), DeepMind × UCL (Silver; van Hasselt et al. 2021).
- Practice: OpenAI *Spinning Up*, CleanRL (read *after* you write your own), CORL, Albrecht et al. *MARL* book, Lambert *RLHF Book*.

## Progress tracker
| Module | Tests | Experiments | Written | Project |
|---|---|---|---|---|
| 0 | ☐ | — | ☐ | — |
| 1 | ☐ | ☐ | ☐ | ☐ |
| 2 | ☐ | ☐ | ☐ | ☐ |
| 3 | ☐ | ☐ | ☐ | ☐ |
| 4 | ☐ | ☐ | ☐ | ☐ |
| 5 | ☐ | ☐ | ☐ | ☐ |
| 6 | ☐ | ☐ | ☐ | ☐ |
| 7 | ☐ | ☐ | ☐ | ☐ |
| 8–16 | spec | ☐ | ☐ | ☐ |
| Capstone | | | | ☐ live |

## Repository layout
```
README.md              ← you are here
pyproject.toml         deps; optional extras per module: uv pip install -e ".[mujoco]" etc.
rlcore/                tiny shared utils (seed, plot with CIs, CSV logger, exercise loader)
modules/mXX_*/         README.md (notes) · exercises.py (stubs) · test_exercises.py (autograder)
solutions/             reference solutions for M1–M7 (verified to pass every test)
journal/               your lab notebook (TEMPLATE.md)
capstone/              capstone guide, proposal template, idea bank, rubric
```
