# Capstone — Applied RL research, shipped live

**Time:** 6–8 weeks · **Prereqs:** Modules 0–16 (at least 0–8, 11, 15, 16)

The capstone is a research project whose final artifact is a **running system with users or real data**,
plus a write-up with the rigour of a workshop paper. You are graded (by yourself, and ideally by a
mentor or peer) on both.

## Milestones
| Week | Milestone | Artifact |
|---|---|---|
| 1 | **Proposal** | 1-page: problem, users/stakeholders, why heuristics/existing RL fail, hypothesis, metrics, deployment target, risks (template below) |
| 2 | **Environment & baselines** | Env (simulator / log replay / digital twin) passing `check_env`, tests, the incumbent heuristic, a random policy, and a strong classical baseline (PID / MPC / OR solver / tuned rules) |
| 3–4 | **Method** | Your RL approach, ≥5 seeds, IQM + CIs, ablations. Honest negative results welcome |
| 5 | **Robustness & safety** | Distribution-shift tests, constraint satisfaction, failure analysis, OPE if logs exist |
| 6 | **Ship** | Served policy, logging, monitoring, shadow-mode or real users; a demo anyone can try |
| 7–8 | **Write-up & release** | 6–8 page report (workshop format), open-source repo with README + reproducible scripts, 3-min demo video |

## Proposal template
```
Title:
Problem (who has it, how it's solved today, what it costs):
Why sequential decision-making (why not supervised learning / a one-shot optimiser?):
MDP sketch (state, action, reward, constraints, horizon, data available):
Hypothesis (falsifiable):
Baselines:
Metrics (primary, guardrails):
Deployment target (who/what will run it, how you'll know it works live):
Risks & mitigations (sim-to-real, safety, data access):
```

## Idea bank (each has been a real paper and/or product direction)
- **Systems:** autoscaling / job scheduling on public cluster traces (Google Borg, Alibaba); adaptive bitrate streaming (Pensieve-style) on real network traces; congestion control; database knob tuning / query optimisation; compiler optimisation with RL (code size via LLVM pass ordering).
- **Energy & climate:** home battery + solar arbitrage on real prices; HVAC with EnergyPlus/Sinergym; EV fleet charging; demand response.
- **Operations:** inventory with real retail demand; dynamic pricing with a demand model; warehouse picking routes; job-shop scheduling vs OR-Tools.
- **Product:** contextual-bandit recommender with OPE-gated deployment; notification timing; adaptive tutoring (choose next exercise — you could deploy it on *this course*!).
- **Robotics:** sim-to-real policy on a low-cost arm (SO-100/LeRobot) or a Pi-based balance bot; BC → RL fine-tuning.
- **LLMs:** RLVR for a checkable domain (SQL, unit-tested code, structured extraction); tool-use agents with execution-based rewards.
- **Health (careful, simulation-first):** dosing policies in validated simulators (e.g. the FDA-accepted UVA/Padova T1D simulator via `simglucose`), always with OPE and clinical-safety constraints.

## Self-assessment rubric (each 1–5)
Problem significance · Baseline strength (would a practitioner accept them?) · Experimental rigour (seeds, CIs, ablations, held-out conditions) · Robustness & safety analysis · Engineering quality (tests, reproducibility) · **Liveness** (is it actually running for someone?) · Clarity of write-up.
A 5 in liveness with a 3 in novelty beats the reverse — for *your* goals.
