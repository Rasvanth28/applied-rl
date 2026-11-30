# Module 15 — RL in production: environments, rewards, safety, serving, monitoring

**Time:** 2 weeks (~20 h) · **Prereqs:** Modules 1, 7, 11 · **Setup:** `uv pip install -e ".[prod]"`

> Papers end at the learning curve. Products start there. This module is about everything between
> "the agent learned" and "the agent is running live, safely, and we can prove it helps".

## Learning outcomes
1. Turn an existing software system into an RL environment (simulator, digital twin, or log-replay) with a clear contract.
2. Design rewards and constraints that survive contact with reality; detect reward hacking.
3. Apply safe-RL tools: constrained MDPs (Lagrangian PPO), action masking/shields, conservative rollout.
4. Serve a policy with low latency, log for off-policy evaluation, and roll out with shadow mode and A/B tests.
5. Monitor RL systems: drift, feedback loops, degenerate behaviour; know when to retrain or roll back.

## 1. Lecture notes

### 1.1 The real-world RL checklist (Dulac-Arnold et al., 2021)
Offline training from fixed logs · learning on the real system from limited samples · high-dimensional state & action · **safety constraints** · partial observability & non-stationarity · unspecified / multi-objective rewards · explainability · real-time inference · **system delays** (actions and rewards). Score your project against each.

### 1.2 Environment engineering
- **Contracts:** Gymnasium API, `check_env`, deterministic seeding, versioned env configs. Unit-test the env harder than the agent: most "RL doesn't work" bugs are env bugs.
- **Fidelity ladder:** analytic model → simulator (SUMO, MuJoCo, EnergyPlus, SimPy queues) → log replay → digital twin calibrated on data → real system.
- **Sim-to-real gap:** domain randomisation, system identification, adding latency/noise, residual RL on top of a classical controller.
- **Wrapping software:** RPC/socket bridges, containerised simulators, vectorisation (`gymnasium.vector`, EnvPool), seeding external processes.
- **Action masking:** illegal actions masked in logits — cleaner than penalties (Huang & Ontañón, 2022).

### 1.3 Reward design
Potential-based shaping $F=\gamma\Phi(s')-\Phi(s)$ preserves optimal policies (Ng et al., 1999) — anything else can change them. Specification gaming catalogue (Krakovna et al.). Multi-objective: report the Pareto front, not one weighted sum. Prefer **constraints** for things that must not happen ("p95 latency < 200 ms") over penalties.

### 1.4 Safe RL
CMDP: $\max J_r(\pi)$ s.t. $J_c(\pi)\le d$. Lagrangian PPO: $\lambda\leftarrow[\lambda+\eta(J_c-d)]_+$ (PPO-Lagrangian, Ray et al., 2019 Safety Gym). Shields / safety filters (control-barrier functions) override unsafe actions at runtime. Conservative deployment: start from the incumbent policy, bound the per-update policy change, guardrail metrics with automatic rollback.

### 1.5 Serving & MLOps
Export (TorchScript/ONNX), stateless `act(obs) -> (action, propensity, version)` service, p99 latency budget, batching. **Log everything needed for OPE**: observation, action, propensity, policy version, reward when it arrives, timestamps. Feature store parity between training and serving. Reproducibility: config + code hash + data snapshot + seed for every policy version.

### 1.6 Rollout & monitoring
Offline OPE (Module 11) → **shadow mode** (compute actions, don't execute; compare with incumbent) → **canary/A-B test** with pre-registered metrics and power analysis → ramp. Monitor: state distribution drift, action distribution entropy, reward/constraint metrics, feedback loops (the policy changes the data it later trains on). Plan for **continual/periodic retraining**.

### 1.7 Scale
Ray RLlib for distributed training; Sample Factory / EnvPool for throughput; JAX-based envs (Brax, Gymnax, PureJaxRL) for millions of steps per second on accelerators. Know when you need them (rarely before product-market fit).

## 2. Readings
Required: Dulac-Arnold et al. (2021) *Challenges of real-world RL: definitions, benchmarks and analysis*. Agarwal et al. (2016) *Making Contextual Decisions with Low Technical Debt*. Ng, Harada, Russell (1999) *Policy invariance under reward transformations*. Ray, Achiam, Amodei (2019) *Benchmarking Safe Exploration in Deep RL*. Case studies (read all, critically): Degrave et al. (2022) *Magnetic control of tokamak plasmas* (Nature); Lazic et al. (2018) *Data center cooling using model-predictive control*; Mirhoseini et al. (2021) chip floorplanning + the subsequent controversy; Bellemare et al. (2020) *Loon* balloon navigation; Mandhane et al. (2022) *MuZero for video compression (YouTube)*. Optional: Paduraru et al. (2021) *Challenges of real-world RL* (expanded); Sculley et al. (2015) *Hidden technical debt in ML systems*.

## 3. Problem set (spec-driven)
1. `env_template/`: a cookiecutter-style template for wrapping an external process as a Gymnasium env (socket bridge, seeding, timeouts, `check_env` test, vectorised wrapper). You will reuse it in the capstone.
2. `ppo_lagrangian.py`: extend your PPO with a cost critic and Lagrange multiplier; show constraint satisfaction on a Safety-Gymnasium task (or your own env with a cost signal).
3. `serve/`: FastAPI service serving an ONNX policy: `/act` returns action + propensity + version; structured logs to Parquet; load test with `locust` or `hey` and report p50/p99 latency.
4. `ope_gate.py`: a CI-style "deployment gate" that runs OPE (DR + FQE with bootstrap CI) on fresh logs and fails if the new policy's lower confidence bound is below the incumbent.

## 4. Written questions
- W1. Prove potential-based shaping preserves the optimal policy.
- W2. Your A/B test shows +2% reward with p=0.04, but the policy changes the user population over time. List three ways the A/B result could be wrong.

## 5. Project — "End-to-end RL service"
Take your best previous project (bandit service, autoscaler, HVAC, scheduler, LLM) and make it production-grade: env template, CI with tests, versioned training pipeline, OPE gate, served policy with logging, dashboard (Grafana or a simple Streamlit page) for drift and guardrail metrics, a written runbook ("how to roll back"). This is your portfolio centrepiece.
