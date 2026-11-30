# Module 11 — Offline RL & off-policy evaluation

**Time:** 2 weeks (~18 h) · **Prereqs:** Modules 5, 8 · **Setup:** `uv pip install -e ".[offline]"`

> Most real organisations can't let an untrained agent explore on customers, patients or power
> grids. They *do* have logs. Offline RL learns from logged data; OPE tells you whether the new policy
> is better *before* you deploy it. This module is the most directly useful for applied work.

## Learning outcomes
1. Explain distribution shift / extrapolation error and why naive off-policy RL (DQN/SAC) fails offline.
2. Implement BC, TD3+BC, CQL and IQL; explain the policy-constraint vs value-pessimism families.
3. Implement off-policy evaluation: IS, weighted IS, doubly robust, FQE — and know their bias/variance.
4. Design a safe offline → online deployment pipeline.

## 1. Lecture notes
- **The problem:** Bellman backups query $Q(s',a')$ at actions $a'$ the data never contains. The max picks erroneously high OOD values; with no new data, errors are never corrected → divergence (Fujimoto et al., 2019, BCQ; Kumar et al., 2019).
- **Policy constraints:** keep π close to the behaviour policy β: BCQ, BEAR, **TD3+BC** ($\max_\pi\lambda Q(s,\pi(s))-(\pi(s)-a)^2$ — absurdly simple, strong).
- **Pessimistic values:** **CQL** adds $\alpha\big(\mathbb E_{s}\log\sum_a e^{Q(s,a)}-\mathbb E_{(s,a)\sim\mathcal D}Q(s,a)\big)$: push down OOD Q, push up data Q → lower bound on true value.
- **In-sample learning:** **IQL** never queries OOD actions: expectile regression $L_\tau(Q(s,a)-V(s))$ for V, then advantage-weighted regression for π: $\max\ \mathbb E[e^{\beta(Q-V)}\log\pi(a|s)]$.
- **Sequence-modelling view:** Decision Transformer (condition on return-to-go). Instructive, often matched by tuned BC.
- **OPE:** IS $\hat V=\frac1n\sum_i\prod_t\frac{\pi(a_t|s_t)}{\beta(a_t|s_t)}G_i$ (unbiased, variance exponential in horizon); WIS (biased, consistent, much lower variance); **Doubly Robust** combines a model Q̂ with IS correction; **FQE** — fitted Q evaluation, iterative regression. Benchmarks: Fu et al. (2021) *Benchmarks for Deep OPE*.
- **Deployment pipeline:** logs with propensities (Module 1!) → offline training → OPE with confidence intervals (bootstrap) → shadow mode → small-traffic A/B → offline-to-online fine-tuning (Cal-QL, RLPD).

## 2. Readings
Required: Levine, Kumar, Tucker, Fu (2020) *Offline RL: Tutorial, Review and Perspectives on Open Problems*. Kumar et al. (2020) *CQL*. Kostrikov et al. (2022) *IQL*. Fujimoto & Gu (2021) *TD3+BC*. Optional: Chen et al. (2021) *Decision Transformer*. Ball et al. (2023) *RLPD*. Thomas & Brunskill (2016) *Data-efficient OPE* (DR). Tarasov et al. *CORL* single-file implementations.

## 3. Problem set (spec-driven)
Using Minari datasets (`mujoco/halfcheetah/medium-v0`, `.../medium-replay-v0`, `.../expert-v0` or the D4RL equivalents):
1. `bc.py`, `td3_bc.py`, `iql.py`, `cql.py` — single files. Acceptance: normalised scores within ~10% of CORL's reported numbers on halfcheetah-medium and hopper-medium-replay (3 seeds).
2. **Show the failure:** run your Module 8 SAC offline on the same data; plot Q-estimates vs actual returns as it diverges.
3. `ope.py`: IS, WIS, DR, FQE. Ground truth: roll out 10 target policies of varying quality online. Report Spearman rank correlation and regret@1 of each estimator.

## 4. Written questions
- W1. Show the CQL regulariser yields a pointwise lower bound on $Q^\pi$ for sufficiently large α (sketch the argument in Kumar et al., Thm 3.2).
- W2. Why is the expectile with τ→1 an approximation to $\max_{a\in\text{support}(\beta)}Q(s,a)$?
- W3. Derive the variance of per-trajectory IS for horizon H when each ratio has variance σ².

## 5. Project — "Learn from logs, prove it before shipping"
Take a real logged-decision dataset — e.g. the **Open Bandit Dataset** (ZOZOTOWN, with propensities), the **MIMIC-IV sepsis** treatment setting (requires credentialing; otherwise a public simulator such as the sepsis simulator of Oberst & Sontag), or logs from your Module 1 bandit service. Train offline policies, estimate their value with ≥ 3 OPE methods with bootstrap CIs, and write a **deployment recommendation memo** ("ship / don't ship / need more data") a product or clinical lead could act on.
