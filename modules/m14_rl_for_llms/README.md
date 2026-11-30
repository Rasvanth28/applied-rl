# Module 14 — RL for language models: RLHF, DPO, GRPO & verifiable rewards

**Time:** 2.5 weeks (~25 h) · **Prereqs:** Modules 6–7, 12; transformers basics · **Setup:** `uv pip install -e ".[llm]"`

> The highest-impact application of RL right now. The ChatGPT/Claude-style post-training stack and
> the "reasoning" models trained with RL on verifiable rewards are, at heart, the PPO and policy
> gradients you already wrote, with tokens as actions.

## Learning outcomes
1. Cast text generation as an MDP (token-level vs sequence-level, bandit view) and explain the KL-regularised objective.
2. Train a Bradley–Terry reward model from preferences; understand reward hacking / overoptimisation.
3. Implement PPO-RLHF (policy, reference, reward, value), DPO (derive it), and GRPO (critic-free, group baselines).
4. Run RL with verifiable rewards (math/code checkers) on a small model on your own hardware, and evaluate it honestly.

## 1. Lecture notes
- **Objective:** $\max_\pi\mathbb E_{x,\ y\sim\pi(\cdot|x)}[r(x,y)]-\beta\,\mathrm{KL}(\pi(\cdot|x)\|\pi_{\text{ref}}(\cdot|x))$. The KL keeps the model fluent and limits reward hacking. Optimal solution: $\pi^*(y|x)\propto\pi_{\text{ref}}(y|x)e^{r(x,y)/\beta}$ — the same form as max-entropy RL (Module 8) and MaxEnt IRL (Module 12).
- **Reward model:** Bradley–Terry $P(y_w\succ y_l)=\sigma(r(x,y_w)-r(x,y_l))$, a classifier head on the LM. Overoptimisation: true quality rises then falls as proxy reward climbs (Gao et al., 2023 scaling laws).
- **PPO-RLHF (InstructGPT):** per-token reward = −β·log-ratio, plus RM score at the final token; GAE over tokens; value head. Four models in memory — expensive.
- **DPO** (Rafailov et al., 2023): invert the optimal-policy formula, $r=\beta\log\frac{\pi^*}{\pi_{\text{ref}}}+\beta\log Z$, plug into Bradley–Terry, Z cancels ⇒ a supervised loss on preference pairs: $-\log\sigma\big(\beta\log\frac{\pi(y_w)}{\pi_{\text{ref}}(y_w)}-\beta\log\frac{\pi(y_l)}{\pi_{\text{ref}}(y_l)}\big)$. Offline; no sampling, no RM.
- **GRPO** (DeepSeekMath, DeepSeek-R1): sample G completions per prompt, advantage = (r − mean)/std **within the group** (a baseline from Module 1 & 6!), PPO-clip ratio, KL to reference; no critic. Variants fix its biases: Dr. GRPO (length/std normalisation), DAPO (clip-higher, dynamic sampling, token-level loss), RLOO (leave-one-out baseline).
- **RL with verifiable rewards (RLVR):** reward = 1 if the answer checks out (unit tests pass, the math answer matches). No reward model to hack — but format hacking, length blow-up, and evaluation contamination still bite.
- **Evaluation:** pass@k, held-out benchmarks, win-rate judged by humans/LLM judges (and their biases), *always* compare against the SFT baseline at equal compute.

## 2. Readings
Required: Ouyang et al. (2022) *InstructGPT*. Rafailov et al. (2023) *DPO*. Shao et al. (2024) *DeepSeekMath* (GRPO section). DeepSeek-AI (2025) *DeepSeek-R1*. Lambert, *RLHF Book* (free online). Optional: Stiennon et al. (2020) *Learning to summarize from human feedback*. Gao et al. (2023) *Scaling Laws for Reward Model Overoptimization*. Ahmadian et al. (2024) *Back to Basics: REINFORCE-style optimisation for RLHF (RLOO)*. Yu et al. (2025) *DAPO*. Liu et al. (2025) *Understanding R1-Zero-like training (Dr. GRPO)*.

## 3. Problem set (spec-driven; runs on an M3 with a 0.1–0.5B model)
Write these **from scratch in PyTorch** (use `transformers` only to load models/tokenisers — not TRL; reading TRL afterwards is encouraged):
1. `token_mdp.py`: given a model, compute per-token log-probs of a completion and the sequence-level KL to a reference (both the k1 and k3 estimators). Test against brute force on a tiny vocab.
2. `reward_model.py`: Bradley–Terry RM on a preference dataset (e.g. a small slice of `Anthropic/hh-rlhf` or UltraFeedback). Report held-out pairwise accuracy.
3. `dpo.py`: Acceptance: implicit-reward accuracy on held-out pairs > RM baseline − 5 pts; show the effect of β.
4. `grpo.py`: **RLVR on arithmetic / GSM8K-style problems** with a 0.5B instruct model (e.g. Qwen2.5-0.5B-Instruct), LoRA optional. Reward = exact-match answer + format. Acceptance: statistically significant accuracy gain over the base model on a held-out set of ≥ 500 problems (report CI), with response length and KL tracked.
5. Reward hacking lab: give GRPO a flawed reward (e.g. reward contains "answer is"); document the hack.

## 4. Written questions
- W1. Derive the optimal policy of the KL-regularised objective and the DPO loss.
- W2. Show the group-mean baseline in GRPO is (nearly) unbiased; what changes when you divide by the group std?
- W3. Why is sequence-level KL estimated with per-token log-ratios, and when does the k1 estimator go negative?

## 5. Project — "Post-train a small model for a real task, and ship it"
Pick a narrow, checkable task you care about: SQL generation verified by executing against a database, a code fixer verified by unit tests, structured extraction verified against a schema, or tool-use for an API. SFT → GRPO/DPO. Serve it (FastAPI or a llama.cpp/MLX export) behind a simple UI, and publish an eval card: base vs SFT vs RL, with failure analysis.
