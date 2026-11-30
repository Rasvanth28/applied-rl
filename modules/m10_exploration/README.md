# Module 10 — Exploration in deep RL

**Time:** 1 week (~10 h) · **Prereqs:** Modules 1, 5, 7

> ε-greedy explores by dithering. Hard problems (sparse rewards, long horizons, deceptive local
> optima) need directed exploration. This is also where intrinsic motivation and open-endedness research live.

## Learning outcomes
1. Connect deep exploration methods to bandit principles: optimism (counts/bonuses), posterior sampling (ensembles/bootstrapped DQN), information gain.
2. Implement count-based bonuses (with hashing), RND and ICM, and integrate them with PPO (two value heads).
3. Explain the "noisy-TV problem" and which methods suffer from it.

## 1. Lecture notes
- **Why dithering fails:** a chain MDP of length N needs $O(2^N)$ episodes with ε-greedy but $O(N)$ with optimism.
- **Count-based:** bonus $\beta/\sqrt{N(s)}$ (MBIE-EB). In big spaces: pseudo-counts from density models (Bellemare 2016), SimHash counts (Tang 2017).
- **Prediction-error curiosity:** ICM (Pathak 2017) — forward-model error in an inverse-dynamics feature space (ignores what the agent can't control). **RND** (Burda 2018) — error predicting a fixed random network's output; immune to stochastic dynamics since the target is deterministic. Solved Montezuma's Revenge first level reliably.
- **Posterior-sampling style:** Bootstrapped DQN (Osband 2016) — K heads, sample one per episode ⇒ temporally consistent "deep" exploration. Randomised prior functions.
- **Go-Explore** (Ecoffet 2021): remember promising states, return to them, then explore. Separation of "return" and "explore".
- **Practical:** intrinsic rewards are non-stationary → separate value heads for extrinsic/intrinsic, non-episodic intrinsic returns, normalise intrinsic rewards by running std.

## 2. Readings
Required: Osband et al. (2016) *Bootstrapped DQN*. Burda et al. (2019) *Exploration by Random Network Distillation*. Pathak et al. (2017) *Curiosity-driven Exploration (ICM)*. Optional: Ecoffet et al. (2021) *Go-Explore* (Nature). Ladosz et al. (2022) survey. Lattimore & Szepesvári ch. 36 (Thompson sampling theory).

## 3. Problem set (spec-driven)
1. `chain.py`: N-chain MDP env; show ε-greedy DQN fails for N ≥ 20 while Bootstrapped DQN (K=10) succeeds. Plot episodes-to-solve vs N.
2. `ppo_rnd.py`: extend **your** Module 7 PPO with RND (two value heads, intrinsic γ=0.99 non-episodic). Acceptance: on `MiniGrid-DoorKey-8x8` (install `minigrid`) or MinAtar, reaches > 0.9 success where plain PPO stays < 0.2 at equal steps (5 seeds).
3. Noisy TV: add a random-noise observation channel the agent can toggle; show ICM/RND vs naive forward-model curiosity.

## 4. Written questions
- W1. Why does RND not suffer from aleatoric noise but a pixel-forward-model does?
- W2. Relate Bootstrapped DQN to Thompson sampling; what's being sampled?

## 5. Project — "Automated testing via curiosity"
Use curiosity-driven RL as a **QA/fuzzing agent**: explore the state space of a real application (a web app via Playwright, a 2D game, or a CLI program) and maximise coverage (code coverage via `coverage.py`, or unique screens). Compare to random testing. Exploration-as-testing is a real, under-served industry application (game QA, GUI testing).
