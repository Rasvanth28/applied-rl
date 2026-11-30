# Module 13 — Multi-agent RL, self-play & games

**Time:** 1.5 weeks (~15 h) · **Prereqs:** Modules 7, 9 · **Setup:** `uv pip install -e ".[marl]"`

> Markets, traffic, auctions, fleets of robots, negotiation, games: the world has other learners in it.
> Non-stationarity breaks single-agent assumptions; game theory gives you the right solution concepts.

## Learning outcomes
1. Define Markov games, Nash equilibria, and the cooperative / competitive / mixed settings.
2. Explain why independent learners face non-stationarity, and the CTDE (centralised training, decentralised execution) fix.
3. Implement self-play PPO with a league / opponent pool and measure exploitability.
4. Implement regret matching / CFR for an imperfect-information game.

## 1. Lecture notes
- **Markov games** $(\mathcal S,\{\mathcal A_i\},P,\{r_i\},\gamma)$. Zero-sum two-player: minimax solution, unique value. General-sum: Nash (may be many, PPAD-hard), correlated equilibria (efficiently computable via no-regret learning).
- **Independent learning** (IQL, IPPO): each agent treats others as environment. Surprisingly strong baseline (de Witt et al., 2020) but no guarantees.
- **CTDE:** MADDPG (centralised critics), **MAPPO** (Yu et al., 2022 — PPO with a centralised value function; very strong), value decomposition for cooperative teams: VDN, **QMIX** (monotonic mixing).
- **Self-play:** naive self-play cycles (rock–paper–scissors dynamics). Fictitious self-play, **PSRO** (Lanctot 2017), AlphaStar's league (main agents, main exploiters, league exploiters).
- **Imperfect information:** regret matching → **CFR** (Zinkevich 2007) → Deep CFR; Libratus/Pluribus. Exploitability as the metric.
- **Emergent communication, social dilemmas:** sequential social dilemmas (Leibo 2017), Melting Pot.

## 2. Readings
Required: Albrecht, Christianos, Schäfer — *Multi-Agent Reinforcement Learning: Foundations and Modern Approaches* (MIT Press 2024, free online), Ch. 3–6, 9. Yu et al. (2022) *MAPPO*. Rashid et al. (2018) *QMIX*. Optional: Vinyals et al. (2019) *AlphaStar*. Brown & Sandholm (2019) *Pluribus*. Neller & Lanctot *An Introduction to CFR*.

## 3. Problem set (spec-driven)
1. `cfr.py`: vanilla CFR for **Kuhn poker**; show exploitability → 0 and recover the known equilibrium family (bluffing frequency). Then Leduc poker.
2. `selfplay_ppo.py`: your PPO on a PettingZoo game (Connect Four or a simple competitive MPE task) with an opponent pool; track Elo and win-rate vs fixed baselines.
3. `mappo.py`: MAPPO on a cooperative PettingZoo MPE task (e.g. `simple_spread`); compare IPPO vs MAPPO.

## 4. Written questions
- W1. Prove that if both players use no-regret algorithms in a two-player zero-sum game, their average strategies converge to a Nash equilibrium.
- W2. Construct a 2×2 game where independent Q-learners fail to converge.

## 5. Project — "Multi-agent system that matters"
(a) **Ride-hailing / delivery fleet** dispatch on real NYC taxi trip data, (b) **traffic signals** across a small network in SUMO (Simulation of Urban MObility) with MAPPO, compared against fixed-time & actuated control, (c) **auction bidding agents** in a simulated ad exchange. Measure system-level metrics (wait time, throughput, revenue), not just agent reward.
