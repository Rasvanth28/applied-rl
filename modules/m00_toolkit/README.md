# Module 0 — Toolkit & diagnostic

**Time:** 3–5 days · **Goal:** remove every non-RL obstacle before Module 1.

## 0.1 Environment
```bash
cd ~/Documents/RL
source .venv/bin/activate          # Python 3.12, torch (MPS available), gymnasium 1.x
python modules/m00_toolkit/check_setup.py
```

## 0.2 Diagnostic — can you do these *without looking anything up*? (≤ 2 h total)
If any takes you > 20 min, do the linked refresher first.

**Probability** (refresher: MIT 6.041 / Blitzstein *Stat 110* ch. 1–7)
1. $X\sim\text{Bernoulli}(p)$, you observe 7 successes in 10 trials. Posterior of $p$ under Beta(1,1)?
2. Prove $\mathbb E[X]=\mathbb E[\mathbb E[X\mid Y]]$ for discrete $X,Y$.
3. Write $\nabla_\theta\mathbb E_{x\sim p_\theta}[f(x)]$ as an expectation (score function). When can you use the reparameterisation trick instead?
4. State Jensen's inequality. Show $\mathbb E[\max_i X_i]\ge\max_i\mathbb E[X_i]$.

**Linear algebra / optimisation** (refresher: MIT 18.06, Strang; Boyd & Vandenberghe ch. 9)
5. When does $(I-\gamma P)$ have an inverse if $P$ is row-stochastic and $\gamma<1$? Why?
6. Derive the least-squares solution $\arg\min_w\|Xw-y\|^2+\lambda\|w\|^2$.
7. Explain why Adam is roughly invariant to gradient scale.

**PyTorch** (refresher: the official "Learn the Basics" + Karpathy's *micrograd* video)
8. In `notebook_free.py` (write it): fit a 2-layer MLP to $y=\sin(x)$ with noise; plot train/val loss.
9. What does `.detach()` do? What breaks if you forget it on a TD target?
10. Shapes: `q` is (B, A), `a` is (B,). Get Q(s,a) as (B,) without a Python loop. What does `q - y` do if y is (B, 1)?

**Gymnasium**
11. Write a loop that runs a random policy on `CartPole-v1` for 10 episodes and prints returns. Distinguish `terminated` and `truncated`.

## 0.3 Working habits for the whole course
- **Lab journal** (`journal/`): one markdown file per module. Hypothesis → experiment → result → what surprised you. Research is mostly this.
- **Git**: `git init` now. Commit each passing problem. Tag each finished module.
- **Seeds & CIs from day one**: never conclude from one run.
- **Struggle budget**: 45 min stuck → re-read notes → print shapes → test smaller case → only then look at `solutions/`. Every time you peek, write down what you missed.
