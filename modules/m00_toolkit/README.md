# Module 0 — Prerequisites on-ramp

**Time:** 4 weeks (~10 h/week) · **Prereqs:** none beyond basic Python · **Code:** `exercises.py` (26 autograded exercises)

> If the diagnostic felt impossible, good: now you know exactly what to build. This module teaches the
> math RL actually uses — no more — and you learn each idea by **coding it and watching a test go green**.
> Every exercise is something you will reuse later in the course.

## How to use this module
1. Read one section below (and watch the linked video if it's new to you).
2. Do the matching exercises in `exercises.py`, **one function at a time**:
   ```bash
   pytest modules/m00_toolkit -v -k running_mean     # one exercise
   pytest modules/m00_toolkit -v -k part_a           # one part
   ```
3. Write 3–5 lines in `journal/m00.md`: what clicked, what confused you. Then `tools/log.sh "m00: part A done"`.
4. Stuck for 45 min? Print shapes and values; try a tiny example by hand; re-read the section. Then look at
   `solutions/m00_toolkit.py` — and write in your journal what you missed.

**Is Python itself new to you?** (You can't yet write a function with a for-loop and an if.) Do this first — about one week:
*Python for Everybody* (Charles Severance, free at py4e.com) chapters 1–10, or the official Python tutorial §3–5.
Then come back to Part A.

## Schedule
| Week | Part | Exercises | Free resources (pick one, don't binge) |
|---|---|---|---|
| 1 | A · Python & NumPy | 5 | NumPy "absolute beginners" guide (numpy.org); CS231n *Python/NumPy tutorial* |
| 2 | B · Probability by simulation | 7 | Khan Academy *Statistics & probability* (random variables unit); *Seeing Theory* (Brown University, interactive) |
| 2–3 | C · Linear algebra | 4 | 3Blue1Brown *Essence of Linear Algebra*, episodes 1–4, 7, 9 |
| 3 | D · Calculus & gradients | 7 | 3Blue1Brown *Essence of Calculus* 1–4; Karpathy *The spelled-out intro to neural networks and backprop* (micrograd) |
| 4 | E · PyTorch, F · Gymnasium | 5 | PyTorch *Learn the Basics* tutorial; Gymnasium *Basic Usage* page |
| end | **Exit check** | the diagnostic below | — |

---

## Part A — Python & NumPy

**Lists and loops** are how you think through an algorithm; **NumPy arrays** are how you make it fast.

```python
xs = [3, 1, 4]
total = 0
for i, x in enumerate(xs):      # i = 0,1,2 ; x = 3,1,4
    total += x
best = max(xs); where = [i for i, x in enumerate(xs) if x == best]   # list comprehension
```

NumPy essentials — learn these five and you can read almost any RL code:
| Idea | Example | Result |
|---|---|---|
| shape | `np.zeros((2, 3)).shape` | `(2, 3)` — 2 rows, 3 columns |
| vectorised maths | `np.array([1,2,3]) * 2` | `[2, 4, 6]` — no loop |
| axis | `M.sum(axis=1)` | one sum **per row** |
| broadcasting | `M / M.sum(axis=1, keepdims=True)` | (2,3) divided by (2,1): each row by its own sum |
| fancy indexing | `out[[0, 1], [2, 0]] = 1` | sets `out[0,2]` and `out[1,0]` |

**The return.** An RL agent gets rewards $r_0, r_1, r_2,\dots$ and cares less about the far future, by a factor $\gamma$ (gamma, between 0 and 1) per step:
$$G = r_0 + \gamma r_1 + \gamma^2 r_2 + \dots = \sum_t \gamma^t r_t .$$
With γ = 0.5 and rewards (1, 1, 1): $1 + 0.5 + 0.25 = 1.75$. That's `discounted_sum`.

**Exercises:** `running_mean`, `all_argmax`, `discounted_sum`, `one_hot`, `normalize_rows`.

---

## Part B — Probability, learned by simulation

You don't need to memorise formulas. You need to **simulate** and see what happens.

**Random variable & expectation.** A die roll $X$ takes values 1…6, each with probability $1/6$. The expectation (average in the long run) is
$$\mathbb E[X] = \sum_i p_i x_i = \tfrac16(1+2+\dots+6) = 3.5 .$$
**Variance** measures spread: $\mathrm{Var}[X] = \mathbb E[(X-\mathbb E X)^2]$. Its square root is the standard deviation.

**Monte Carlo = average random samples.** If you can't compute $\mathbb E[X]$, sample $X$ many times and average. The error shrinks like $1/\sqrt n$: 100× more samples gives 10× more accuracy. Estimating π by throwing darts (`estimate_pi`) is the classic demo. **All of RL is Monte Carlo estimation of expectations** — an agent's value is an expected return it estimates from experience.

**Sampling from a distribution.** To sample from probabilities (0.1, 0.6, 0.3): build the running total, the CDF (0.1, 0.7, 1.0), draw $u\sim\text{Uniform}(0,1)$, and pick the first bucket whose CDF exceeds $u$. That's how a softmax policy picks an action.

**Bayes with coins.** You believe a coin's heads-probability $p$ is anywhere in [0,1] — the prior Beta(1,1). You see 7 heads and 3 tails. Your belief becomes Beta(1+7, 1+3) = Beta(8, 4), whose mean is $8/12 \approx 0.67$. Just counting! Thompson sampling (Module 1) does this for every slot machine and picks whichever looks best in a random draw from its belief.

**The trap of the max.** Four options all truly worth 1.0, but you only have noisy estimates. Pick the best-looking: on average it looks like ~1.5, though it's really 1.0. Choosing the max of noisy estimates is **optimistic**. Q-learning does exactly this, and Double Q-learning fixes it (Module 3). `expected_max_of_noisy` makes you see it.

**Confidence intervals by bootstrap.** Have 200 measurements? Resample them with replacement many times, compute the mean each time, and take the middle 95% of those means. That's a 95% confidence interval, with no formulas. Every result you report in this course comes with one.

**Exercises:** `estimate_pi`, `expectation`, `variance`, `sample_categorical`, `beta_posterior`, `expected_max_of_noisy`, `bootstrap_ci`.

---

## Part C — Linear algebra (only what RL uses)

**Matrix × vector.** Entry $i$ of $Ax$ is row $i$ of $A$ dotted with $x$: $(Ax)_i=\sum_j A_{ij}x_j$. Code it with loops once (`matvec`), then always use `A @ x`.

**Markov chains.** A matrix $P$ with $P_{ij}$ = probability of moving from state $i$ to $j$ (each row sums to 1). If $d$ is today's probability of being in each state (a row vector), then tomorrow's is $dP$. Keep multiplying and $d$ settles to the **stationary distribution** $d = dP$: the fraction of time spent in each state in the long run (`stationary_distribution`).

**Solving linear systems.** $Ax=b$ ⇒ $x=A^{-1}b$, but compute it with `np.linalg.solve(A, b)` (faster and more accurate than inverting).

**Least squares.** Fit weights $w$ so that $Xw\approx y$. Minimising $\|Xw-y\|^2+\lambda\|w\|^2$ gives $w=(X^\top X+\lambda I)^{-1}X^\top y$ (`ridge_regression`). The $\lambda$ term keeps weights small, and LinUCB in Module 1 uses exactly this.

**Your first Bellman equation.** A Markov chain that also pays reward $r_i$ in state $i$. A state's value = its reward now + discounted value of where you go next:
$$v = r + \gamma P v \quad\Longrightarrow\quad (I-\gamma P)\,v = r .$$
One `solve` call (`mrp_values`). Module 2 is built on this line. Sanity check: a single state that always pays 1 is worth $1+\gamma+\gamma^2+\dots = 1/(1-\gamma)$, which is 10 for γ = 0.9.

**Exercises:** `matvec`, `stationary_distribution`, `ridge_regression`, `mrp_values`.

---

## Part D — Calculus & gradients

**Derivative = slope.** $f'(x)$ tells you how much $f$ changes if you nudge $x$. You can always *measure* it:
$$f'(x)\approx\frac{f(x+\epsilon)-f(x-\epsilon)}{2\epsilon}.$$
With several inputs, the **gradient** $\nabla f$ is the vector of slopes along each input (`numerical_grad`). It points uphill.

**Gradient descent.** To minimise, step downhill: $x \leftarrow x - \eta\,\nabla f(x)$, with η the learning rate. That's all neural-network training is (`gradient_descent`).

**Chain rule.** If $L = (y_{\text{pred}} - y)^2$ and $y_{\text{pred}} = w x$, then $\frac{dL}{dw} = 2(y_{\text{pred}}-y)\cdot x$: multiply the local slopes along the path. For a whole dataset in matrix form, $L(w)=\frac1n\|Xw-y\|^2$ has gradient $\nabla L = \frac2n X^\top(Xw-y)$ (`mse_and_grad`). Always check a derived gradient against `numerical_grad`.

**Softmax.** Turns any scores (logits) $z$ into probabilities: $\mathrm{softmax}(z)_i = e^{z_i}/\sum_j e^{z_j}$. Subtract $\max z$ first so $e^{1000}$ doesn't overflow; the answer is unchanged. `logsumexp` uses the same trick.

**Backpropagation = chain rule, automated.** Build a computation out of small steps (+, ×, tanh). Each step knows its local slope. Walking the graph backwards and multiplying local slopes gives every gradient in one pass. You'll build this engine yourself in ~60 lines (`Value`, after Karpathy's micrograd), and then `loss.backward()` in PyTorch will never be magic again. **Watch Karpathy's micrograd video before this exercise.**

**Exercises:** `numerical_grad`, `gradient_descent`, `mse_and_grad`, `softmax`, `logsumexp`, `Value` (2 tests).

---

## Part E — PyTorch

PyTorch = NumPy + GPU + **automatic gradients** (your `Value`, industrial strength).

```python
x = torch.tensor([1.0, 2.0], requires_grad=True)
loss = (x ** 2).sum()
loss.backward()           # x.grad == [2., 4.]
```
The training loop you will write a hundred times:
```python
for step in range(steps):
    loss = loss_fn(model(x), y)
    opt.zero_grad()       # clear old gradients
    loss.backward()       # compute new ones
    opt.step()            # move the weights downhill
```
**Shapes cause most deep-RL bugs.** `q` has shape (B, A): B states in a batch, A actions each. To pick the Q-value of the action actually taken in each row, use `gather` (`gather_actions`). Beware: subtracting a (B,) tensor from a (B, 1) tensor silently broadcasts to (B, B).

**`.detach()`** cuts a tensor out of the gradient graph. Learning targets must be detached. You aim at them; you don't move them (`td_target`).

**Exercises:** `gather_actions`, `td_target`, `fit_sine`.

---

## Part F — Gymnasium: the agent–environment loop

```python
env = gym.make("CartPole-v1")
obs, info = env.reset(seed=0)
done = False
while not done:
    action = policy(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```
`terminated` means the task really ended (the pole fell). `truncated` means it was cut off by a time limit. The difference matters later (Module 3).

CartPole: observation = [cart position, cart velocity, pole angle, pole angular velocity]; action 0 = push left, 1 = push right; +1 reward per step the pole stays up, max 500. Your last exercise is to **write a controller by hand** that averages ≥ 195. Later, your RL agents will discover controllers like this by themselves.

**Exercises:** `run_episodes`, `cartpole_heuristic`.

---

## Exit check (end of week 4)
Without notes, about 2 hours. If you can do 8 of 11, start Module 1. If not, redo the weak part's exercises from a blank file.

1. You see 7 successes in 10 trials. Posterior of $p$ under a Beta(1,1) prior, and its mean?
2. Explain in words why $\mathbb E[X]=\mathbb E[\mathbb E[X\mid Y]]$ ("average of averages"). Check it numerically with a simulation.
3. You want $\nabla_\theta\,\mathbb E_{x\sim p_\theta}[f(x)]$. Show it equals $\mathbb E[f(x)\nabla_\theta\log p_\theta(x)]$ (hint: $\nabla p = p\,\nabla\log p$). This one line is the policy-gradient theorem in Module 6.
4. Why is $\mathbb E[\max_i X_i]\ge\max_i\mathbb E[X_i]$? Relate it to your `expected_max_of_noisy` result.
5. Why does $(I-\gamma P)$ have an inverse when rows of $P$ sum to 1 and $\gamma<1$? (Hint: $1+\gamma P+\gamma^2P^2+\dots$ converges.)
6. Derive the ridge-regression solution by setting the gradient to zero.
7. Adam divides each gradient by a running estimate of its size. Why does that make it insensitive to the scale of the loss?
8. Fit a 2-layer MLP to noisy $\sin(x)$ from a blank file and plot train vs validation loss.
9. What does `.detach()` do, and what goes wrong if you forget it on a learning target?
10. `q` is (B, A), `a` is (B,). Get Q(s, a) as (B,) without a loop. What shape does `q_sa - y` have if `y` is (B, 1)?
11. From a blank file, run a random policy on CartPole for 10 episodes and print returns.

## You're done when
- [ ] 26/26 tests green · [ ] `journal/m00.md` has notes for each part · [ ] Exit check ≥ 8/11 · [ ] Pushed with `tools/log.sh`
