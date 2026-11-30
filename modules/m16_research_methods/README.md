# Module 16 — Research methods for applied RL

**Time:** ongoing, formally 1 week · **Prereqs:** the urge to find out something nobody knows yet

> Research close to application means: find a real problem where current methods fail, understand
> *why* they fail, fix it, prove the fix with rigorous evidence, and ship it. This module is the craft.

## Learning outcomes
1. Read a paper efficiently and reproduce its key result.
2. Design experiments that can actually support a claim (seeds, CIs, baselines, ablations, compute parity).
3. Find research questions at the boundary between "works in papers" and "works in production".
4. Communicate results: write-ups, open-source releases, demos.

## 1. Notes

### 1.1 Reading papers (three-pass method, Keshav)
Pass 1 (10 min): title, abstract, figures, conclusion — what's the claim? Pass 2 (1 h): method and experiments — what's the evidence, what are the baselines, how many seeds? Pass 3 (hours): re-derive the math and **re-implement**. Keep a running `journal/papers.md` with: claim, evidence quality (1–5), what you'd test next.

### 1.2 Reproducing
Reproduction is the fastest way to become an expert in a sub-area. Start from single-file implementations (CleanRL, CORL, PureJaxRL). Match the reported numbers *before* changing anything. If you can't, that's a finding (write it up — many important papers are "X doesn't hold under Y").

### 1.3 Statistical rigour (Agarwal et al., 2021, *rliable*; Henderson et al., 2018; Patterson et al., 2024 *Empirical design in RL*)
- ≥ 5 seeds (10+ for claims), report **IQM** with stratified bootstrap 95% CIs, performance profiles, probability of improvement.
- Tune baselines with the same budget you give your method. Compare at equal environment steps *and* equal wall-clock/compute.
- Hold out environments/conditions for final evaluation; don't tune on your test set.
- Ablate every component. Report negative results.

### 1.4 Finding good applied problems
Ask: Where do practitioners use heuristics that are obviously suboptimal? Where are decisions sequential, frequent, logged, and measurable? Where do RL papers assume something production violates (instant rewards, stationarity, cheap exploration, single objective, no delays, no constraints)? Each violated assumption is a research direction: delayed feedback, non-stationarity, safe exploration, OPE under confounding, sim-to-real, multi-objective trade-offs, sample-efficient fine-tuning of pretrained policies.

### 1.5 From result to live system
Paper → open-source single-file implementation → benchmark result → **demo people can use** → integration (library PR, plugin, API) → case study with real users. Shipping is evidence too: a deployed system that beats the incumbent is the strongest result you can have.

## 2. Readings
Agarwal et al. (2021) *Deep RL at the Edge of the Statistical Precipice*. Henderson et al. (2018) *Deep RL that Matters*. Patterson et al. (2024) *Empirical Design in Reinforcement Learning*. Keshav, *How to Read a Paper*. Schulman, *An Opinionated Guide to ML Research* (blog). Karpathy, *A Recipe for Training Neural Networks* (blog). Hamming, *You and Your Research* (talk).

## 3. Exercises
1. Re-analyse your Module 7 ablation with `rliable` (IQM, CIs, probability of improvement). Did any conclusions change?
2. Pick one paper from the last 12 months in an area you care about. Reproduce its main table entry on one environment. Write a 2-page reproduction report.
3. Write a 1-page research proposal for your capstone: problem, why existing methods fail (with evidence from your own runs), hypothesis, experiments, success criteria, deployment target.
