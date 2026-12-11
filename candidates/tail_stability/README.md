# tail_stability — Is Flash's hidden contender pool structural or noise?

*Started 2026-04-14 · classifier/experiments/tail_stability/*

---

## Background

Two results from the dark-matter analysis:

1. Flash's `wired_tight` sections carry 3.3× more tail mass than GPT-4o's at the same
   cluster state. Flash cannot fully uncommit even when the surface distribution is
   maximally committed (low H, top token dominant).

2. In Flash `wired_tight`, the within-section Spearman correlation between the p5/p4
   decay ratio and tail mass is **−0.179** — negative. Surface commitment and tail mass
   are actively decoupled. In GPT-4o `wired_tight` the same correlation is +0.027
   (near zero): tail is negligible and orthogonal to surface structure.

The interpretation: Flash holds a persistent hidden contender pool below the distillation
supervision threshold. The natural question is whether this pool is **structural** — a
stable shadow of training distribution features that distillation failed to suppress —
or **noise** — diffuse residual activation with no reproducible identity.

---

## Conjecture

The tail mass in Flash's committed (low-H) token regions is **reproducible across
independent runs of the same prompt** at the per-token level. The hidden contender pool
reflects stable shadow structure, not sampling noise.

---

## Assumptions

1. Top-5 logprobs are available for both GPT-4o and Gemini 2.5 Flash.
2. Tail mass = 1 − Σ exp(top-5 logprobs) is a valid proxy for hidden probability mass.
3. Token-level committed regions are identified by H < 0.3 (same threshold as prior work).
4. T=0.7 across all runs. Temperature introduces stochastic variation in token choice but
   the underlying distribution (from which top-5 are drawn) should be approximately
   stable for committed tokens.
5. We compare: **within-prompt variance** (same prompt, multiple runs) vs **across-prompt
   variance** (different prompts, same regime).

---

## Predictions

| prediction | reasoning |
|---|---|
| Flash within-prompt tail variance < across-prompt tail variance | Hidden pool is prompt-specific structure, not global noise |
| GPT-4o within-prompt tail variance ≈ across-prompt tail variance | 4o committed tail is near-zero everywhere; variance reflects only residual noise |
| Flash SV within-prompt tail variance ≈ across-prompt tail variance | SV tail is driven by active contender competition, which varies with prompt content — structure exists but is more dynamic |
| Flash p5/p4 vs tail correlation stable across runs | The anti-correlation signature is a structural property of the model, not a sampling artifact |

**Operationally:** we measure ICC (intraclass correlation coefficient) on mean_tail per run
per prompt, within the committed (H<0.3) token stratum. ICC > 0.5 = predominantly
structural; ICC < 0.2 = predominantly noise.

---

## Falsification conditions

| outcome | predicted verdict | actual |
|---|---|---|
| ICC(Flash committed) < 0.2 | hidden pool is noise | ✗ ICC=0.534 |
| ICC(Flash committed) > 0.5 AND ICC(4o committed) < 0.2 | structure; distillation-specific | ✗ 4o ICC=0.573, also structural |
| ICC(Flash committed) ≈ ICC(4o committed) both high | general model property, not distillation-specific | ✓ confirmed |
| Flash SV ICC > Flash WT ICC | unexpected | ✗ Flash SV ICC=0.006 << Flash committed ICC=0.534 |

**Revised picture after results:**

The committed tail being structural is universal — both models, similar ICC values,
similar absolute magnitudes. The winning shadow never fully clears the field, and the
residual is problem-specific in both. This is a general property of LLM generation
under constraint, not a distillation artifact.

What IS distillation-specific:
1. **Uncommitted tail loses structure in Flash.** 4o transitional ICC=0.406 (directed
   search, organised around the prompt). Flash transitional ICC=0.006 (undirected
   oscillation, no prompt identity in the tail). The search phase in 4o is informative;
   in Flash it is not.
2. **Anti-correlation under commitment.** corr(p5/p4, tail): 4o=+0.012, Flash=−0.162.
   Flash's surface commitment and tail dynamics are actively decoupled — running on
   separate budgets. 4o's committed tail is negligible and orthogonal to surface
   structure.

The original conjecture (hidden pool is structural) is confirmed, but the interesting
finding is the inverse: it is GPT-4o's ability to carry prompt structure *through*
uncommitted states that distinguishes it from Flash, not the committed tail per se.

---

## Method

**Prompts:** 8 prompts selected to span the regime space. For each we want a mix of
committed and uncommitted sections. Prompts are reused from prior experiments where
possible to allow cross-referencing.

**Runs:** N=5 independent runs per prompt per model (new API calls). T=0.7, max_tokens=600.

**Models:** GPT-4o (`gpt-4o-2024-08-06`) and Gemini 2.5 Flash.

**Per run, per token:**
- H = entropy from top-5 logprobs
- tail = 1 − Σ exp(top-5 logprobs)
- stratum = 'committed' if H < 0.3, 'transitional' if 0.3 ≤ H < 0.8, 'vacuum' if H ≥ 0.8

**Per run, per prompt:**
- `mean_tail_committed`: mean tail mass over committed tokens
- `mean_tail_transitional`: mean tail mass over transitional tokens
- `n_committed`: token count in committed stratum

**ICC formula (one-way random, consistency):**
- MSB = mean square between prompts
- MSW = mean square within prompts (across runs)
- ICC = (MSB − MSW) / (MSB + (k−1) × MSW) where k=5 runs

**Script:** `run.py`

---

## Results

**Date:** 2026-04-14
**Status:** Flash complete (40 runs). GPT-4o blocked — API key invalid in .env; needs re-run once key is refreshed.

### ICC on Flash committed tail mass

| stratum | ICC | interpretation |
|---|---|---|
| committed (H<0.30) | **0.534** | structural (>0.5) |
| transitional (0.30–0.80) | 0.006 | noise |
| vacuum (≥0.80) | −0.092 | noise |

**The committed tail is structural. The transitional and vacuum tails are noise.**

Between-prompt variance in the committed stratum dominates within-prompt variance.
Prompt type determines how much residual mass the committed tokens carry; repeated
runs of the same prompt are consistent.

### Mean_tail (committed) per prompt — Flash, 5 runs each

| prompt | mean_tail | ±std | type |
|---|---|---|---|
| bayes | 0.0000 | 0.0000 | derivation |
| primes | 0.0001 | 0.0000 | derivation |
| n78 | 0.0001 | 0.0001 | boundary (weak shadow) |
| perpetuity | 0.0002 | 0.0001 | derivation |
| euler_char | 0.0003 | 0.0003 | geometric |
| transport | 0.0004 | 0.0001 | discourse |
| natsel | 0.0004 | 0.0001 | discourse |
| action_pot | 0.0004 | 0.0000 | discourse |

Derivation prompts (single strong shadow) carry less committed tail than discourse prompts
(multi-shadow). The committed tail mass is a proxy for the residual contender load even
when the surface token is fully determined: the shadow being committed to leaves
different amounts of dark matter depending on how completely it dominates the space.

The within-prompt std is consistently near zero — runs of the same prompt produce
almost identical committed tail mass values.

### Anti-correlation stability

Flash corr(p5/p4, tail) in committed stratum: **mean = −0.164, std = 0.071** (n=41 runs).

The anti-correlation found in the corpus analysis (−0.179 in wired_tight) is stable
across independent runs. std/|mean| ≈ 0.43 — non-trivial variance but well-centred
negative. This is a structural property of the model, not a sampling artifact.

### Note on absolute tail mass values

The absolute committed tail mass values here (0.0000–0.0004) are lower than those from
the corpus analysis (0.0177 for Flash wired_tight in sections_flash_tail.jsonl). Likely
sources of the discrepancy: (1) different prompts — the corpus used harvested GPT-4o
prompts answered by Flash, these are classic experiment prompts; (2) possible API
version or logprob normalisation differences between the corpus harvest run and this run.
The relative structure (derivation < discourse; ICC > 0.5; negative anti-correlation)
is the valid finding. The absolute calibration requires a matched re-run to resolve.

### GPT-4o results (completed)

| stratum | ICC | interpretation |
|---|---|---|
| committed | 0.573 | structural (>0.5) |
| transitional | 0.406 | intermediate |
| vacuum | 0.363 | intermediate |

GPT-4o committed ICC = 0.573 — also structural. The prediction (ICC < 0.2, noise) was
falsified. The committed tail carrying prompt-specific structure is a general property
of both models, not distillation-specific.

The real discriminant is in the **uncommitted stratum**:
- GPT-4o transitional ICC = 0.406 — between-prompt structure persists during search
- Flash transitional ICC = 0.006 — no structure; uncommitted probing is undirected noise

When GPT-4o is in the transitional zone, the tail still organises around the prompt's
shadow structure. The search is directed. When Flash is in the transitional zone, the
tail is pure noise — the contender competition carries no prompt identity.

### Anti-correlation: clean discriminant

| model | mean corr(p5/p4, tail) | std | n_runs |
|---|---|---|---|
| GPT-4o | +0.012 | 0.071 | 40 |
| Flash | −0.162 | 0.070 | 48 |

The anti-correlation is Flash-specific and stable. Surface and tail are decoupled in
Flash under commitment; they are orthogonal (near-zero, uncorrelated) in GPT-4o.
The sign difference (+0.012 vs −0.162) is the sharpest structural discriminant found.

---

## Files

```
README.md         this file
run.py            fetch N runs per prompt, compute tail stats, write results.jsonl
results.jsonl     raw per-run data
analysis.py       ICC computation and summary tables
```
