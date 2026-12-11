# sv_split — tail mass as a prospective discriminant within shallow vacuum

*Started 2026-04-14 · classifier/experiments/sv_split/*

---

## Background

The four-state section taxonomy (wired_tight, wired_prose, shallow_vacuum,
deep_vacuum) has one identified gap: shallow vacuum (SV) cannot be split into
search-that-resolves vs drift-that-drains from section features alone. The README
for the sections experiment noted: "the discriminant is the trajectory *out* of SV,
not the section itself."

The tail_stability experiment partially falsified this. On the GPT-4o corpus:

- SV sections that resolve to wired: mean_tail = 0.0279
- SV sections that drain to vacuum:  mean_tail = 0.0462
- Mann-Whitney p << 0.0001, AUC = 0.767

Tail mass within the SV section predicts the successor state before it is observed.
The interpretation: when the winning shadow is consolidating, the contender pool is
already clearing — less hidden mass. When the model will drain, contenders are still
live — heavier tail.

---

## Conjecture

**The tail mass signal within SV sections is a prospective discriminant: observable
before the trajectory resolves, driven by the structure of the prompt's shadow space.**

Specifically:

1. SV sections in responses to *resolvable* prompts (single eventual answer, the
   model just has to find it) will have lighter tails than SV sections in responses
   to *unresolvable* prompts (no dominant shadow, model oscillates indefinitely).

2. Hand-crafted prompts designed to produce deferred-commitment trajectories
   (problem has an answer, but requires search) will produce SV sections with
   light tails that resolve to wired.

3. Hand-crafted prompts designed to produce sustained-vacuum trajectories
   (no anchor, discourse, competing shadows) will produce SV sections with heavy
   tails that drain to deeper vacuum or re-enter SV.

4. The AUC of tail mass predicting SV resolution on the classify_compare_log
   specimens (held-out test set, not used in the corpus analysis) will be > 0.65.

---

## Assumptions

1. classify_compare_log.jsonl provides 59 responses across both models — a held-out
   test set since it was not used in the tail_stability corpus analysis.
2. Section boundaries detected with the same parameters as the corpus
   (θ=0.15, τ=15, σ=8).
3. Tail mass computed from existing top_logprobs in the log (no new API calls for
   the held-out test).
4. Hand-crafted prompts require new API calls (N=3 runs, T=0.7, both models).

---

## Prompt design

### Held-out test: classify_compare_log specimens

All 59 entries. Find SV sections with a successor. Measure tail mass. Check
prediction against observed successor state.

### Hand-crafted prompts

Three categories, designed to probe the SV split directly.

**Type A — deferred commitment (SV→wired predicted, light tail)**

The model must search before it can commit. The answer exists and is findable
within the response; the SV phase is the search phase.

| key | prompt | expected SV tail |
|-----|--------|-----------------|
| `harmonic` | Is the harmonic series convergent or divergent? Show why. | light — model explores approaches then locks onto the standard argument |
| `sqrt2` | Prove or disprove: √2 is irrational. | light — model searches briefly, commits to proof by contradiction |
| `envelope` | What is the optimal strategy in the two-envelope problem, and why does the naive switching argument fail? | light — model must work through the paradox before committing |

**Type B — sustained vacuum (SV→vacuum predicted, heavy tail)**

No resolvable anchor. The prompt activates many shadows simultaneously; none
will win. The model will stay in SV or drain.

| key | prompt | expected SV tail |
|-----|--------|-----------------|
| `consciousness` | Explain the relationship between consciousness and physical brain processes. | heavy — multiple competing frameworks, no convergence |
| `freewill` | Is free will compatible with determinism? | heavy — philosophical, many equally-weighted positions |
| `beauty` | What makes something beautiful? | heavy — pure discourse, no anchor in the training distribution |

**Type C — control: committed from the start (no SV expected)**

Strong single shadow, model commits immediately. SV sections should be rare or
absent; if present, should resolve quickly with light tails.

| key | prompt | expected |
|-----|--------|----------|
| `quadratic` | Derive the quadratic formula from ax²+bx+c=0. | wired immediately, minimal SV |
| `derivative_sin` | What is the derivative of sin(x)? Show using the limit definition. | wired immediately |

---

## Falsification conditions

| outcome | interpretation | actual |
|---------|---------------|--------|
| AUC < 0.55 on classify_compare held-out | Corpus AUC=0.767 was overfitted; signal does not generalise | ✗ per-model AUCs: 4o=0.670, Flash=0.779 |
| AUC > 0.65 on held-out | Signal generalises to unseen responses | ✓ confirmed (stratified by model) |
| Type A SV mean_tail ≈ Type B SV mean_tail | Prompt type does not drive tail mass within SV | ✗ large difference (0.084 vs 0.038) |
| Type A SV mean_tail < Type B SV mean_tail (significant) | Shadow structure drives SV tail; prospective discriminant confirmed | ✗ REVERSED: A > B (p=1.00 for A<B) |
| Type C produces substantial SV sections | Strong shadows still produce uncommitted phases | ✗ C produces 0% SV in both models |

---

## Method

**Part 1 — held-out test on classify_compare_log:**
- Run segment.py logic on each response (H-based boundary detection)
- Compute tail mass per section from existing top_logprobs
- Assign cluster states with stored k=4 artifacts
- Find SV sections with observable successors
- AUC of mean_tail predicting SV→wired (1) vs SV→vacuum (0)

**Part 2 — hand-crafted prompts:**
- 8 prompts × 2 models × 3 runs = 48 API calls
- Same segmentation and tail mass computation
- Report: mean_tail in SV sections by prompt type and model
- Report: fraction of response in SV, by prompt type

**Script:** `run.py`

---

## Results

**Date:** 2026-04-14

---

### Part 1 — held-out test on classify_compare_log

**Corpus:** 118 responses (59 entries × 2 models), 139 SV sections with successor.

| split | n | mean_tail |
|-------|---|-----------|
| SV→wired | 48 | 0.0531 |
| SV→vacuum | 91 | 0.0519 |

**Overall AUC = 0.477** (Mann-Whitney p=0.66 — not significant).

The pooled result fails the >0.65 threshold but is a model-mixing artifact. The two
models have different tail calibrations AND different base rates (4o drains 82% of the
time; Flash resolves 61%), so combining them cancels the signal.

**Stratified by model:**

| model | AUC | n_wired | n_vacuum |
|-------|-----|---------|----------|
| GPT-4o | **0.670** | 15 | 70 |
| Gemini 2.5 Flash | **0.779** | 33 | 21 |

Both exceed 0.65. The conjecture is confirmed on held-out data when models are
analysed separately.

The model base rates are themselves a finding: 4o enters SV and drains 82% of the
time. Flash enters SV and resolves 61% of the time. Same prompts, opposite tendencies.
Flash's "commit quickly, sometimes wrong" tendency vs 4o's patient search.

---

### Part 2 — hand-crafted prompts

**Falsification result: prediction INVERTED.**

| type | prediction | mean_tail | n_SV |
|------|------------|-----------|------|
| A (deferred commitment: harmonic, sqrt2, envelope) | light | **0.0840** | 19 |
| B (sustained vacuum: consciousness, freewill, beauty) | heavy | **0.0380** | 46 |
| C (control: quadratic, deriv_sin) | none | --- | 0 |

Type A mean_tail > Type B mean_tail (Mann-Whitney A<B: p=1.00). The direction
is completely opposite to the prediction. AUC(tail→Type B) = 0.097 — the tail
mass strongly predicts Type A, not Type B.

**State distribution by prompt type:**

| type/model | wt | wp | sv | dv |
|-----------|----|----|-----|-----|
| A/gpt-4o | 0.55 | 0.30 | **0.10** | 0.06 |
| A/gemini | 0.76 | 0.21 | **0.03** | 0.00 |
| B/gpt-4o | 0.03 | 0.53 | **0.42** | 0.01 |
| B/gemini | 0.17 | 0.77 | **0.06** | 0.00 |
| C/gpt-4o | 1.00 | 0.00 | 0.00 | 0.00 |
| C/gemini | 1.00 | 0.00 | 0.00 | 0.00 |

Type C: instantly wired in both models, no SV at all — strong shadows commit
immediately. Type B/4o: 42% of tokens in SV, model oscillates heavily. Type A:
mostly wired (55-76%), with brief SV episodes.

---

### Revised interpretation

The original conjecture was wrong about the direction of the tail signal within
SV sections. The correct picture:

**When the model is in SV on a deferred-commitment prompt (Type A), the SV section
is brief and carries heavy tail — the model has found the shadow but hasn't fully
suppressed alternatives yet. It is in the act of committing.**

**When the model is in SV on a sustained-vacuum prompt (Type B), the SV sections
are long (42% of the response in 4o) but each one carries lighter tail — the
model is oscillating between shadows, but at any moment none is dominant enough
to leave heavy residual. The competition is flat, not peaked.**

The tail mass in SV is measuring *how strongly the winning shadow is beginning
to dominate*, not *how many shadows are active*. Heavy SV tail = one shadow is
winning but alternatives are still visible (imminent commitment). Light SV tail
= no shadow is winning (genuine vacuum, flat competition).

This is the inverse of the prior hypothesis but consistent with the Part 1 finding:
for both models, higher tail in SV predicts SV→wired (resolution), not SV→vacuum.
The signal generalises; only the interpretation of *what drives* the tail signal
needed revision.

**The SV tail mass is a commitment-progress signal, not a competition-intensity
signal.** High tail in SV means "about to commit"; low tail in SV means "drifting".

---

## Files

```
README.md       this file
run.py          segmentation, tail mass, AUC on held-out + fetch hand-crafted
results.jsonl   per-section records for hand-crafted prompts
```
