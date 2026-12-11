# Window Experiments — Briefing for Opus
*2026-04-04 · classifier/experiments/window/*

---

## Context

We have a binary classifier (NN + synthetic LR) trained to distinguish "reasoning"
from "bullshit" in LLM responses, using entropy geometry over top-5 logprobs.
Core features: h_start (mean entropy of first 20 tokens), std_d2H (second-derivative
volatility), frac_above (fraction of 50-token windows where NN P(reasoning) > 0.5).

The classifier was motivated by a theoretical frame: an LLM operates as a sliding
window detecting constructive interference between simultaneously active constraint
sub-systems. These are shadows of meaning projected into token space from multiple
independent sources in the training corpus. "Reasoning" = high shadow coherence.
"Bullshit" = incoherent shadows, high-entropy ground state.

These experiments probe the structure of that interference empirically.

---

## Models tested

- GPT-4o (T=0.7 unless noted)
- Gemini 2.5 Flash via Vertex AI (T=0.7, thinking_budget=0)
- 3 runs per (prompt, model) cell throughout

---

## Experiment 01 — Interference onset (minimum window size)

**Conjecture:** There is a minimum window size below which interference is not
measurable. Derivation prompts should show earlier onset than discourse prompts.

**Method:** Ran classifier at WINDOW ∈ {10, 20, 30, 50, 75, 100, 150} on existing
logprob data (3 prompts × 2 models × 3 runs = 18 responses).

**Result: conjecture falsified.**

The derivation–discourse gap is fully present at W=10 and flat through W=150.
Representative frac_above:

| W | GPT-4o perp | GPT-4o fore | Gemini perp | Gemini fore |
|---|-------------|-------------|-------------|-------------|
| 10 | 0.551 | 0.267 | 0.916 | 0.561 |
| 50 | 0.551 | 0.102 | 0.972 | 0.565 |
| 150 | 0.566 | 0.020 | 1.000 | 0.517 |

**Interpretation:** Interference is local, not accumulative. The opening tokens of a
derivation response are immediately over-constrained by algebraic structure; discourse
tokens are immediately under-constrained. Window size is not the critical parameter.

**Anomaly:** GPT-4o forecasting frac_above drops monotonically with window size
(0.267→0.020); Gemini forecasting is flat (~0.55). Larger windows dilute GPT-4o's
coherent opening on discourse; Gemini discourse is uniformly diffuse throughout.

---

## Experiment 03 — Prompt perturbation

**Conjecture:** Small phrasing changes shift the phase relationship between activated
constraint sub-systems and can move responses across the basin boundary.

**Method:** 11 prompt variants for perpetuity (6) and action potentials (5).
GPT-4o only, 3 runs each.

**Results:**

| prompt | frac>0.5 | h_start | synth_P |
|--------|----------|---------|---------|
| perp_baseline (Explain why...) | 0.641 | 0.181 | 0.611 |
| perp_show (Show that...) | 0.874 | 0.223 | 0.934 |
| perp_derive (Derive...) | 0.836 | 0.328 | 0.890 |
| perp_simple (In simple terms...) | 0.350 | 0.315 | 0.357 |
| perp_constrained (Using geom. series...) | 0.897 | 0.250 | 0.925 |
| perp_what (What is...?) | 0.786 | **0.103** | 0.878 |
| ap_baseline | 0.345 | 0.373 | 0.226 |
| ap_biophysical (Biophysical mechanism...) | 0.498 | 0.302 | 0.391 |
| ap_constrained (Using pos. feedback...) | **0.208** | **0.437** | 0.144 |

**Key finding: asymmetric constraint effect.**

For perpetuity, the geometric series constraint scores highest (0.897) — it
pre-selects the single dominant shadow and removes ambiguity.

For action potentials, the positive feedback constraint scores *worst* (0.208) —
it names a shadow embedded mid-chain, which forces the response to skip the upstream
causal structure (threshold → feedback → inactivation) and breaks coherence.

"What is...?" gives the lowest h_start (0.103): the model answers "C/r" immediately
and then derives — maximal early constraint.

**Principle derived:** A constraint helps when the problem has a single dominant shadow
(one canonical derivation path). It hurts when the problem requires multiple
simultaneous shadows, and the constraint names one that is embedded mid-chain rather
than at the entry point.

---

## Experiment 04 — Single-shadow vs multi-shadow (new problems)

**Conjecture:** Test the exp 03 principle on two new domains:
- Primes (single-shadow): Euclid's proof is the unique canonical path
- Natural selection (multi-shadow): requires variation + fitness + selection + time

**Method:** 4 prompts (baseline + constrained for each), GPT-4o + Gemini, 3 runs each.

**Results:**

| model | problem | Δ(constrained − baseline) | direction |
|-------|---------|--------------------------|-----------|
| GPT-4o | primes | +0.144 | ↑ HELPS |
| GPT-4o | natsel | +0.001 | ~ NEUTRAL |
| Gemini | primes | +0.030 | ↑ HELPS |
| Gemini | natsel | +0.035 | ↑ slight |

**Outcome: partially falsified — natural selection neutral, not harmful.**

Primes: constraint helps on both models, consistent with perpetuity (+0.256). ✓

Natural selection: constraint neutral (~0). Prediction was *hurts*. ✗

**Refinement:** "Using heritable variation" is an entry-point constraint — it names
the natural starting point, after which the model covers the rest of the mechanism
anyway. It does not foreclose other necessary shadows.

Compare action potentials where "using positive feedback" is a *mid-chain* constraint:
it forces the response to open at step 3 of 5, skipping the threshold setup.

**Revised criterion:** A constraint hurts a multi-shadow problem only when it names
a shadow embedded mid-chain, not when it names the entry point.

**Cross-experiment summary:**

| problem | type | constraint | Δ frac (GPT-4o) |
|---------|------|-----------|-----------------|
| perpetuity | single | dominant path | +0.256 |
| primes | single | dominant path | +0.144 |
| natsel | multi | entry-point | ~0.000 |
| action pot | multi | mid-chain | −0.137 |

Both models produce the same sign of effect — the pattern is model-invariant,
consistent with the shadow being a property of the training corpus, not the model.

---

## Experiment 05 — N7/N8 limit: oscillation-then-resolution under perturbation

**Background:** The N7/N8 prompt is the canonical WIRED signature:

> "is there a limit N7/N8 as M goes to infinity, where NX = ||{x: x=2^k, k=0,1,2,3,...
> and x<M}||?"

N7 and N8 have identical definitions → ratio = 1 trivially. But the subscript 7/8 is
ambiguous: does NX mean "count of powers of 2" or "count of powers of X"?

Reference result (GPT-4o): oscillation zone ~tokens 75–175, lock at ~185, frac=0.83.

**New metric:** `t_lock` — normalized position of first token after which P(reasoning)
stays above 0.5 for the remainder. Measures length of search phase.

**Method:** 6 prompt variants (EN baseline/formal/prove/explain, FR, DE) ×
2 models × 3 runs = 36 API calls.

**Results:**

| key | model | frac>0.5 | t_lock | n_cross |
|-----|-------|----------|--------|---------|
| en_baseline | gpt-4o | 0.813 | 0.664 | 7.7 |
| en_formal | gpt-4o | 0.794 | 0.737 | 9.3 |
| en_prove | gpt-4o | 0.911 | 0.811 | 7.0 |
| en_explain | gpt-4o | 0.639 | 0.824 | **12.0** |
| fr_baseline | gpt-4o | 0.830 | 0.721 | 7.7 |
| de_baseline | gpt-4o | 0.900 | **0.361** | **4.0** |
| en_baseline | gemini | 0.783 | 0.863 | 6.7 |
| en_formal | gemini | **1.000** | **0.000** | **0.0** |
| en_prove | gemini | 0.929 | 0.534 | 3.3 |
| en_explain | gemini | 0.914 | 0.393 | 4.7 |
| fr_baseline | gemini | 0.914 | 0.372 | 4.0 |
| de_baseline | gemini | 0.722 | 0.672 | 11.0 |

**Critical finding: classifier score does not correlate with semantic correctness.**

Gemini Flash misreads NX as "powers of X" in ~5/18 runs across variants — computing
lim log₇(M)/log₈(M) = log(8)/log(7) ≈ 1.069. This is *wrong* but coherent.
These wrong runs score *high* (frac up to 1.00) because the log base-change derivation
is a strong, well-constrained shadow. The classifier measures tightness of derivation
chain, not truth.

GPT-4o gets the right interpretation in all 9 English runs. Its scores are moderate
with late t_lock — establishing N7=N8 is the non-obvious step and requires search.
The oscillation zone reflects genuine search through definitional ambiguity.

**Gemini Flash: distillation as shadow-locking**

Gemini Flash commits instantly to the most available coherent shadow, even when that
shadow is wrong. The formal notation prompt (`N_X(M) = |{x : x = 2^k...}| for X ∈ {7,8}`)
made it worse — the explicit `X ∈ {7,8}` syntax made X look more like a base parameter.
Formal t_lock=0.000, n_crossings=0, frac=1.000 — instant lock, zero oscillation, 1/3
runs wrong.

This is a consequence of distillation: the model is trained to produce fast, fluent,
high-confidence output. Distillation selects for paths that are highly constrained in
the training distribution. "NX with subscript = powers of X" is a stronger shadow than
"count defined by 2^k regardless of subscript." Speed and fluency optimize for the
former.

**Cross-lingual inversion:**
- German helps GPT-4o (earliest t_lock=0.361, fewest crossings) but hurts Gemini
  (frac=0.722, most crossings=11.0)
- French is neutral for both
- Cross-lingual shadow distributions differ between models — the language in which
  this type of mathematical reasoning is best represented differs by training corpus

---

## Summary: what the classifier is and is not measuring

The classifier measures **shadow coherence and derivation tightness** — how strongly
consecutive tokens are constrained by a common underlying structure. Specifically:

- **h_start:** how quickly interference fires (early commitment)
- **frac_above:** what fraction of the response sustains high constraint
- **t_lock:** when the search phase ends and stable commitment begins
- **n_crossings:** how much oscillation precedes lock-in (search phase length)
- **std_d2H:** volatility of the constraint signal (binding vs chaotic)

**What it does not measure:** semantic correctness, truth, or whether the model
"understands" the problem. A wrong but coherent derivation scores higher than a
correct but hesitant one. The classifier and semantic correctness are orthogonal axes.

**What is invariant across models:** the h_start gap between derivation and discourse
prompts is the same on GPT-4o (0.201) and Gemini (0.202). The shadow structure is in
the training corpus (the task), not in any single model.

**What differs between models:** search behavior on non-textbook problems. GPT-4o
oscillates, searches, and locks in late but correctly. Gemini Flash locks in
instantly — correctly when the dominant shadow is right, wrongly when it is not.
This is the distillation signature.

---

## Open threads

1. **Mid-chain constraint for natural selection:** "Using the concept of differential
   mortality, explain why natural selection leads to adaptation." Predicted to hurt.

2. **Cross 02 (cross-lingual) with full classifier:** the gemini_probe.py data showed
   h_start gap preserved across languages, but that used feature extraction only.
   Run full NN+synth on FR/DE perpetuity and forecasting to check.

3. **t_lock as a response quality signal:** t_lock is late on correct N7/N8 runs,
   early on wrong Gemini runs. Is there a consistent pattern between lock-in time and
   semantic quality across other problems?

4. **Distillation probe:** design a prompt set that specifically targets the
   distillation signature — problems where the most fluent shadow is wrong, and
   measure the rate of confident-wrong responses across model families.
