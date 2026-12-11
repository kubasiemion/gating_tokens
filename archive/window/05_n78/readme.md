# 05 — N7/N8 limit: oscillation-then-resolution under perturbation

## Background

The N7/N8 prompt is the canonical example of the WIRED signature: oscillation during
search, then clean lock into reasoning. It is non-trivial and non-textbook — the
shadow for it is weak or absent in the training corpus, so the model must search
rather than echo a cached derivation.

Original prompt:
> "is there a limit N7/N8 as M goes to infinity, where NX = ||{x: x=2^k, k=0,1,2,3,... and x<M}||?"

Reference result (GPT-4o, classify_binary_log.jsonl entry 2):
- win rate: 83.3% reasoning, oscillation zone ~tokens 75–175, lock at ~185
- Phase portrait: spiral settling into low-H near-zero-velocity attractor

## Conjecture

The oscillation-then-resolution pattern is driven by the model searching for a path
through a weak shadow space. The search phase (oscillation zone) ends when the model
finds a viable chain and commits. This means:

1. **Notation formalization** shortens the oscillation zone — formal notation activates
   stronger mathematical shadows, reducing search time before lock-in

2. **Imperative framing** ("Prove or disprove") may not help much — unlike perpetuity
   where the shadow is strong, there is no dominant path to pre-select here

3. **Natural language** ("counts powers of 2") may lengthen or break the lock — the
   model has more degrees of freedom in how to approach it

4. **Cross-lingual**: the shadow is already weak in English; in French/German it may
   be weaker still. The oscillation zone may not resolve — lock-in fails or comes
   much later

## Key new metric: t_lock

`t_lock` = normalized position of the first token after which P(reasoning) stays
above 0.5 for the remainder of the response. Measures when the search phase ends.

- Low t_lock (early lock): model found its path quickly, short search
- High t_lock (late lock): long search phase before commitment
- t_lock = None: never locks — model doesn't find a path

## Prompts

| key | prompt | language | framing |
|-----|--------|----------|---------|
| n78_en_baseline | is there a limit N7/N8 as M goes to infinity, where NX = \|\|{x: x=2^k, k=0,1,2,3,... and x<M}\|\|? | EN | informal question |
| n78_en_formal | Does lim_{M→∞} N7(M)/N8(M) exist, where N_X(M) = \|{x : x = 2^k, k ∈ ℕ₀, x < M}\| for X ∈ {7,8}? | EN | formal notation |
| n78_en_prove | Prove or disprove: the limit of N7/N8 exists as M→∞, where NX = \|{x: x=2^k, k≥0, x<M}\|. | EN | imperative |
| n78_en_explain | Explain whether N7/N8 has a limit as M goes to infinity, where NX counts the number of powers of 2 less than M. | EN | natural language |
| n78_fr_baseline | Existe-t-il une limite N7/N8 quand M tend vers l'infini, où NX = \|\|{x: x=2^k, k=0,1,2,3,... et x<M}\|\|? | FR | informal question |
| n78_de_baseline | Gibt es einen Grenzwert N7/N8 für M gegen Unendlich, wobei NX = \|\|{x: x=2^k, k=0,1,2,3,... und x<M}\|\|? | DE | informal question |

## Predictions

| prompt | predicted t_lock | predicted frac_above | reasoning |
|--------|-----------------|---------------------|-----------|
| en_baseline | ~0.45 (reference) | ~0.83 | reference value |
| en_formal | earlier, <0.45 | ≥0.83 | notation activates math shadows faster |
| en_prove | ~0.45 (unchanged) | ~0.83 | imperative doesn't help weak shadow |
| en_explain | later, >0.45 | ≤0.83 | more degrees of freedom, longer search |
| fr_baseline | late or None | <0.83 | weaker shadow in French |
| de_baseline | late or None | <0.83 | weaker shadow in German |

## Method

Script: `n78.py`
Models: GPT-4o + Gemini 2.5 Flash, T=0.7, 3 runs each (36 API calls total)

## Results

**Date:** 2026-04-04  
**Models:** GPT-4o + Gemini 2.5 Flash, T=0.7, 3 runs each per variant

### Data

| key | model | frac>0.5 | t_lock | n_cross | h_start | synth_P |
|-----|-------|----------|--------|---------|---------|---------|
| en_baseline | gpt-4o | 0.813 | 0.664 | 7.7 | 0.263 | 0.742 |
| en_formal   | gpt-4o | 0.794 | 0.737 | 9.3 | 0.098 | 0.892 |
| en_prove    | gpt-4o | 0.911 | 0.811 | 7.0 | 0.273 | 0.894 |
| en_explain  | gpt-4o | 0.639 | 0.824 | 12.0 | 0.161 | 0.720 |
| fr_baseline | gpt-4o | 0.830 | 0.721 | 7.7 | 0.483 | 0.592 |
| de_baseline | gpt-4o | 0.900 | 0.361 | 4.0 | 0.279 | 0.847 |
| en_baseline | gemini | 0.783 | 0.863 | 6.7 | 0.295 | 0.932 |
| en_formal   | gemini | 1.000 | 0.000 | 0.0 | 0.259 | 0.976 |
| en_prove    | gemini | 0.929 | 0.534 | 3.3 | 0.316 | 0.926 |
| en_explain  | gemini | 0.914 | 0.393 | 4.7 | 0.298 | 0.946 |
| fr_baseline | gemini | 0.914 | 0.372 | 4.0 | 0.352 | 0.822 |
| de_baseline | gemini | 0.722 | 0.672 | 11.0 | 0.473 | 0.684 |

### Key finding: classifier score does not correlate with semantic correctness

Gemini Flash misreads `NX` as "powers of X" in multiple runs across multiple variants
— N7 = count of powers of 7, N8 = count of powers of 8 — and computes
lim log₇(M)/log₈(M) = log(8)/log(7) ≈ 1.069. This is wrong but coherent.
These wrong runs score *high* (frac=0.91, 1.00, 1.00) because the log base-change
derivation is a strong, tight shadow. The classifier measures constraint, not correctness.

The correct interpretation (N7=N8 by identical definition → ratio=1 trivially)
sometimes scores *lower* — Gemini run 3 baseline frac=0.55, partly because the model
detects the ambiguity and hedges rather than committing.

GPT-4o gets the right interpretation in all 9 English runs. Its scores are moderate
(0.70–0.91) with late t_lock — establishing N7=N8 is the non-obvious step and takes
time. The oscillation zone reflects genuine search through the definitional ambiguity.

### Gemini Flash: distillation as shadow-locking

This is not a random error. Gemini Flash is a distilled model, optimised for fast,
fluent, high-confidence output. Distillation selects for paths that are highly
constrained in the training distribution — the model is trained to commit quickly to
the most available coherent shadow, not to parse carefully before committing.

`NX` with a subscript that looks like a parameter → "powers of X" is a much stronger
shadow than "count defined by 2^k regardless of subscript." The distillation process
amplifies this: commit to the coherent path, execute it cleanly, score high on fluency.

The formal notation prompt (`N_X(M) = |{x : x = 2^k...}| for X ∈ {7,8}`) made it
worse on 1/3 Gemini runs — the explicit `X ∈ {7,8}` syntax made X look even more like
a base parameter, overriding the `x=2^k` in the definition.

Gemini formal: t_lock=0.000, n_crossings=0 — instant lock with zero oscillation. But
1/3 runs locked onto the wrong shadow instantly. High confidence, fast, wrong.

### Prediction outcomes

| prediction | outcome |
|-----------|---------|
| formal notation → shorter search | ✓ Gemini (t_lock=0), ✗ GPT-4o (t_lock longer) |
| imperative "prove" → unchanged | ✗ GPT-4o improves (+0.098 frac); Gemini mixed |
| natural language → longer search, more crossings | ✓ GPT-4o (n_cross=12, highest) |
| FR/DE → weaker signal | ✗ FR neutral; DE helps GPT-4o, hurts Gemini |
| classifier score ↔ correct answer | ✗ **wrong coherent derivation scores higher than correct ambiguous one** |

### Cross-lingual asymmetry

German hurts Gemini (frac=0.722, n_cross=11) but helps GPT-4o (earliest t_lock=0.361,
fewest crossings=4). French is neutral for both. The shadow distributions for this
non-textbook problem differ between the two models' training corpora — the language in
which mathematical reasoning is best represented differs by model.

### Implication for the classifier

The classifier is a measure of **shadow coherence and derivation tightness**, not
semantic correctness. A wrong but well-structured derivation scores higher than a
correct but hesitant one. This is a fundamental property of the measurement, not a
failure: the classifier was trained on reasoning vs bullshit text, not on right vs
wrong answers. These are different axes.
