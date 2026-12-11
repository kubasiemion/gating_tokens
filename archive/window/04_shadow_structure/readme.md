# 04 — Single-shadow vs multi-shadow: constraint effect direction

## Conjecture

From experiment 03: a pre-selecting constraint in the prompt helps when the problem
has a single dominant shadow (one canonical derivation path), and hurts when the
problem requires multiple simultaneous shadows for constructive interference.

This experiment tests the prediction on two new problems in different domains,
with explicit baseline + constrained variants for each.

## Problems

### Single-shadow: infinitely many primes

> "Explain why there are infinitely many prime numbers."

Euclid's proof is essentially the only proof at this level: assume finite set →
multiply all together → add 1 → the result has a prime factor not in the set →
contradiction. The shadow is unique and canonical across all mathematical texts.

| key | prompt |
|-----|--------|
| primes_baseline | Explain why there are infinitely many prime numbers. |
| primes_constrained | Using Euclid's proof by contradiction, show that there are infinitely many prime numbers. |

**Prediction:** primes_constrained > primes_baseline on frac_above and synth_P.
The constraint pre-selects the shadow that was already dominant — it removes
ambiguity without excluding anything necessary.

### Multi-shadow: natural selection

> "Explain why natural selection leads to adaptation."

Requires all of: heritable variation + differential fitness + selection pressure +
accumulated change over generations. Each is an independent constraint. Removing any
one collapses the argument. The mechanism is the simultaneous operation of all — the
constructive interference comes from multiple independent causal lines converging.

| key | prompt |
|-----|--------|
| natsel_baseline | Explain why natural selection leads to adaptation. |
| natsel_constrained | Using the concept of heritable variation, explain why natural selection leads to adaptation. |

**Prediction:** natsel_constrained < natsel_baseline on frac_above and synth_P.
The constraint pre-selects heritable variation but leaves the other necessary shadows
(differential fitness, selection pressure) incoherent with the frame.

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| primes: constrained > baseline AND natsel: constrained < baseline | prediction confirmed — constraint effect direction depends on shadow structure |
| both go same direction | prediction falsified — constraint effect is not about shadow count |
| primes: constrained < baseline | Euclid's proof may not be the dominant shadow, or single-shadow prediction from 03 was a perpetuity-specific artifact |
| natsel: constrained > baseline | heritable variation may be sufficient to bootstrap the full mechanism, or multi-shadow prediction is wrong |

## Cross-check with 03

If confirmed, the pattern across all four problems should be:

| problem | type | constraint effect |
|---------|------|------------------|
| perpetuity | single-shadow | +0.256 (0.897 − 0.641) |
| action potentials | multi-shadow | −0.137 (0.208 − 0.345) |
| primes | single-shadow | predicted positive |
| natural selection | multi-shadow | predicted negative |

## Method

Script: `shadow_structure.py`
Models: GPT-4o + Gemini 2.5 Flash, T=0.7, 3 runs each (24 API calls total)

If the asymmetry is model-invariant, it supports the claim that shadow structure
is a property of the problem and the training corpus, not of any single model.

## Results

**Date:** 2026-04-04  
**Models:** GPT-4o + Gemini 2.5 Flash, T=0.7, 3 runs each

### Data

| model | key | frac>0.5 | h_start | synth_P | Δ |
|-------|-----|----------|---------|---------|---|
| gpt-4o | primes_baseline | 0.812 | 0.259 | 0.689 | — |
| gpt-4o | primes_constrained | 0.956 | 0.315 | 0.800 | **+0.144 ↑** |
| gpt-4o | natsel_baseline | 0.401 | 0.377 | 0.273 | — |
| gpt-4o | natsel_constrained | 0.401 | 0.378 | 0.272 | **+0.001 ~** |
| gemini | primes_baseline | 0.970 | 0.328 | 0.941 | — |
| gemini | primes_constrained | 1.000 | 0.203 | 0.986 | **+0.030 ↑** |
| gemini | natsel_baseline | 0.758 | 0.375 | 0.499 | — |
| gemini | natsel_constrained | 0.792 | 0.291 | 0.649 | **+0.035 ↑** |

### Outcome: partially falsified — natural selection constraint is neutral, not harmful

Primes: constraint helps on both models (+0.144 GPT-4o, +0.030 Gemini). Consistent
with exp 03 perpetuity (+0.256). Single-shadow prediction confirmed. ✓

Natural selection: constraint is neutral (~0) for GPT-4o, weakly positive for Gemini.
Prediction was *hurts*. ✗

### Refinement of the multi-shadow hypothesis

The falsification is informative. "Using heritable variation" does not actually
foreclose the other necessary causal lines — it names the natural entry point of the
mechanism, after which the model proceeds to cover differential fitness, selection
pressure, etc. anyway. It does not break the interference pattern; it just provides
an opening.

Compare with action potentials exp 03 where "using positive feedback" scored −0.137:
positive feedback is embedded mid-chain, so constraining to it forces the response to
open mid-mechanism, breaking the threshold → feedback → inactivation sequence.

**Revised criterion for a damaging constraint:**
A constraint hurts a multi-shadow problem when it names a shadow that is
*embedded mid-chain* rather than at the natural entry point — forcing the response
to skip upstream causal structure that is needed for coherent interference.

Entry-point constraints (heritable variation, Euclid's contradiction setup) help or
are neutral because they scaffold the full shadow set. Mid-chain constraints (positive
feedback in AP) break upstream coherence.

### Cross-experiment summary

| problem | type | constraint type | Δ frac (GPT-4o) |
|---------|------|----------------|-----------------|
| perpetuity | single-shadow | dominant path | +0.256 |
| primes | single-shadow | dominant path | +0.144 |
| natural selection | multi-shadow | entry-point | ~0.000 |
| action potentials | multi-shadow | mid-chain | −0.137 |

### Next

The revised prediction: mid-chain constraints on multi-shadow problems degrade
signal; entry-point constraints do not. Design a constraint for natural selection
that names a mid-chain shadow (e.g. "using the concept of differential mortality")
and test whether it now hurts.
