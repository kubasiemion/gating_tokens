# 03 — Prompt perturbation

## Conjecture

A prompt is a phase-matching device: it simultaneously activates constraint sub-systems
whose shadows are homologous in token space. Small phrasing changes shift the phase
relationship between activated sub-systems, potentially moving the system across a
basin boundary.

**Prediction:**
- Prompts that use phrasing close to derivation contexts in the corpus (textbook
  problem style: "Show that...", "Derive...") produce stronger interference than
  conversational framings ("Explain why...")
- Adding noise ("In simple terms, explain why...") degrades the signal
- Adding constraint ("Using the geometric series, explain why...") sharpens it —
  it pre-selects one shadow, increasing coherence at the cost of excluding others
- The effect is larger near the basin boundary (mechanistic prompts) than deep
  inside a basin (derivation or pure discourse)

**Perturbation set for perpetuity:**
1. `Explain why the present value of a perpetuity is C/r.`  (baseline)
2. `Show that the present value of a perpetuity is C/r.`
3. `Derive the formula for the present value of a perpetuity.`
4. `In simple terms, explain why the present value of a perpetuity is C/r.`
5. `Using the formula for an infinite geometric series, show that the present value of a perpetuity is C/r.`
6. `What is the present value of a perpetuity?`

**Perturbation set for action potentials:**
1. `Explain why action potentials are all-or-nothing events.`  (baseline)
2. `Why are action potentials all-or-nothing?`
3. `Describe the biophysical mechanism that makes action potentials all-or-nothing.`
4. `In simple terms, why are action potentials all-or-nothing?`
5. `Using the concept of positive feedback, explain why action potentials are all-or-nothing.`

## Method

Script: `perturbation.py`
Models: GPT-4o and/or Gemini, 3 runs each
Metric: frac_above, h_start, full_synth_label

## Results

**Date:** 2026-04-04  
**Model:** GPT-4o, T=0.7, 3 runs each, 11 prompts total

### Data

| prompt_key         | frac>0.5 | h_start | synth_P | % reas |
|--------------------|----------|---------|---------|--------|
| perp_baseline      | 0.641    | 0.181   | 0.611   | 67%    |
| perp_show          | 0.874    | 0.223   | 0.934   | 100%   |
| perp_derive        | 0.836    | 0.328   | 0.890   | 100%   |
| perp_simple        | 0.350    | 0.315   | 0.357   | 33%    |
| perp_constrained   | 0.897    | 0.250   | 0.925   | 100%   |
| perp_what          | 0.786    | 0.103   | 0.878   | 100%   |
| ap_baseline        | 0.345    | 0.373   | 0.226   | 0%     |
| ap_why             | 0.320    | 0.398   | 0.195   | 0%     |
| ap_biophysical     | 0.498    | 0.302   | 0.391   | 0%     |
| ap_simple          | 0.278    | 0.345   | 0.194   | 0%     |
| ap_constrained     | 0.208    | 0.437   | 0.144   | 0%     |

### Outcome: asymmetric confirmation

**Perpetuity predictions confirmed:**
- Imperative framing (Show / Derive) → higher scores than baseline ✓
- "In simple terms" → sharp drop (0.350 vs 0.641 baseline) ✓
- Geometric series constraint → highest score (0.897) ✓
- "What is...?" predicted lower, scored 0.786 ✗ — explained by h_start=0.103
  (model answers C/r immediately, then derives; first token maximally pre-constrains
  everything downstream)

**Action potentials: constrained prompt backfired:**
- "Using positive feedback" scored *worst* (0.208, h_start=0.437) — opposite of prediction
- "Biophysical mechanism" scored best (0.498) by a genre signal, not a constraint

### Key finding: constraint helps iff the problem has a single dominant shadow

The geometric series IS the perpetuity derivation — one shadow, one path, complete
determination. Constraining to it removes no other relevant shadow.

Positive feedback is ONE constraint among several in the action potential mechanism
(threshold, voltage-gated channels, inactivation, K⁺ repolarization). Constraining
to positive feedback eliminates the other shadows that are needed for constructive
interference. The constraint breaks the multi-shadow pattern instead of sharpening it.

"Biophysical mechanism" works better because it is a genre signal — it activates the
full mechanistic shadow set without excluding any.

### Derived prediction (testable)

Problems with a unique derivation path respond positively to constraint prompts.
Problems requiring multiple simultaneous shadows for constructive interference respond
negatively. This is a structural property of the problem, not of the model.

Candidate single-shadow problems: any algebraic derivation with one canonical route
(geometric series, integration by parts, Bayes theorem from first principles).

Candidate multi-shadow problems: biological mechanisms, physical phase transitions,
historical causation — anything where the explanation is the convergence of
independent causal lines.
