# shadow_rerun — Constraint direction × orbital geometry

*Stub 2026-04-17 · rerun of window/03_prompt_perturbation + window/04_shadow_structure*

---

## Original finding (2026-04-04)

Prompts that add a constraint to a **single-shadow problem** tighten the classifier
signal. Prompts that add a constraint to a **multi-shadow problem** degrade it — but
only when the constraint names a mid-chain shadow, not an entry-point one.

| problem | type | constraint | Δ frac (GPT-4o) |
|---------|------|-----------|----------------|
| perpetuity | single-shadow | dominant path (geometric series) | +0.256 |
| primes | single-shadow | dominant path (Euclid) | +0.144 |
| natural selection | multi-shadow | entry-point (heritable variation) | ~0.000 |
| action potentials | multi-shadow | mid-chain (positive feedback) | −0.137 |

Measured with the old binary classifier (frac_above, h_start, synth_P). Never
re-examined with carrier_freq instrumentation.

---

## The new question

Does the constraint-direction asymmetry appear in **orbital geometry**?

Specific predictions:
- Single-shadow + dominant-path constraint → tighter orbit (lower speed, lower
  gh_mean), higher wt_frac. The groove is pre-selected; less search needed.
- Multi-shadow + mid-chain constraint → looser orbit (higher speed, higher gh_mean),
  lower wt_frac. The model cannot assemble constructive interference from the
  mid-chain entry point; it searches without committing.
- Multi-shadow + entry-point constraint → neutral. Orbit similar to baseline.

If confirmed: constraint tightness is a prompt-side dial on orbital geometry. The
syntactic density gradient (n78_orbit) would then be one instance of a more general
principle — anything that pre-selects the dominant shadow tightens the orbit.

If falsified (orbit invariant to constraint direction): the old classifier scores
reflected something other than orbital tightness — possibly just early-response
entropy, decoupled from the committed attractor.

---

## Design

**Problems and prompt pairs:**

| problem | baseline | constrained | type |
|---------|----------|------------|------|
| perpetuity | "Explain why the present value of a perpetuity is C/r." | "Using the formula for an infinite geometric series, show that the present value of a perpetuity is C/r." | single-shadow |
| primes | "Explain why there are infinitely many prime numbers." | "Using Euclid's proof by contradiction, show that there are infinitely many prime numbers." | single-shadow |
| action potentials | "Explain why action potentials are all-or-nothing events." | "Using the concept of positive feedback, explain why action potentials are all-or-nothing." | multi-shadow mid-chain |
| natural selection | "Explain why natural selection leads to adaptation." | "Using the concept of heritable variation, explain why natural selection leads to adaptation." | multi-shadow entry-point |

**N:** 20–30 responses per (problem × condition), GPT-4o, T=0.7, max_tokens=600,
top_logprobs=5.

**Metrics:** speed, gh_mean, wt_frac, loops/100t — same pipeline as n78_orbit.

**Analysis:** MW test baseline vs constrained per problem. Primary contrast:
single-shadow (perpetuity + primes) vs mid-chain multi-shadow (action potentials).

---

## Connection to the arc

n78_orbit showed that syntactic density pre-loads sub-sentence verification →
tighter orbits. The shadow constraint mechanism is the prompt-side analogue: a
dominant-path constraint pre-loads the commitment trajectory before the first
response token. Both modulate the orbit through the same channel — reducing the
search phase before the model commits to a groove.

If the orbital effect is confirmed here, the two results can be unified: **anything
that reduces pre-commit search (syntactic density, prompt constraint, formal notation)
tightens the orbit.**

---

## Results

*GPT-4o · 20 responses per condition · 8 conditions · 160 records*

### Per-condition summary

| condition | speed | gh_mean | wt_frac | loops/100t |
|---|---|---|---|---|
| perpetuity_baseline | 0.1537 | 0.3223 | 0.362 | 3.18 |
| **perpetuity_constrained** | **0.1241** | **0.2068** | **0.695** | 2.92 |
| primes_baseline | 0.1464 | 0.2979 | 0.516 | 3.27 |
| primes_constrained | 0.1430 | 0.2726 | 0.723 | 3.30 |
| action_pot_baseline | 0.1495 | 0.4490 | 0.032 | 3.30 |
| action_pot_constrained | 0.1404 | 0.4394 | 0.024 | 3.20 |
| natsel_baseline | 0.1581 | 0.4358 | 0.087 | 3.69 |
| natsel_constrained | 0.1531 | 0.4373 | 0.012 | 3.49 |

### Baseline vs constrained (speed, MW)

| problem | type | base | const | Δ | p | verdict |
|---|---|---|---|---|---|---|
| perpetuity | single | 0.1537 | 0.1241 | −0.030 | **0.000** | TIGHTER |
| primes | single | 0.1464 | 0.1430 | −0.003 | 0.324 | marginal |
| action_pot | multi_mid | 0.1495 | 0.1404 | −0.009 | 0.091 | neutral |
| natsel | multi_entry | 0.1581 | 0.1531 | −0.005 | 0.324 | neutral |

### Baseline vs constrained (gh_mean, MW)

| problem | base | const | Δ | p |
|---|---|---|---|---|
| perpetuity | 0.3223 | 0.2068 | −0.116 | **0.000** |
| primes | 0.2979 | 0.2726 | −0.025 | **0.001** |
| action_pot | 0.4490 | 0.4394 | −0.010 | 0.474 |
| natsel | 0.4358 | 0.4373 | +0.002 | 0.946 |

---

## Interpretation

**Perpetuity** is the clean case. The geometric series constraint pre-selects the
dominant shadow completely: speed −0.030 (p=0.000), gh_mean −0.116 (p=0.000),
wt_frac 0.36→0.69. The orbit snaps from shallow_vacuum-adjacent into wired_tight.
The groove was always there; the constraint just opens the door directly.

**Primes** shows the effect in gh_mean (−0.025, p=0.001) and wt_frac (0.52→0.72)
but not speed. Euclid's proof is already the dominant shadow in the baseline —
the model finds it most of the time unprompted. Less room to tighten. The constraint
adds certainty at the attractor depth without dramatically changing the search dynamics.

**Action potentials** prediction was *looser*; result is marginally tighter (p=0.09)
or neutral. Both conditions sit in shallow_vacuum (wt_frac ~0.03) — no groove either
way. The mid-chain constraint does not break the orbit; it also cannot create one.
The original N=3 "loosening" was noise. Revised: mid-chain constraint on a
multi-shadow problem is inert, not destructive.

**Natural selection** is flat across all metrics (p=0.32–0.95). Entry-point
constraint is inert. Confirmed.

### Updated principle

The constraint-direction asymmetry replicates but is narrower than the original
finding suggested. The clean result: **dominant-path constraints on single-shadow
problems tighten the orbit by pre-loading the groove.** Multi-shadow problems
(whether mid-chain or entry-point constraint) are unaffected — the model cannot
assemble constructive interference from a single entry point when multiple
independent causal lines are required.

The action potential "loosening" from 2026-04-04 (N=3) was a small-sample artifact.
The orbital mechanism is asymmetric but not bidirectional: constraints can tighten,
but cannot loosen below the natural baseline.

### Connection to the arc

Perpetuity constrained (speed=0.124, gh_mean=0.207) is approaching the n78_orbit
Polish value (speed=0.118, gh_mean=0.210). The mechanism converges: syntactic density
(Polish morphology) and prompt constraint (geometric series) both reduce pre-commit
search by pre-loading verification structure before the response begins. Different
levers, same orbital effect.

---

## Files

```
README.md               this file
harvest_shadow.py       harvest GPT-4o responses for 8 conditions
run.py                  compute orbital metrics, baseline vs constrained MW tests
responses_shadow.jsonl  160 records (20 × 8 conditions)
results_shadow.jsonl    per-response metrics
```
