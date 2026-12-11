# Experiment 35 — Dense Checkpoint Overlay

## The question

Exp 34 established causal ordering: induction circuits form (step64→step1000) one
checkpoint window BEFORE the L0 LID cliff (step1000→step4000). But both observations
span single checkpoint windows — the precise timing within each window is unknown.

We have intermediate checkpoints already on disk:
- step128, step256, step512 — inside the induction jump window (step64→step1000)
- step2000 — inside the LID cliff window (step1000→step4000)

This experiment runs both instruments on all 7 dense steps and produces a single
overlay table that resolves the transition timing to ~1 checkpoint window.

## Pre-registered predictions

| Label | Prediction | Falsification |
|---|---|---|
| P35_1 | Induction score jumps (crosses 1.0 nats) before step512 | first crossing ≥ step512 |
| P35_2 | L0 LID at step2000 is substantially below step1000 (>20% of total cliff drop) | LID(step2000) ≈ LID(step1000) |
| P35_3 | The induction jump precedes the LID cliff by ≥ 1 dense checkpoint | they overlap |

P35_3 is the main test: can we confirm the causal gap with finer resolution?

## Method

- Induction score: Olsson-style (same as Exp 34), 500 sequences × 64 tokens, CUDA
- L0 LID: TwoNN on L2-normalised embedding table, 10k subsampled rows (same as Sub-H)
- Checkpoints: step64, step128, step256, step512, step1000, step2000, step4000

## Results (2026-06-11, CUDA, 500 sequences × 64 tokens)

### Dense overlay table

| step | induction | ± | L0 LID | LID drop% |
|---|---|---|---|---|
| step0 † | -0.0001 | — | 137.64 | 0.0% |
| step64 | +0.0003 | 0.0003 | 137.76 | −0.1% |
| step128 | +0.0011 | 0.0011 | 137.28 | 0.3% |
| step256 | +0.0153 | 0.0031 | 139.84 | −1.6% |
| step512 | +0.0763 | 0.0046 | 133.86 | 2.7% |
| **step1000** | **+9.4498** | 0.0189 | **98.67** | **28.3%** |
| step2000 | +10.8624 | 0.0206 | 60.20 | 56.3% |
| step4000 | +10.5536 | 0.0331 | 41.45 | 69.9% |
| step143000 † | +5.7510 | — | 40.58 | 70.5% |

(†) = Exp 34 reference values, not re-measured here.

### LID drop by window

| window | LID drop | % of total cliff |
|---|---|---|
| step64–512 | 137.76 → 133.86, −3.9 | 4.0% |
| **step512→step1000** | **133.86 → 98.67, −35.2** | **36.4%** |
| **step1000→step2000** | **98.67 → 60.20, −38.5** | **39.7%** |
| step2000→step4000 | 60.20 → 41.45, −18.8 | 19.4% |

### Prediction verdicts

| Prediction | Status | Notes |
|---|---|---|
| P35_1: induction crossing before step512 | **FALSIFIED** | Score is ≈0 through step512; jumps to 9.45 at step1000 |
| P35_2: LID(step2000) < LID(step1000) by >20% | **CONFIRMED** | Drop = 38.5 units = 39.7% of total |
| P35_3: induction jump precedes LID cliff by ≥1 checkpoint | **FALSIFIED** | Both transitions are in the step512→step1000 window |

## Findings

### Finding 1: Both transitions are concentrated in a single window (step512→step1000)

The induction score jumps from 0.076 to 9.45 in the step512→step1000 window.
The L0 LID drops from 133.86 to 98.67 in the same window — 36.4% of the total cliff.
There is no measurable gap between the two transitions at this checkpoint resolution.

Exp 34's claim that "induction precedes the LID cliff by 1 checkpoint window" was an
artifact of the sparse checkpoint set (step64, step1000, step4000). With dense
checkpoints, the induction jump and the onset of the LID cliff are co-localised.
The Exp 34 apparent 1-window lead was because step64 came before step1000 (where
both transitions actually happen) and step4000 was the first evidence of the cliff.

### Finding 2: The LID cliff is NOT complete at induction saturation

After step1000 (induction already at 9.45, near-plateau), the LID continues dropping:
- step1000→step2000: −38.5 units (39.7% of total) — largest single window
- step2000→step4000: −18.8 units (19.4% of total)

The induction score is essentially flat from step1000 onward (9.45 → 10.86 → 10.55).
The LID cliff continues for 2 more checkpoint windows after induction saturates.

This is consistent with the retro-adaptive cache story, but the gap runs the other way:
induction circuits SATURATE before L0 consolidation is COMPLETE. The gradient from
induction circuits is available from step1000; L0 takes until step2000–4000 to fully
reorganise along those directions.

### Finding 3: Induction formation is genuinely abrupt (step512→step1000)

Within the dense window, induction goes from 0.076 (effectively zero) to 9.45 in a
single ≈500-step window. This is a >120× jump. The abruptness is real and matches
the Olsson 2022 characterisation of induction circuit formation as a phase transition.

The slight non-zero value at step512 (+0.076, 1.6σ above zero) may represent
precursor induction signal or noise — with the threshold at 1.0 nats, step512 has
no usable induction heads.

### Revised causal picture

```
step64–512:     Phase 1 — no induction, L0 flat. Behavioral collapse (step64)
                not induction-driven (confirmed Exp 34, Finding 2).

step512→1000:   Transition — induction circuits form abruptly AND L0 begins
                to crease simultaneously. Cannot resolve ordering within this
                window at ~500-step checkpoint resolution.

step1000→2000:  Phase 2a — induction saturates, L0 crease continues strongly
                (−38.5 units, the biggest single window). Gradient signal is
                coherent; L0 follows.

step2000→4000:  Phase 2b — L0 crease slows and approaches floor (41.45).
                Induction slightly decreases (phase 3 restructuring begins).

step4000→143000: Phase 3 — Q/K crystallisation. L0 flat. Induction drops
                 further (10.55→5.75) as domain-specific circuits replace
                 raw induction patterns.
```

**What this does not change:** the fold hypothesis is unchanged. The crease
geometry is built in phase 2 by gradients from upper-layer circuits. The dense
measurement refines the timing: induction formation and crease onset are
co-localised in a single ~500-step window; crease consolidation lags induction
saturation by ~1000–2000 additional steps.

## Files

- `dense_overlay.py` — main script
- `results/dense_overlay.json` — per-checkpoint scores
