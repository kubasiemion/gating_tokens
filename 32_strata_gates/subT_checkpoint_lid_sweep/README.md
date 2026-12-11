# Sub-experiment T — Gate × Zone LID Across Training Checkpoints

## Question

Does the residual-stream LID compression signature at gate tokens emerge during training,
and if so, when — relative to the Phase 2 crease geometry and Phase 3 Q/K crystallization?

Sub-S (Pythia-70M step143000) found that gate tokens have lower whitened TwoNN LID than
non-gate tokens in all zones at L6 (ratios 0.764–0.810). This is a single snapshot.

Sub-T tracks how that ratio evolves across training. Under the fold hypothesis:
at step0 (random init) there is no fold, so gate/non-gate LID should be equal.
As the fold geometry builds (Phase 2, step256–4000), the compression signature should
appear — gate crossings becoming geometrically cheaper as the crease pre-scores the path.

## Pre-registered predictions

| Label | Prediction | Falsification |
|---|---|---|
| PT1 | step0 L6 ratios ≈ 1.0 across all zones (no fold, no signal) | any ratio < 0.90 at step0 |
| PT2 | SW ratio drops below 1.0 by step4000 (fold established) | SW ratio ≥ 1.0 at step4000 |
| PT3 | SW gate concentration emerges: step0 ≈ other zones; step4000 elevated | SW frac < 1.5× others at step4000 |

## Method

- Model: Pythia-70M, checkpoints step0 / step64 / step1000 / step4000 / step143000
- Zone map: **fixed** from Sub-I `token_geography_step143000.json` — same token populations
  at every checkpoint; measures whether boundary/interior tokens show different signatures
  at different training stages
- Gate detection: find_peaks on teacher-forcing surprisal H, height≥0.5, prom≥0.3
- Whitening: per-layer z-score on full-layer distribution (all zones, gate+nongate)
  computed fresh at each checkpoint — captures that checkpoint's own activation geometry
- TwoNN: k=4, up to 3000 vectors per (zone, gate_status, layer)
- Corpus: 84 GPT-4o completions (same as Sub-N/R/S)

## Results (2026-06-11, CUDA, 84 texts, ~5s per checkpoint)

### Summary table: gate/non-gate LID ratio at L6 and SW gate fraction

| checkpoint | SW ratio | middle ratio | interior ratio | SW gate frac |
|---|---|---|---|---|
| step0      | 0.967 | 0.959 | 1.030 | 0.265 |
| step64     | 1.027 | 0.843 | 1.028 | 0.439 |
| step1000   | 1.038 | 0.915 | 0.894 | 0.456 |
| step4000   | 0.982 | 0.824 | 0.695 | 0.430 |
| step143000 | 0.810 | 0.810 | 0.764 | 0.425 |

## Findings

### Finding 1: PT1 CONFIRMED — step0 is near-uniform

At step0: SW=0.967, middle=0.959, interior=1.030. All ratios within 4% of 1.0.
Gate fraction is also near-uniform across zones: SW=0.265, middle=0.274, interior=0.279.
Random init shows no compression signature and no gate concentration — a clean baseline.

### Finding 2: PT3 CONFIRMED but timing is Phase 1, not Phase 2

SW gate concentration jumps from 0.265 (step0) to 0.439 (step64) — at the Phase 1
behavioral collapse, before any crease geometry exists in L0 (Sub-D: L0 isotropy still
0.82 at step64, crease forms step256–4000). The model learns WHERE to gate (at SW tokens)
during Phase 1. The geometric structure that makes gating efficient comes later.

At step64 the SW ratio is 1.027 — gate tokens at SW positions have *higher* LID than
non-gate SW tokens. The model is concentrating gates at SW positions but the fold hasn't
been built yet: the crossings are geometrically expensive.

### Finding 3: PT2 FALSIFIED for SW, CONFIRMED for interior

At step4000: interior ratio = 0.695 (strong compression), SW ratio = 0.982 (near 1.0).

The fold hypothesis predicted the compression would appear first in the SW zone (boundary
tokens, where the crease is). The data shows the opposite: interior tokens are the first
to show strong compression at gate positions, coinciding with Phase 2 crease formation.

SW compression only reaches its minimum (0.810) by step143000 — Phase 3, when Q/K
matrices crystallize. The two zones compress on different schedules.

### Finding 4: Two-phase compression, zone-selective

The compression signature splits cleanly by zone and phase:

**Phase 2 (step1000–4000) — interior zone:**
Interior gate/non-gate ratio: 1.030 → 0.894 → 0.695. The crease in the L0 embedding
table (Sub-D/E: bnd_align peak at step4000) is concurrent with interior gate tokens
becoming geometrically cheaper. Interior tokens deep in semantic strata are the first
to benefit from fold geometry — their gate crossings compress when the strata crystallize.

**Phase 3 (step4000–143000) — SW zone:**
SW gate/non-gate ratio: 0.982 → 0.810. SW compression tracks the Q/K crystallization
wave (Sub-B/160M: effective rank collapse in L3–L5 between step32000 and step143000).
Switchboard tokens (the syntactic mediators of gate events) become cheaper to cross
only after the attention mechanism has crystallized the fold directions.

### Finding 5: Middle zone shows Phase 1 drop

Middle ratio drops from 0.959 (step0) to 0.843 (step64), then partially recovers
before falling again. The Phase 1 behavioral collapse affects the middle zone residual
geometry earliest — consistent with middle tokens being the manifold frontier (Sub-L:
highest local LID at step143000), and the model reorganizing around them first.

## Interpretation

The sequence is:
1. **Phase 1 (step64):** Model concentrates gates at SW tokens (behavioral). SW gate
   crossings are not yet cheap — LID ratio briefly above 1.0 at SW. The model knows
   where to gate before it has built the geometry to gate efficiently.

2. **Phase 2 (step1000–4000):** L0 crease geometry forms. Interior gate crossings compress
   (ratio 1.03 → 0.695). The strata crystallize and gate tokens in domain interiors
   get cheaper to navigate — the fold works first for within-domain transitions.

3. **Phase 3 (step4000–143000):** Q/K matrices crystallize. SW gate crossings compress
   (ratio 0.982 → 0.810). Cross-domain transitions, mediated by syntactic boundary
   tokens, become cheaper as the attention mechanism learns to exploit the pre-scored
   fold directions. The geometric efficiency catches up to the behavioral routing.

This is consistent with Sub-G's finding that Phase 1 updates pre-seed the crease
directions (2× baseline), Phase 2 builds them (3× baseline), and Phase 3 uses them.
The residual-stream compression visible here is the inference-time signature of each
phase's geometric work.

## Prediction status

| Prediction | Status |
|---|---|
| PT1: step0 ratios ≈ 1.0 | **CONFIRMED** (0.959–1.030, within 4% of 1.0) |
| PT2: SW ratio < 1.0 by step4000 | **FALSIFIED** (0.982 at step4000; interior shows it at 0.695) |
| PT3: SW gate concentration emerges by step4000 | **CONFIRMED** (but Phase 1, not Phase 2: step64 = 0.439 vs step0 = 0.265) |

## Files

- `../subT_checkpoint_lid_sweep.py` — main script
- `results/subT_step{0,64,1000,4000,143000}.json` — per-checkpoint results
- `results/subT_all_checkpoints.json` — combined
