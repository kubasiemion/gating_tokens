# Sub-experiment S — Gate × Zone × Residual LID (Pythia-70M)

## Question

Do gate events (H-peaks in Pythia-70M's own surprisal trace) concentrate the
residual-stream LID elevation in the **middle zone** of the vocabulary?

Sub-R found that middle-zone tokens (5–25% cross_dist) carry the highest residual
LID throughout inference on Pythia-160M. The prediction was that switchboard tokens
(Q1/SW, most boundary-adjacent) should have the highest LID — this was falsified
in both direction and magnitude.

Sub-S asks whether this middle-zone LID signal is **amplified at gate positions**.
If gates are stratum-transition events, they should manifest geometrically in the
zone where stratum-boundary processing is dynamically active — the middle zone.

## Pre-registered predictions

| Label | Prediction | Falsification |
|---|---|---|
| PS1 | LID(gate, middle) > LID(nongate, middle) at L6 after whitening | ratio ≤ 1.0 for middle at L6 |
| PS2 | Gate/nongate ratio larger in middle than in interior | ratio_interior ≥ ratio_middle |
| PS3 | Absolute gate LID: middle > interior > SW at L6 | interior ≥ middle, or SW ≥ interior |

## Method

- Model: Pythia-70M step143000 (6 layers, d_model=512)
- Zone map: from Sub-I `token_geography_step143000.json` (70M)
  Q1/Q2/Q3/Q4 = frequency quartiles of switchboard; SW = Q1+Q2+Q3+Q4 aggregated
- Gate detection: find_peaks on Pythia teacher-forcing surprisal H[t], height≥0.5, prom≥0.3
  (same parameters as Sub-M, Sub-A)
- Corpus: 84 GPT-4o completions from classify_compare_log.jsonl +
  classify_compare_flash_log.jsonl (same as Sub-N, Sub-R)
- Whitening: per-layer z-score on the full-layer distribution (all zones, gate+nongate)
- TwoNN: k=4, up to 3000 vectors per (zone, gate_status, layer)

## Results (2026-06-11, CUDA, 84 texts, 5s)

### Gate event summary

| Type | Count |
|---|---|
| T1 (approach, post-H high) | 12486 |
| T2 (resolved, post-H low) | 59 |
| unclassified | 479 |

T2 events exist in English text (unlike chess Sub-A where T2=0), but are rare (59 vs 12486 T1).

### Pool sizes at layer 3

| Zone | gate | nongate | gate fraction |
|---|---|---|---|
| SW | 6722 | 9088 | 42.5% |
| middle | 2391 | 8020 | 23.0% |
| interior | 3911 | 13031 | 23.1% |

SW tokens appear at gate positions at ~2× the rate of other zones. Switchboard
tokens concentrate disproportionately at high-surprisal peaks.

### Whitened TwoNN LID: gate | nongate | ratio at L6

| Zone | LID\_gate | LID\_nongate | ratio | verdict |
|---|---|---|---|---|
| SW | 3.63 | 4.48 | 0.810 | — |
| middle | 2.98 | 3.68 | 0.810 | PS1: NOT CONFIRMED |
| interior | 3.19 | 4.17 | 0.764 | — |

### LID by zone × layer (gate tokens only)

| layer | SW | middle | interior |
|---|---|---|---|
| L0 (emb) | 0.06 | 0.11 | 0.12 |
| L1 | 3.72 | 2.07 | 1.92 |
| L2 | 3.26 | 2.32 | 2.40 |
| L3 | 3.32 | 2.45 | 2.49 |
| L4 | 3.94 | 2.67 | 2.78 |
| L5 | 4.09 | 2.75 | 2.91 |
| **L6** | **3.63** | **2.98** | **3.19** |

### Gate/nongate ratio by zone × layer

| layer | SW | middle | interior |
|---|---|---|---|
| L1 | 1.111 | 0.954 | 0.990 |
| L2 | 1.108 | 1.061 | 0.880 |
| L3 | 0.867 | 0.860 | 0.796 |
| L4 | 1.006 | 0.808 | 0.802 |
| L5 | 0.853 | 0.999 | 0.759 |
| **L6** | **0.810** | **0.810** | **0.764** |

## Findings

### Finding 1: PS1 FALSIFIED — gate tokens have lower LID than nongate in all zones

At L6, gate/nongate ratios are: SW=0.810, middle=0.810, interior=0.764. Gate events
are associated with LID compression across all zones, not elevation. This is
consistent with Sub-A (chess: gate ratio 0.927 at convergence) and Sub-R (SW < interior
in residual stream).

### Finding 2: PS2 CONFIRMED (weakly) — middle ratio marginally exceeds interior

ratio_middle (0.810) > ratio_interior (0.764) at L6. The gate/nongate compression is
slightly less severe in the middle zone than in interior. The prediction is technically
confirmed but with both ratios < 1.0, so the "elevation" framing is wrong — this is
a difference in degree of compression, not in direction.

### Finding 3: PS3 FALSIFIED — gate LID ordering is SW > interior > middle

At gate positions, L6 ordering is SW (3.63) > interior (3.19) > middle (2.98). This
inverts both the Sub-R all-token ordering (middle > interior > SW) and the prediction
(middle > interior > SW). At gate positions, SW tokens carry the most residual-stream
geometric richness — they are the most dimensionally active at constraint events,
consistent with switchboard tokens being the syntactic mediators of gate crossings.

### Finding 4: SW concentration at gates (42.5% vs 23%)

Switchboard tokens appear at gate positions at twice the rate of middle/interior tokens.
This is a strong signal: the model's H-peaks are disproportionately located at
syntactic structure tokens (SW zone). Gate events are not uniformly distributed across
the vocabulary — they cluster on the tokens that mediate structural transitions.

### Finding 5: No middle-zone gate amplification

The middle zone was hypothesised to be the "dynamically active" stratum-boundary zone
where gate geometry should be amplified. The data show no such amplification: gate
tokens in the middle zone have lower LID than middle nongate tokens (0.810), and lower
absolute LID than gate SW tokens (2.98 vs 3.63). The middle zone's high LID in Sub-R
reflects properties of non-gate (ordinary) processing, not gate events specifically.

## Prediction status

| Prediction | Status |
|---|---|
| PS1: LID(gate, middle) > LID(nongate, middle) at L6 | **FALSIFIED** (ratio=0.810; gate < nongate) |
| PS2: ratio\_middle > ratio\_interior | **CONFIRMED** (0.810 > 0.764, both < 1.0) |
| PS3: gate LID: middle > interior > SW | **FALSIFIED** (actual: SW > interior > middle) |

## Files

- `../subS_gate_zone_lid.py` — main script
- `results/subS_nall_cuda.json` — full results
