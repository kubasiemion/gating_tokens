# Sub-experiment Q — Gate Severity vs Semantic Distance Regression

## Question

Does gate severity (peak surprisal H_peak) scale with the semantic distance between the
context before the gate and the context after it?

## Motivation

Fable 5 audit (2026-06-10): "the gem prediction" from tree geometry. If the embedding
space is a hyperbolic tree — strata arranged like leaves on branching stems — then crossing
from one stratum to another requires traversing the stem. Semantically distant strata share
only a deep common ancestor; nearby strata share a near ancestor. Tree geometry predicts
that gates between distant strata are harder (higher H_peak, longer dwell) than gates
between nearby strata. Hub-and-spoke geometry predicts no correlation: all strata connect
directly to the hub, so all crossings are equally hard.

## Pre-registered predictions

1. **Primary**: Pearson r(H_peak, semantic_distance) > 0, p < 0.05  → tree geometry
   **Null**:    r ≈ 0                                                → hub-and-spoke
2. **Secondary**: T1 gates (approach, post-peak H stays high) occur at larger semantic
   distances than T2 gates (resolved crossing, post-peak H drops). Rationale: if a
   crossing is too large to resolve in one step, it produces an approach gate.

## Method

- Gate detection: identical to Sub-M (θ_gate=0.5, θ_prom=0.3; T1: post-peak H > 0.40;
  T2: post-peak H < 0.15; window [+5, +15])
- For each gate at position t in a GPT-4o text:
  - Take W token strings before gate: `token_strs[t-W : t]`
  - Take W token strings after gate:  `token_strs[t+1 : t+1+W]`
  - Re-encode with Pythia tokenizer; look up Pythia-70M step143000 embedding matrix (50304×512)
  - Compute mean embedding per window; cosine distance = 1 − cos(before, after)
- Filter: H_peak > 20 excluded (OpenAI API clamps logprob at −9999 for near-zero prob
  tokens; these are artifacts, not discourse surprises)
- logprob/token mismatch entries skipped (same as Sub-M: variable offset −268 to +21)
- Source: classify_compare_log.jsonl (74 entries) + classify_compare_flash_log.jsonl (10)
- Window sensitivity: W = 10, 15, 20 tokens

## Results (2026-06-10, N=6023 gate events)

### Primary regression: r(H_peak, sem_dist)

| W  | N    | r      | p         | verdict           |
|----|------|--------|-----------|-------------------|
| 10 | 6023 | +0.004 | 7.4e-01   | NOT CONFIRMED     |
| 15 | 6023 | +0.017 | 2.0e-01   | NOT CONFIRMED     |
| 20 | 6023 | +0.025 | 5.5e-02   | NOT CONFIRMED     |

r ≈ 0 at all window sizes. The primary tree prediction is falsified.

### H_peak decile vs sem_dist (W=15, representative)

| decile | H range         | n    | sd_median |
|--------|-----------------|------|-----------|
| D1     | [0.00, 0.63)    |  603 | 0.4529    |
| D2     | [0.63, 0.77)    |  602 | 0.4538    |
| D3     | [0.77, 0.91)    |  602 | 0.4622    |
| D4     | [0.91, 1.07)    |  602 | 0.4578    |
| D5     | [1.07, 1.25)    |  602 | 0.4491    |
| D6     | [1.25, 1.47)    |  603 | 0.4632    |
| D7     | [1.47, 1.75)    |  602 | 0.4642    |
| D8     | [1.75, 2.14)    |  602 | 0.4604    |
| D9     | [2.14, 2.83)    |  602 | 0.4595    |
| D10    | [2.83, ∞)       |  603 | 0.4635    |

Completely flat. No monotone relationship. Range = 0.0151 across deciles vs median = 0.459.

### Secondary: T1 vs T2 semantic distance

| W  | T1 n | T1 sd_mean | T2 n | T2 sd_mean | MW p       | verdict   |
|----|------|------------|------|------------|------------|-----------|
| 10 | 3040 | 0.5698     |  877 | 0.5377     | 2.0e-08    | CONFIRMED |
| 15 | 3040 | 0.4665     |  877 | 0.4336     | 1.1e-11    | CONFIRMED |
| 20 | 3040 | 0.3933     |  877 | 0.3651     | 5.8e-14    | CONFIRMED |

T1 gates occur at consistently larger semantic distance than T2 gates (MW p < 0.05,
robust across all three windows). Effect size: ~3 percentage points absolute. Confirmed
but very small.

### Control

r(pre_H, H_peak) = +0.135 to +0.166, p < 1e-25. Gates in high-H context have slightly
higher peaks — trivial: rare/uncertain text regions produce higher surprisal at all tokens.
This does not confound the sem_dist analysis (pre_H and sem_dist are independent predictors;
adding both to a regression leaves r_sem_dist unchanged).

## Findings

### Finding 1: Gate severity is independent of semantic distance (primary prediction FALSIFIED)

r ≈ 0 at all windows. The H_peak of a gate event tells us nothing about how semantically
distant the before-gate context is from the after-gate context. The decile table confirms
this is not a nonlinear effect hiding behind Pearson r — the sem_dist distribution is flat
across the entire H_peak range.

The tree geometry prediction "harder gate = farther stratum" does not hold in this corpus.

### Finding 2: T1/T2 classification weakly reflects semantic distance

T1 gates (approach, post-peak uncertainty persists) occur at slightly larger semantic
distance than T2 gates (committed crossing, uncertainty resolves). Difference ≈ 3%; MW
p < 1e-8 and shrinks further at wider windows. This is the only significant effect in
the analysis.

This is consistent with a weak version of the tree picture: when the semantic jump is
marginally larger, the model is more likely to stall in approach mode rather than commit.
But the effect is so small that it cannot sustain the strong version of the prediction.

### Interpretation: Why the primary prediction fails

Three non-exclusive explanations:

**A. Measurement noise.** Mean embedding over W GPT-4o–tokenised tokens, re-encoded by
Pythia, is a coarse semantic distance measure. A single function word ("the", "of") in the
window strongly deflates the before/after centroid distance. If gates preferentially land
on low-information tokens (articles, punctuation), the measured sem_dist for the
surrounding context may be systematically depressed and noisy. This is a limitation of the
current analysis, not a clean falsification of tree geometry.

**B. Gate events are not domain crossings.** The top high-H gates ("zarówno", "często",
"omy", "-") include Polish tokens and morphological fragments — likely out-of-distribution
low-frequency events, not semantic domain boundaries. If most gate events are driven by
token rarity / vocabulary mismatch rather than by domain transitions, there is no reason to
expect semantic distance to predict gate severity.

**C. The corpus spans a narrow semantic range.** The classify_compare logs are Q/A
comparisons with constrained content. Inter-stratum crossings in this corpus may be small
and similar in distance regardless of gate severity, leaving no variance for the regression
to find.

### Summary of prediction status

| Prediction | Status |
|---|---|
| r(H_peak, sem_dist) > 0, p < 0.05 | **FALSIFIED** (r≈0 at all W) |
| T1 gates at larger sem_dist than T2 | **CONFIRMED** (weak, 3%, p<1e-8) |
| Flat decile profile (hub-and-spoke null) | **CONSISTENT WITH NULL** |

## Files

- `../subQ_gate_severity_regression.py` — main script
- `results/gate_severity_regression_w10.json` — W=10 events + analysis
- `results/gate_severity_regression_w15.json` — W=15 events + analysis (primary)
- `results/gate_severity_regression_w20.json` — W=20 events + analysis
