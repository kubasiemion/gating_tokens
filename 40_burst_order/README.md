# Experiment 40 — Burst Order × Carry Depth × Model Size

*Run 2026-06-12. Instrument: lib32 D12 detect_gates + detect_bursts.*

## Motivation

Exp 36 established that depth-3/4 decimal carries produce high H (5–10 nats) while
depth-1/2 are solved (H ≈ 0.07–0.11 nats). lib32 D12 adds `detect_bursts()` to
measure gate multiplicity. The gate-doubling conjecture: deep carries should produce
burst gates (order ≥ 2) while solved carries produce a single gate or none.

No GPU needed — this experiment reads Exp 36 teacher-forced H traces (tf_*.json).

## Mechanism (discovered from H trace inspection before running)

The counting template is:
```
State is 999. Incrementing to 1000.
State is 1000. Incrementing to 1001.
```

The new number ("1000") appears **twice** within 5 template tokens of each other:
1. **Gate 1** (T+0): surprisal at "1000" in "Incrementing to **1000**"
2. **Gap**: ".", "\n", "State", " is" = 5 tokens
3. **Gate 2** (T+5): surprisal at "1000" in "State is **1000**"

When the carry automaton is absent or partial, both evaluations fire high H —
producing a doublet with gap=5 (within CLOCK_WINDOW=6). The wider analysis window
(PRE_WIN=15, POST_WIN=20) also captures preceding template repetitions, so the
reported burst order is higher than the core doublet order.

## Pre-registered predictions

| Label | Prediction | Falsification |
|---|---|---|
| P40_1 | depth-1/2 at 70M → no gate (below_threshold) | any gate detected |
| P40_2 | depth-3 at 14M/31M/70M → burst order ≥ 2, is_valid=True | order=1 or is_valid=False |
| P40_3 | depth-3 at 160M → burst order=1 (partially solved, rank-2 from Exp 36) | order ≥ 2 |
| P40_4 | intra-burst gaps ≤ CLOCK_WINDOW=6 at valid bursts | majority of gaps > 6 |
| P40_5 | depth-4 order ≥ depth-3 order at same model | depth-4 order < depth-3 |

## Results

### Burst order table

| model       | depth | H_first | order | valid | gaps                      | clock | status           |
|-------------|-------|---------|-------|-------|---------------------------|-------|------------------|
| pythia-70m  |   1   |  0.114  |   0   | —     | —                         | —     | below_threshold  |
| pythia-70m  |   2   |  0.065  |   0   | —     | —                         | —     | below_threshold  |
| pythia-14m  |   3   |  6.672  |   8   | True  | [5, 6, 2, 3, 7, 2, 3]   | True  | burst            |
| pythia-31m  |   3   |  4.469  |  10   | True  | [2, 5, 4, 2, 5, 2, 2, 3, 5] | True | burst         |
| pythia-70m  |   3   |  5.042  |   6   | True  | [5, 6, 5, 6, 6]          | True  | burst            |
| pythia-160m |   3   |  1.241  |   1   | False | —                         | —     | ragged_burst     |
| pythia-70m  |   4   | 10.166  |   4   | True  | [5, 6, 6]                | True  | burst            |
| pythia-160m |   4   |  6.461  |   1   | False | —                         | —     | ragged_burst     |

### Gate offsets and H peaks (70M depth-3, seqB)

```
offset:   -11    -6     0    +5   +11   +17
H_peaks:  3.15  4.04  5.04  5.03  3.48  2.21
```

The burst is a SEQUENCE OF DOUBLETS, not a single pair. Each number in the
counting sequence near the carry appears twice in the template at gap≈5-6:
- Doublet at T-11,T-6: evaluation of "999" (the number just before the carry)
- Doublet at T+0,T+5:  evaluation of "1000" (the carry itself) ← core
- Doublet at T+11,T+17: evaluation of "1001" (the number after the carry)

**The periodicity**: the template token period is ~5-6 tokens per number occurrence.
The gaps in the burst (5, 6, 5, 6, 6) match this period precisely. All gaps ≤ CLOCK_WINDOW=6.

## Prediction verdicts

| Prediction | Status | Notes |
|---|---|---|
| P40_1: depth-1/2 → no gate | **CONFIRMED** | H_first << THETA_GATE for solved carries |
| P40_2: depth-3 at 14M/31M/70M → order ≥ 2 | **CONFIRMED** (but order=6–10, not 2) | Window captures multiple template repetitions |
| P40_3: depth-3 at 160M → order=1 | **CONFIRMED** | Second evaluation H=0.138 < THETA_GATE |
| P40_4: gaps ≤ CLOCK_WINDOW | **CONFIRMED** | 96% of valid gaps ≤ 6; gaps = 5,6 dominate |
| P40_5: depth-4 order ≥ depth-3 | **NOT CONFIRMED** | depth-4 order=4 < depth-3 order=6 (window effect) |

## Findings

### Finding 1: Burst order reflects automaton state, not carry depth directly

The burst order (6–10 for depth-3, 4 for depth-4) is governed by **how many
numbers near the carry are themselves confusing to the model**. For seqB (900→1020),
the numbers 997–1001 all trigger elevated H because the model can't resolve any
number near the carry boundary. For seqC (9900→10020), only the immediate carry
position has elevated H in the pre-window — because the approach (9997, 9998, 9999)
doesn't involve prior minor carries in the same template window.

P40_5 is NOT confirmed because of this window asymmetry, not because depth matters less.

### Finding 2: 160M shows order=1 — partial automaton suppresses the second gate

At 160M, the first evaluation of "1000" fires H=1.241 (gate detected). The second
evaluation in "State is 1000" fires H=0.138 — below THETA_GATE=0.5. The 160M model
is more confident about "1000" the second time it sees it (it has one more token of
context confirming the carry). This matches Exp 36: 160M has rank-2 margin=-0.500 at
depth-3 — almost-solved, coherence building begins earlier, and the confirmation gate
is suppressed relative to 14M/31M/70M.

### Finding 3: Gap=5 is template-determined, not token-clock from digit propagation

All dominant gaps are 5 or 6 tokens — exactly the number of template tokens between
the two occurrences of each number (".\nState is " = 5 tokens). This is NOT the
3-token clock predicted by the digit-propagation burst model. It is the template
evaluation clock: the model evaluates each number at two template positions, and
the gap between evaluations is fixed by the template structure.

The template-evaluation doublet is still a genuine two-stage process:
1. First evaluation: unconditional prediction from prior context ("what comes after 999?")
2. Second evaluation: confirmation from the new state ("what is the current state?")

Both stages high-entropy when the carry is unsolved; the second stage suppressed
(lower H or below threshold) when the carry is partially learned (160M).

### Finding 4: The signal quality hierarchy matches Exp 36

Valid bursts (is_valid=True): 14M, 31M, 70M at depth-3.
No valid burst (is_valid=False or order=1): 160M at depth-3 and depth-4.

This matches the Exp 36 three-population picture:
- 14M/31M/70M: absent or partial automaton → many confused evaluations → high-order burst
- 160M: partially-built automaton → first evaluation uncertain, second partially resolved → order=1
- (hypothetical 410M+): fully built → no gates at depth-3 → order=0

### Finding 5: Pre-carry elevated H is from neighboring minor carries, not approach ramp

The pre-window gates (T-11, T-6 at depth-3) have H_peaks of 3–4 nats — almost as high
as the main carry. These are the evaluations of "999" in the preceding template lines.
The "approach" to the carry is NOT a ramp (Exp 25/32 confirmed this); it is a BURST
from the preceding minor carry doublet. The carry approach window in the old analysis
(approach_width, committed_run) was measuring the tail of the preceding burst.

## Files

- `burst_order.py` — main script
- `results/burst_order.json` — per-carry records with gate offsets and H peaks
