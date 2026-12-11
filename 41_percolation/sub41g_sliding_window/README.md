# Sub-41g — Sliding Window: Is the Local Context Sufficient After Fossilization?

*Pre-registered 2026-06-15. Motivated by the symbolic-dynamics interpretation of
sub41f results: sub41e established that h1/h7 in L4 attend 10-15 tokens back (1-2
lines) with r=1.000 after fossilization. If this constitutes a sliding block code
with a finite window, the model should be able to continue counting from any position
given only k≈15 tokens of context, without the beginning of the sequence.*

---

## The question

After fossilization (step4000), L4h1/h7 are local recency heads (offset 10-13 tokens,
r=1.000). This matches the symbolic dynamics picture: the counting sequence is a sofic
shift with a local transition rule (n → n+1), and 1-2 preceding lines contain
sufficient context to determine the next symbol.

L4h5 (the global anchor, sub41f) attends to position 3 of the full sequence — the
first "." in seqB. In a truncated window, position 3 contains different content (not
the sequence-opening period). If h5 is load-bearing, truncated-context performance
should degrade. If the local window (h1/h7) is sufficient by itself, truncated
performance should match full-context performance regardless of h5's anchor.

The carry at 999→1000 is the hardest test: it requires coordinating digit changes across
the full number representation. If the sliding window covers this (all the cascading 9s
are within 1-2 lines of context), the window is truly sufficient. If not, carries need
more context than flat counting.

**Primary metric**: H at the period token in "State is N." — specifically
`-log P(" Incre" | context)` — as a function of context window size k (tokens).

SeqB token structure: 12 tokens/line for most N; 11 for N=999 (since "1000" is one
token). The period "." at "State is N." is always the 4th token in the line.

---

## Pre-registered predictions

**G1 (window sufficiency, step4000, non-carry):**
For N=950: H(k=20, step4000) < H(full, step4000) + 0.5 nats. Twenty tokens of context
(≈1.5-2 lines) is enough for the model to be nearly as confident as with full context.

**G2 (window insufficiency, step1000, non-carry):**
For N=950: H(k=20, step1000) > H(full, step1000) + 1.0 nat. Before fossilization the
window is not specialized; the model needs broader context to maintain low uncertainty.

**G3 (carry hardness at short context):**
For step4000: H(N=999, k=20) > H(N=950, k=20). The structural carry at 999→1000
requires more context than flat counting — it is not covered by the 20-token window
the way flat increments are.

**G4 (carry vs non-carry at full context):**
For step4000: H(N=999, full) ≈ H(N=950, full). With complete seqB context, the model
is equally confident at the carry and at flat counting. The carry only increases
difficulty at short context (G3), not at full context.

**G5 (convergence rate comparison):**
The window size k* at which H(k, step4000) first enters the "converged" band
(H_full + 0.5 nats) is smaller for non-carry (G1 predicts k*≤20) than for carry
(G3 predicts k*>20).

**G6 (post-carry recovery):**
H(N=1000, k=20, step4000) is close to H(N=950, k=20, step4000). After the carry
completes, the model returns to low uncertainty with a short window.

---

## Design

- Model: Pythia-70M (fossilization established; h5 anomaly is 70M-specific)
- Checkpoints: step1000, step4000, step143000
- Probe positions: N ∈ {950, 997, 998, 999, 1000}
  - 950: non-carry, mid-sequence
  - 997, 998: pre-carry approach
  - 999: structural carry (depth-3, 999→1000)
  - 1000: post-carry
- Window sizes k (tokens): [4, 8, 12, 16, 20, 30, 50, full]
  - k=12 ≈ 1 preceding line; k=24 ≈ 2 lines
  - "full": all tokens from position 0 to the probe

Context construction: for window k and probe at position t,
feed ids[max(0, t-k) : t+1]; compute -log P(ids[t+1] | context).
The model sees k tokens of context ending at the probe period; next token is " Incre".

No attention extraction needed — H from logits alone is sufficient for all predictions.

---

## Open question: h5 anchor in truncated windows

For a window of k=12 starting at the beginning of the preceding line, position 3 in
the truncated window is still "." (the period at the end of "State is N-1."). h5
re-anchors to a period, just not the first period of seqB. Whether this re-anchored
information is equivalent to the original anchor — or whether h5 is simply redundant
and the local window carries the computation without it — cannot be determined from H
values alone. Activation patching (zero h5's output, measure H degradation) would be
the direct test.

---

## Files

```
sub41g_sliding_window/
    README.md              — this file
    sliding_window.py      — script
    results/
        sliding_window.json    — H values per (step, probe_N, window_k)
```

---

## Results

*Run 2026-06-15. Device: CUDA. Model: Pythia-70M. Checkpoints: step1000, step4000,
step143000. Probe positions: N ∈ {950, 997, 998, 999, 1000}.*

### H at probe positions

```
              N    k=4    k=8   k=12   k=16   k=20   k=30   k=50   full
step1000    950  10.17   9.50   8.24   7.67   5.96   5.25   4.95   3.74
step1000    997  10.46  10.76  10.28   8.65   5.38   5.04   4.95   4.04
step1000    999  10.22   9.88   8.78   8.11   6.35   6.22   5.55   4.07
step1000   1000   9.64   9.11   7.55   5.87   6.14   5.78   5.96   4.26

step4000    950  11.43  12.14   5.32   2.33   3.30   1.59   0.85   0.19
step4000    997  12.57  13.35  11.28   3.75   2.58   1.08   1.12   0.19
step4000    998  11.97  12.92  10.90   3.91   2.72   1.13   1.11   0.21
step4000    999  11.61  12.21   4.57   1.86   2.87   1.26   0.75   0.25
step4000   1000   9.77  10.27   4.98   1.74   2.56   1.73   0.86   0.22

step143000  950  11.93  11.28   4.64   2.69   2.87   1.66   0.51   0.21
step143000  997  11.09  12.49   9.07   3.12   2.25   0.64   0.55   0.16
step143000  999  12.95  11.76   5.80   3.85   3.62   1.14   0.52   0.09
step143000 1000  10.40   9.81   4.81   2.60   1.98   1.03   0.90   0.12
```

### Convergence k* (first k where H_trunc < H_full + 0.5)

```
            step1000   step4000   step143000
N=950:         >50        >50          50
N=997:         >50        >50          30
N=998:         >50        >50          50
N=999:         >50         50          50
N=1000:        >50        >50         >50
```

### Prediction verdicts

| Label | Status | Notes |
|---|---|---|
| G1: step4000, N=950, H(k=20) < H(full) + 0.5 | **NOT CONFIRMED** | H(k=20)=3.30, H(full)=0.19, Δ=+3.11 |
| G2: step1000, N=950, H(k=20) > H(full) + 1.0 | **CONFIRMED** | Δ=+2.23 |
| G3: step4000, H(N=999, k=20) > H(N=950, k=20) | **NOT CONFIRMED** | N=999 H=2.87 < N=950 H=3.30 |
| G4: |H(N=999, full) - H(N=950, full)| < 1.0 | **CONFIRMED** | Δ=0.06 |
| G5: k* for N=950 < k* for N=999, step4000 | **NOT CONFIRMED** | both >50 (N=999 just hits 50) |
| G6: |H(N=1000, k=20) - H(N=950, k=20)| < 1.0 | **CONFIRMED** | Δ=0.74 |

3/6 confirmed. G1, G3, G5 not confirmed; all three productively so. The most
important finding was not pre-registered (see Finding 1).

### Findings

#### Finding 1: Non-monotone H at step4000 — partial-line context is actively harmful

At step4000, H *increases* from k=4 to k=8 for every probe position:

| N | k=4 | k=8 | Δ(4→8) |
|---|---|---|---|
| 950 | 11.43 | 12.14 | +0.71 |
| 997 | 12.57 | 13.35 | +0.78 |
| 998 | 11.97 | 12.92 | +0.95 |
| 999 | 11.61 | 12.21 | +0.60 |
| 1000 | 9.77 | 10.27 | +0.50 |

Then H drops sharply at k=12 (for N=950, 999, 1000) or k=16 (for N=997, 998). At
step1000, H is roughly monotone — more context always helps.

Interpretation: the model at step4000 has learned to process complete lines as atomic
units. A partial line (k=8 reaches halfway into the preceding line) provides context
the model cannot cleanly parse, because it doesn't have the start of that line. This
is actively more confusing than having no preceding line at all (k=4 = just "State is
N." without any history).

This is the window-alignment signature. The transition rule the model has compiled
expects complete "State is N. Incrementing to N+1.\n" units. Fragments disrupt it.
At step1000, no such alignment exists — the model uses whatever history is available
diffusely, so partial context is still better than less context.

#### Finding 2: G1 not confirmed — the sliding window is necessary but not sufficient for full confidence

H_full at step4000 is very low (0.19-0.25 nats) — the model is near-certain with the
complete 1545-token seqB. Even at k=50 (≈4 preceding lines), H is still 0.75-1.12
nats — roughly 4× higher uncertainty than full context. Convergence to H_full + 0.5
is not reached by k=50 for any non-carry probe at step4000.

The 1-line window (k≈12) is sufficient for the model to FIND the right answer (H
drops from ~12 to ~4-5, and " Incre" is likely the top prediction). But full
confidence — near-certainty about the next token — requires the complete prior
context. The sliding block code handles the transition; global context handles
calibration.

This is consistent with h5's role: the first-gate-token anchor (position 3 of the
full sequence) is not needed for finding the transition, but contributes to the
confidence calibration available only in the full-context case.

#### Finding 3: G3 productively not confirmed — carry-adjacent numbers are easier at short context

At k=20, step4000:

| N | H(k=20) |
|---|---|
| 950 (flat) | 3.30 |
| 997 (pre-carry) | 2.58 |
| 998 (pre-carry) | 2.72 |
| 999 (carry) | 2.87 |
| 1000 (post-carry) | 2.56 |

The 999→1000 carry and its approach (997, 998) are ALL *easier* than flat mid-sequence
counting at limited context. The prediction had it backwards.

Why: the carry window is the most salient structural event in seqB. The numbers 997,
998, 999 form a distinctive pre-transition pattern that the model has specifically
learned to recognise — perhaps because the sequence up to 999 and the resolution at
1000 are the events the training signal most strongly rewards. With limited context,
distinctive landmarks are easier to predict than featureless mid-sequence positions.

The approach to the carry (N=997, N=998) also show delayed window alignment: k=12
gives H≈11 (no drop), k=16 gives H≈3.75. Their lines are longer (13 tokens vs 12 for
N=950) so k=12 starts mid-preceding-line and k=16 first reaches a line boundary.
The alignment effect generalises to line-length variation across the sequence.

#### Finding 4: The effective unit is a complete line, not a token count

The k* (convergence to H_full + 0.5) is not a fixed token count but depends on the
line length of the probe's preceding context:

- N=950 (12-token lines): big H drop at k=12
- N=997/998 (13-token lines): big H drop at k=16
- N=999/1000 (11-token lines): big H drop at k=12

In each case, the drop coincides with k ≈ (length of one preceding line). The model's
transition rule requires exactly one complete preceding line; the token count of that
line is not fixed (it depends on how the specific numbers tokenise).

The symbolic dynamics picture therefore needs a refinement: the sliding window operates
over LINES (complete "State is N. Incrementing to N+1.\n" units), not over raw tokens.
The block code window is k=1 line, but that line's token length varies.

### Interpretation

The symbolic dynamics / sliding block code framing is confirmed in structure but needs
refinement in scale:

1. **The window exists and is line-aligned.** The non-monotone profile (k=8 worse than
   k=4, drop at k=line-length) is the direct fingerprint of a learned line-boundary
   parsing structure. At step1000 this structure does not exist; it develops in the
   fossilization window.

2. **The window is 1 line, not 1-2 lines as predicted.** A single complete preceding
   line provides the transition context. Beyond that, additional lines provide confidence
   calibration (H continues to decrease) but not a qualitatively different answer.

3. **Full confidence requires full context.** H_full = 0.19 vs k=50 H = 0.85 for N=950
   at step4000. The model is more confident with the full 1545-token context than with
   any truncated window. This is the role the global-context heads (h5 anchor, long-range
   tick-token attention) play: not providing the answer, but calibrating certainty about it.

4. **The carry is not an exception.** Contrary to G3, the structural carry at 999→1000
   is easier with limited context than flat counting. Salient structural events are more
   compressible in limited context than featureless mid-sequence positions. This suggests
   the fold geometry specifically represents the carry as a highly constrained event
   (narrow high-H gate, fast committed-run), and this constraint is recoverable from 1
   preceding line.

### What this leaves open

**h5 load-bearing test.** Finding 2 suggests the gap between 1-line-context H and
full-context H is where h5 contributes. If h5 is zeroed out during the full-context
forward pass, does H at gate tokens rise to approximately the k=12 level? This would
confirm h5 is the confidence-calibration signal. Activation patching would test it
directly.
