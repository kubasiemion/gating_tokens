# Sub-experiment A — Chess Gate LID

## Question

At gate tokens (H-peak events in the chess model's own surprisal traces), does the residual
stream have higher local intrinsic dimension (TwoNN LID) than at matched non-gate tokens?

Gate events are hypothesised to be stratum transitions — positions where the model spans
multiple constraint subspaces simultaneously and thus has elevated geometric complexity.
The chess model (5M GPT, trained on 2016-01 Lichess annotated games) provides a
deterministic legality automaton × stochastic policy structure not present in English text.

## Pre-registered predictions

1. **Primary:** LID(gate) > LID(non-gate) at L6 (final layer), best checkpoint.  
   Falsification: ratio ≤ 1.0 at L6.
2. **Training trajectory:** ratio grows epoch 5 → 20 ("folding as optimisation").  
   Falsification: ratio flat or decreasing.
3. **T1 vs T2:** LID(T1) > LID(T2) at L6 (approach gates more ambiguous than resolved).  
   Falsification: T2 LID ≥ T1 LID, or insufficient T2 count to test.

## Method

- Model: GPT 5M chess, 6-layer transformer, d\_model=256, vocab=1458 tokens
- Checkpoints: epoch\_005, epoch\_010, epoch\_015, epoch\_020, best (= epoch\_020, val\_ppl=7.6)
- Corpus: 200 games, validation split, avg 63 tokens/game (12,606 token positions total)
- Gate detection: find\_peaks on per-token surprisal H, height≥0.5 nats, prominence≥0.3
- T1 (approach): post-peak H[pos+5:pos+15] mean > 0.40 nats
- T2 (resolved): post-peak H[pos+5:pos+15] mean < 0.15 nats
- TwoNN estimator: k=3, L2-normalised residual vectors (strips depth confound)
- Max pool: 2000 vectors per group per layer (subsampled if larger)

## Results

### Gate fraction

~29.3% across all checkpoints — slightly above expected 20-25%. Thresholds are marginal
but not disqualifying; the gate pool is large and consistent.

### T1/T2 classification

T2 count = 0 at all checkpoints. Every classified gate is T1 (post-peak H stays > 0.40 nats).
This means the chess model's uncertainty never drops below 0.15 nats in the 5-15 token window
after a gate. Consistent with chess having many legal continuations even after a forcing move:
the model stays uncertain. Prediction 3 is **UNTESTABLE** — insufficient T2 events.

### TwoNN LID ratio (gate / non-gate) at L6 by checkpoint

| checkpoint | epoch | val\_ppl | LID\_gate | LID\_nongate | ratio | verdict |
|---|---|---|---|---|---|---|
| epoch\_005 | 5  | — | 2.94 | 3.14 | 0.937 | NOT CONFIRMED |
| epoch\_010 | 10 | — | 3.44 | 3.37 | 1.021 | CONFIRMED |
| epoch\_015 | 15 | — | 3.50 | 3.39 | 1.034 | CONFIRMED |
| epoch\_020 | 20 | — | 2.93 | 3.16 | 0.927 | NOT CONFIRMED |
| best       | 20 | 7.6 | 2.93 | 3.16 | 0.927 | NOT CONFIRMED |

val\_ppl not stored in epoch checkpoints (ckpt['val\_loss'] absent → shown as —).

### LID ratio by layer at mid-training (epoch\_015)

| layer | LID\_gate | LID\_nongate | ratio |
|---|---|---|---|
| embed | 0.08 | 0.09 | 0.937 |
| L1 | 2.94 | 2.58 | 1.139 |
| L2 | 3.56 | 2.94 | 1.213 |
| L3 | 4.25 | 3.58 | 1.186 |
| L4 | 5.08 | 4.28 | 1.188 |
| L5 | 4.32 | 3.90 | 1.107 |
| L6 | 3.50 | 3.39 | **1.034** |

Peak effect at L4, not L6. Effect shrinks toward the final layer.

## Findings

### Finding 1: Primary prediction NOT CONFIRMED at convergence

At best/epoch\_020, LID(gate) < LID(non-gate) at L6 (ratio=0.927). The primary prediction
is falsified.

### Finding 2: Transient confirmation at mid-training (epochs 10–15)

The ratio exceeds 1.0 at L6 for epochs 10 and 15 (1.021, 1.034), then falls back below 1.0
by epoch 20. The geometry is not monotonically built up through training — it peaks mid-run.
Prediction 2 (ratio grows epoch 5→20) is **FALSIFIED**: the trajectory is non-monotonic.

This could indicate that gate tokens temporarily span more subspaces during the
representational reorganisation phase, then compress as the model converges to a stable
solution. The "folding as optimisation" hypothesis would predict the opposite — increasing
separation at convergence — which is not observed.

### Finding 3: Effect is largest at L4, not L6

At mid-training, the gate-vs-nongate LID ratio peaks at L4 (1.19) and decreases toward the
final layer. If gate transitions are geometrically special, the model processes them in the
middle of the network, not at the output layer. The final layer likely collapses representations
back to a lower-dimensional logit distribution regardless of token type.

### Finding 4: T2 = 0 — chess model never "commits"

The chess model's post-gate surprisal never reliably drops below 0.15 nats. Every classified
gate is T1 (persistent high uncertainty). This reflects the structure of chess itself: even
after a constraint event (a forcing move or position tightening), many legal continuations
remain, so H stays elevated. The T1/T2 distinction may be a better test on English text
(where committed sub-clauses have low entropy continuations) than on chess.

## Prediction status

| Prediction | Status |
|---|---|
| LID(gate) > LID(non-gate) at L6, best checkpoint | **NOT CONFIRMED** (ratio=0.927) |
| Ratio grows epoch 5 → 20 | **FALSIFIED** (non-monotonic: peak at epoch 15, reversal by 20) |
| LID(T1) > LID(T2) at L6 | **UNTESTABLE** (T2 n=0 at all checkpoints) |

## Files

- `../subA_chess_gate_lid.py` — main script
- `results/subA_epoch_005.json` through `results/subA_best.json` — per-checkpoint results
- `results/subA_all_checkpoints.json` — combined

---

## θ_gate = 1.0 re-run (tg10)

Gate fraction: 27.1–27.3% across checkpoints — down slightly from 29.3% but still above 20%.

### LID ratio at L6 (θ_gate=1.0)

| checkpoint | epoch | gate_frac | LID\_gate | LID\_nongate | ratio | verdict |
|---|---|---|---|---|---|---|
| epoch\_010 | 10 | 0.273 | 3.17 | 3.04 | 1.043 | CONFIRMED |
| epoch\_015 | 15 | 0.271 | 3.15 | 2.15 | 1.467 | CONFIRMED |
| epoch\_020 | 20 | 0.272 | 3.08 | 5.12 | 0.602 | NOT CONFIRMED |
| best       | 20 | 0.272 | 3.08 | 5.12 | 0.602 | NOT CONFIRMED |

### LID ratio by layer at epoch_015, θ_gate=1.0

| layer | LID\_gate | LID\_nongate | ratio |
|---|---|---|---|
| L1 | 2.66 | 1.81 | 1.469 |
| L2 | 3.03 | 2.00 | 1.517 |
| L3 | 3.68 | 2.24 | 1.648 |
| L4 | 4.27 | 2.49 | 1.712 |
| L5 | 3.69 | 2.35 | 1.572 |
| L6 | 3.15 | 2.15 | 1.467 |

### LID ratio by layer at epoch_020, θ_gate=1.0

| layer | LID\_gate | LID\_nongate | ratio |
|---|---|---|---|
| L1 | 2.59 | 3.39 | 0.763 |
| L2 | 3.14 | 4.12 | 0.762 |
| L3 | 3.79 | 5.63 | 0.673 |
| L4 | 4.16 | 7.86 | 0.530 |
| L5 | 3.60 | 6.29 | 0.571 |
| L6 | 3.08 | 5.12 | 0.602 |

Gate fraction still above 20% → ran tg15.

---

## θ_gate = 1.5 re-run (tg15)

Gate fraction: 26.0–26.3% — barely changed from tg10.

### LID ratio at L6 (θ_gate=1.5)

| checkpoint | epoch | gate_frac | LID\_gate | LID\_nongate | ratio | verdict |
|---|---|---|---|---|---|---|
| epoch\_010 | 10 | 0.263 | 3.19 | 3.15 | 1.013 | CONFIRMED |
| epoch\_015 | 15 | 0.260 | 3.42 | 3.62 | 0.946 | NOT CONFIRMED |
| epoch\_020 | 20 | 0.260 | 3.16 | 3.76 | 0.841 | NOT CONFIRMED |
| best       | 20 | 0.260 | 3.16 | 3.76 | 0.841 | NOT CONFIRMED |

### Threshold-sensitivity finding

The tg10 epoch_015 result (ratio=1.467) does not survive further threshold tightening.
At tg15 epoch_015, ratio=0.946 (NOT CONFIRMED). This means the apparent signal at tg10
is a threshold-sampling artifact:

- At tg=0.5 → 1.0: 277 tokens move gate→nongate. These are moderate-height peaks
  (H 0.5–1.0 nats). At epoch_015 they have high LID (~3.4+), so removing them from gate
  lowers gate LID and removing them from non-gate lowers non-gate LID — but the
  non-gate drop is larger, creating an artificial ratio boost.
- At tg=1.0 → 1.5: 140 more tokens move gate→nongate. These also have high LID at
  epoch_015, and when added to non-gate, they push non-gate LID back up (2.15→3.62),
  erasing the ratio advantage.

The non-gate LID at epoch_020 / L4 tg10 = 7.86 (anomalously high) follows the same
pattern: a small set of threshold-boundary tokens with extreme LID is dominating the
non-gate pool estimate. At tg15 this normalises to 4.93.

The stable picture across tg=0.5 and tg=1.5 (the two bookends where threshold-boundary
effects cancel):

| condition | L6 ratio at best | verdict |
|---|---|---|
| tg=0.5 | 0.927 | NOT CONFIRMED |
| tg=1.5 | 0.841 | NOT CONFIRMED |

Gate fraction is insensitive to threshold above 0.5 nats (29% → 27% → 26% across
θ=0.5/1.0/1.5). The chess surprisal distribution has a hard floor — most legal-move
predictions have H >> 1.5 nats — so simple height thresholding cannot isolate a small
"constraint event" pool without a different detection method (e.g. relative entropy
vs. position average, or move-type annotation).

## Final prediction status (all thresholds)

| Prediction | Status |
|---|---|
| LID(gate) > LID(non-gate) at L6, best checkpoint | **NOT CONFIRMED** (0.927 / 0.841 at tg0.5/tg1.5) |
| Ratio grows epoch 5→20 | **FALSIFIED** (non-monotonic at all thresholds) |
| LID(T1) > LID(T2) at L6 | **UNTESTABLE** (T2 n=0 at all thresholds) |
| tg10 epoch_015 signal (ratio=1.467) | **ARTIFACT** (threshold-boundary sampling; not robust) |

---

## Retro-correction (2026-06-11, after Sub-S/T)

The primary pre-registration asked for ratio > 1.0 — the superposition hypothesis.
Sub-S and Sub-T established the compression conjecture: gate tokens occupy
*lower*-dimensional residual-stream neighbourhoods than non-gate tokens, and this
compression is built during training in phase-locked steps.

Under the compression reading, the Sub-A results are not null — they are positive findings:

| epoch | L6 ratio | reading |
|---|---|---|
| 005 | 0.937 | compression, early (fold beginning to form) |
| 010 | 1.021 | superposition, transient (mid-training reorganisation) |
| 015 | 1.034 | superposition peak (maximum geometric span during Phase 2) |
| 020 | 0.927 | compression at convergence (fold learned; bottleneck established) |

The non-monotone trajectory — superposition peak at epochs 10–15 then reversal to
compression — is the transition between the two regimes. It is the most informative
aspect of Sub-A and is consistent with the Sub-T finding that Phase 2 (crease
formation) temporarily elevates gate LID before Phase 3 (crystallisation) compresses it.

The primary prediction was wrong in direction (pre-registered > 1.0, actual < 1.0).
The non-monotone trajectory was not pre-registered. Both are documented here without
revision to the original prediction status.

---

## Follow-up instructions (RTX)

Two corrections to the pre-registration are now motivated by the results above:

1. **Wrong layer:** the signal is at L4 (ratio 1.19 at epoch 15), not L6. L6 is the
   output-projection layer — it compresses everything toward the logit distribution
   regardless of token type. The prediction should have been at L4.

2. **Gate threshold too low:** 29% gate fraction is high — the pool includes many
   ordinary uncertain moves, not just constraint-crossing events. A tighter threshold
   (θ_gate = 1.0 nats, ~2× the current default) gives a purer set of genuine
   high-surprisal events and tests a stronger claim.

### Run

From `classifier/experiments/32_strata_gates/`:

```bash
python subA_chess_gate_lid.py \
    --theta-gate 1.0 --theta-prom 0.5 \
    --checkpoints epoch_010.pt epoch_015.pt epoch_020.pt best.pt \
    --tag tg10
```

Outputs go to `subA_chess_gate_lid/results/subA_*_tg10.json`.

### What to look for

- **Gate fraction** should be ~10-15% (down from 29%) — if still above 20%, raise
  θ_gate further to 1.5 and re-run with `--tag tg15`.
- **L4 ratio** at epoch_015: is it still ~1.2, or does it shrink with the tighter pool?
  If it grows (purer gate set → stronger signal), that confirms the threshold was
  diluting the effect.
- **L6 ratio** at best: does it cross 1.0 with the tighter pool? If yes, the primary
  prediction was salvageable — the 29% pool was the problem, not the hypothesis.
- **Training trajectory** at L4: is the mid-training peak still non-monotonic?

### After running

Append results to this README in the same table format used above, clearly labelled
`θ_gate=1.0`. Commit as:

```
git add classifier/experiments/32_strata_gates/subA_chess_gate_lid/
git commit -m "Exp 32 Sub-A tg10: tighter gate pool — [brief verdict]"
git push
```
