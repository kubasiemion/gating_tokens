# Exp 23 — Baseline Shift Pre-test (H[gate-15,gate-8] vs H[gate+8,gate+15])

## Question

Does the gate event leave H at a persistently lower level post-gate than pre-gate?
Motivated by the two-phase picture: tail narrowing begins ~8 tokens before the gate
(Exp 03 prospective cleansing), so H[gate-8] should reflect pre-synchronization state
and H[gate+8] should reflect post-commitment settled level.

## Method

40 responses from classify_compare_log and classify_orbital_flash_log (n_tokens ≥ 80).
For each gate token (H > Otsu θ):
  pre_window  = mean H over [gate-15, gate-8]
  post_window = mean H over [gate+8,  gate+15]
  shift = pre_H − post_H  (positive = pre higher = prediction direction)

Windows are outside the spike (Stage 1a used W_flank=5). Regime split by
committed_frac tercile. N=6,801 gate tokens with valid windows.

## Results

| Subset | n | mean pre_H | mean post_H | mean shift | >0 frac | MW p (shift>0) |
|---|---|---|---|---|---|---|
| ALL | 6,801 | 0.476 | 0.485 | −0.009 | 0.486 | 0.999 |
| high-cf (committed) | 2,361 | 0.328 | 0.329 | −0.001 | 0.500 | 0.489 |
| mid-cf | 2,457 | 0.445 | 0.449 | −0.005 | 0.489 | 0.919 |
| low-cf (leisure) | 1,983 | 0.692 | 0.716 | −0.024 | 0.464 | 1.000 |

Regime interaction (high-cf shift > low-cf shift): p=0.005.

## Interpretation

**Prediction falsified.** Post-gate H is higher than pre-gate H everywhere —
the opposite direction. There is no persistent H suppression following a gate event.

**Committed: clean null.** shift=−0.001, median=0.000, >0 frac=0.500. The H
baseline around gate tokens is flat before and after, in both directions.

**Leisure: opposite effect.** shift=−0.024, post > pre. The regime interaction
(p=0.005) is real but driven by leisure responses, not committed. This is not
binding — it is raw H(t) having an upward drift in leisure responses, with gate
tokens clustering on the ascending phase of that drift. Detrending would remove it;
AAFT would kill any remnant for the same reason S1/S2 died.

## What this rules out

The two-phase gate process (tail narrowing 8 tokens before gate → top-5 resolution
at gate) is mechanistically intact as a picture. But the tail narrowing lives in the
tail distribution, outside the top-5 window. H measures top-5 entropy. The prospective
cleansing signal (Exp 03 SV split) is not visible in H at the [gate±8, gate±15] scale.

H is the wrong channel for this measurement. The pre-gate computation happens in
the tail; the gate event itself is symmetric in H and leaves no baseline trace
in the windows tested here.

## Decision

Do not escalate to full analysis with AAFT surrogate. The raw effect is in the wrong
direction for the prediction; no amount of null-correction would recover it. Result
stands as a negative pre-test.
