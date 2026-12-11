# Exp 23 — Stage 1 Pivot

## What failed

Both predictions failed cleanly. Individual gate token H spikes are symmetric
(median ratio = 1.000, >1 fraction = 0.498). Pre/post autocorrelation is
flat (delta = −0.0036). Neither measure detects asymmetry around gate tokens.

## Why the operationalization was wrong

The barrier synchronization model describes asymmetry at **regime transition events**
(U→C crossings) — the moment multiple fibers bind and the trajectory enters committed
generation. The Stage 1 analysis applied the asymmetry prediction to **all gate
tokens** regardless of whether they correspond to a regime transition.

Individual gate tokens within an already-committed or already-leisure response are
micro-synchronization events: fibers briefly agree, then run freely again. These
are not barrier crossings. They are the carrier oscillation. A symmetric spike is
the expected shape for a recurring synchronization within a stable regime — the
binding and unbinding are roughly equal-cost because the fibers never fully
decohere and never fully commit.

The barrier event — where the trajectory crosses from one regime to another — is
a different class of event. The +0.213/−0.164 depth asymmetry already in hand is
measured at regime crossings, not at individual gate tokens. That asymmetry IS
the evidence for crossing-level asymmetry. Stage 1 looked in the wrong place.

## What the null tells us

The carrier oscillation is symmetric. Within a stable regime, synchronization
events have equal approach and departure slopes. This is actually consistent with
the fiber picture: within committed generation, the fibers are near-synchronized
and the carrier event is a brief, cheap, symmetric agreement check. The expensive
asymmetric event is crossing into a new regime, not maintaining an existing one.

The autocorrelation null is the more informative result. If phase-locking produced
measurable correlation structure in H(t) within a W=15 token window after a gate,
we would have seen it. We did not. Two interpretations:

1. **Decoherence is fast.** The fibers re-separate within a few tokens of the
   synchronization event. The phase-lock is real but briefer than W=15. A shorter
   window (W=3–5) might detect it.

2. **Phase-lock is not reflected in H(t) lag-1 autocorrelation.** The correlation
   structure after synchronization may be present at longer lags (the carrier
   period is ~33 tokens) rather than lag 1. The lag-1 autocorrelation was the
   wrong statistic.

## What Stage 2 should test

The right unit is the **regime crossing event**, not the individual gate token.

**Specific design for Stage 2:**

For each U→C crossing (transition into committed generation):
- Extract a pre-window (50 tokens before crossing) and post-window (50 tokens after)
- Measure H(t) shape asymmetry at the crossing itself: the H excursion into the
  crossing vs the H settling after
- Measure whether post-crossing H(t) has more structure at the carrier period
  (~30–35 tokens lag) rather than lag 1
- Compare to C→U crossings (departure from committed)

The existing +0.213/−0.164 depth asymmetry is already evidence for crossing-level
asymmetry. Stage 2 should ask: is the H(t) trace around a U→C crossing sharper
(faster descent into committed) than a C→U crossing (slower ascent into leisure)?
That is the asymmetry the barrier model predicts at the right unit of analysis.

---

## Correction to the pivot

The move to regime crossings was wrong. Opus's conjecture targets the
micro-landscape around **every gate token** — the saddle is a universal feature
of the carrier, not a property of regime transitions.

The Stage 1 operationalization was the right unit (individual gate tokens) but
the wrong statistics:

- **Lag-1 autocorrelation** is too short. If post-gate fibers stay phase-locked
  for the inter-gate interval (~30 tokens, the carrier period), the correlation
  structure appears at lag 10–30, not lag 1.
- **Slope ratio at the spike peak** measures the spike shape, not the texture of
  H on either side. The asymmetry is in the H(t) structure in the pre/post
  windows, not in the spike morphology itself.

## Stage 1b design

Same data, same gate tokens. New statistics:

**S1 — Spectral entropy of H in pre/post windows (W=30)**
- Pre-window: H_detrended[t_g − 30 : t_g − 1]
- Post-window: H_detrended[t_g + 1 : t_g + 30]
- Compute FFT power spectrum; spectral entropy = −∑ p·log(p) over normalised power
- Prediction: post spectral entropy < pre spectral entropy
  (post more concentrated = more periodic = phase-locked fibers)

**S2 — Autocorrelation at carrier-period lags (lags 20–40)**
- Same windows, W=40 to allow lag-40 measurement
- Compute mean ACF over lags 20–40 in pre and post windows
- Prediction: post mean ACF > pre mean ACF
  (phase-locked fibers produce stronger carrier-period correlation)

**S3 — Variance of dH/dt in pre/post windows**
- var(dH/dt) in pre-window vs post-window
- Prediction: post var(dH/dt) < pre var(dH/dt)
  (phase-locked fibers produce smoother local oscillation)

Primary falsification: all three nulls. Any one holding is partial confirmation.
Ordering if partial: S1 (spectral) is the sharpest test; S3 (dH/dt variance)
is noisiest but fastest to compute.
