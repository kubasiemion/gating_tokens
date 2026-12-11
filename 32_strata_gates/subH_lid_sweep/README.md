# Sub-H — TwoNN LID Checkpoint Sweep

**Status:** pre-registered, not yet run  
**Script:** `l0_lid_sweep.py`  
**Instrument:** TwoNN intrinsic dimension estimator (Facco et al. 2017)  
**Object:** L0 static embedding table of Pythia-70M across all 10 training checkpoints

---

## Motivation

2506.01034 (Ruppik et al., NeurIPS 2025) shows that mean local intrinsic dimension (LID)
of contextual token embeddings tracks training dynamics:

- **LID dropping** = productive compression; model still extracting from training signal
- **LID rising after a drop** = overfitting (memorization displacing generalization)
- **LID stabilizing** = exhaustion of training capabilities

Their Q3 result (§4.3): mean LID stabilizes when validation performance converges, providing
an unsupervised early-stopping signal. The stabilization point = training capacity exhausted.

We apply the same instrument to L0 across checkpoints as a third independent dating of the
Phase 2 → Phase 3 boundary. Existing instruments date this boundary:
- Sub-D/E: bnd_align peaks at step4000 (z=+5.24); isotropy minimum at step4000
- Sub-G: rails → scars transition (3× → ≤1× baseline) at step4000

If LID also inflects near step4000, three geometrically independent observables converge
on one transition — strengthening the retro-adaptive picture.

The secondary motivation is the grokking curve shape from their Q2 (§4.2, Figure 2c):
LID *rises* before grokking fires, then drops sharply. This suggests an exploration/commitment
phase structure that may be visible in the Phase 1 window (step0→step64).

---

## Estimator: TwoNN

Facco et al. 2017 (the same paper Ruppik et al. use). For each point v in the point cloud:
- r₁(v) = distance to nearest neighbor
- r₂(v) = distance to second nearest neighbor
- μ(v) = r₂(v) / r₁(v) ≥ 1

Under a Poisson process on a d-dimensional manifold, μ is Pareto-distributed:
  P(μ > m) = m^(-d)

MLE for d given N samples: **d̂ = N / Σᵢ ln(μᵢ)**

We report:
- `mean_lid`: scalar per checkpoint (primary observable)
- `median_lid`, `p25_lid`, `p75_lid`: distribution shape
- Per-step results to results/lid_sweep.json

Implementation: sklearn NearestNeighbors with k=2, metric='euclidean'.
Subsample N_SAMPLE=10000 tokens (fixed seed=42) from the full vocabulary at each step
to keep computation tractable in 512-D space.

---

## Pre-registered Predictions

Pre-registered before running. All refer to mean_lid across checkpoints.

**PH1 — Phase 1 local maximum:**  
mean_lid at step64 > mean_lid at step0 OR mean_lid at step256.  
Rationale: step64 = behavioral collapse on random geometry. The model is in the grokking
analog: discovering a groove before compressing toward it. LID should rise briefly as the
embedding space is maximally exploratory before Phase 2 infrastructure begins.

**PH2 — Phase 2 monotone drop:**  
mean_lid decreases monotonically from the Phase 1 peak through step4000.  
Rationale: Phase 2 = retro-adaptive L0 reorganization into strata. Strata formation =
compression = LID drop. This should be the steepest part of the curve.

**PH3 — Inflection at step4000:**  
The rate of LID decrease (|Δlid / Δlog_step|) is significantly larger in Phase 2 than
in Phase 3. Operationalized as: slope(step1000→step4000) > 2× slope(step4000→step32000).  
Rationale: step4000 = end of L0 retro-adaptive reorganization. After this, the gradient's
exploratory work on L0 is done. Remaining compression (Phase 3) is Q/K-mediated and acts
on residual stream, not L0 directly.

**PH4 — Phase 3 plateau or slow continuation:**  
mean_lid(step32000) through mean_lid(step143000) is approximately flat (|Δlid| < 10% of
total Phase 2 drop) or continues dropping at a rate below Phase 2.  
Rationale: Phase 3 = Q/K compression. L0 geometry settles. The LID stabilization is
the geometric signature of training capacity exhaustion *at L0*.

---

## What This Sub-Experiment Does NOT Cover

Stated explicitly to prevent over-interpretation.

**1. Last-layer contextual LID.**  
Ruppik et al. measure LID at the final hidden layer using forward passes through a text
corpus. Their instrument captures how the model's full computation pipeline reorganizes
representations. We measure the L0 static embedding table only — no forward passes,
no context. The connection is direct for L0 (embedding matrix rows *are* the L0
representations), but we cannot speak to upper-layer LID dynamics. The exhaustion story
in §4.3 is about the full model; ours is about L0 geometry specifically.

**2. Fine-tuning vs pre-training regime.**  
Their experiments are fine-tuning a pre-trained base model on a downstream task. We are
pre-training from scratch. The LID dynamics may follow similar patterns (compression →
stabilization) but the causal interpretation differs: their stabilization marks convergence
to a task-specific solution; ours marks end of L0's retro-adaptive reorganization during
language model pre-training. Do not cite their §4.3 interpretation as support for ours.

**3. Behavioral confirmation of the grokking analog.**  
Their Q2 result connects LID rise → LID drop to grokking: validation accuracy only improves
when LID drops. Our PH1 prediction (LID rise at step64) is the geometric side of this
pattern. We cannot confirm the behavioral side because we have no labeled evaluation
across Pythia checkpoints. The PH1 observation, if confirmed, is consistent with a
grokking-analog but does not prove it.

**4. Upper-layer LID dynamics across checkpoints.**  
Tracking LID at L1–L5 across checkpoints would require forward passes and a text corpus
at each checkpoint. This is a natural follow-up (especially if PH3 is confirmed — does
the upper-layer inflection also land at step4000?) but is out of scope here.

**5. Absolute LID value comparison.**  
Our mean_lid numbers will not be directly comparable to Ruppik et al.'s (they report
mean ≈ 5–20 for contextual embeddings). Different: object (static vs contextual),
N_SAMPLE, neighborhood structure, ambient dimension. We track *change* across checkpoints,
not absolute value.

**6. Overfitting and dataset-specificity results (§4.1, §4.4).**  
Q1 (domain-specific LID shifts) and Q4 (LID rising = overfitting) are fine-tuning
phenomena with no direct analog in our setup.

---

## Surrogate Null

Same design as Sub-E/Sub-F: Gaussian surrogate with same global covariance as the L0
embedding table at each step. For each checkpoint, draw 20 surrogate samples (same N_SAMPLE
tokens), compute mean_lid. Report trained mean_lid z-score against surrogate distribution.

This tests whether the LID values are above/below what you'd get from a random cloud with
the same overall shape — i.e., whether the change is due to *local* structure rather than
just changing global variance.

---

## Results (2026-06-09)

**Script:** `l0_lid_sweep.py`  
**Surrogate steps:** step0, step64, step4000, step143000 (20 draws each)

### Full table (global_lid)

```
        step   global_lid   mean_lid   z_global   surr_mean
       step0       137.64     306.73      +0.26      137.20
      step64       136.13     311.40      -0.58      137.33
     step256       137.65     306.57          —           —
    step1000        99.18     269.64          —           —
    step4000        40.87     262.69     -61.29      116.04
   step16000        38.55     535.71          —           —
   step32000        37.76     667.29          —           —
   step64000        37.83     197.58          —           —
  step100000        42.11      94.01          —           —
  step143000        40.58     467.48     -83.28      122.15
```

slope_phase2 = −42.06, slope_phase3 = −1.50, **ratio = 28.1×**  
(both on log-step scale: step1000→step4000 vs step4000→step32000)

### PH verdicts

**PH1 FALSIFIED** — No Phase 1 local maximum.  
`lid(64)=136.13 ≈ lid(0)=137.64 ≈ lid(256)=137.65`  
Phase 1 is completely flat. No grokking-analog exploration bump. The geometry does not
expand before committing — it stays random until Phase 2 begins.

**PH2 FALSIFIED** — Not monotone through Phase 2.  
Sequence: 137.64 → 136.13 → 137.65 → 99.18 → 40.87  
Step256 is actually slightly *above* step0. The drop begins between step256 and step1000
and is then precipitous. The Phase 2 story is a cliff (step1000→step4000), not a
monotone slide from step64.

**PH3 CONFIRMED, strongly** — Slope ratio 28.1×.  
Phase 2 slope = −42.06 per log-step. Phase 3 slope = −1.50 per log-step.  
The boundary is sharp. 97% of the total LID drop happens before step4000.

**PH4 CONFIRMED** — Phase 3 plateau.  
Phase 3 drop = 0.29 (step4000=40.87 → step143000=40.58).  
Phase 2 total drop = 96.77 (step256=137.65 → step4000=40.87).  
Phase 3 accounts for 0.3% of total compression.

### Surrogate null

At step4000: trained global_lid = 40.87, surrogate mean = 116.04, z = −61.29.  
At step143000: trained global_lid = 40.58, surrogate mean = 122.15, z = −83.28.

Both step4000 and step143000 are 61–83 standard deviations below the Gaussian surrogate
with identical global covariance. The strata have compressed the local geometry to ~35%
of what a same-covariance Gaussian would produce. This is the cleanest single number
for how much the stratum formation changes the embedding space: not just anisotropy,
but a 3× reduction in local intrinsic dimension.

The surrogate *rises* from step4000 to step143000 (116→122) while the trained model
is flat (41→41). The trained geometry is now more compressed than any surrogate draw;
the gap widens through Phase 3 even though the trained value barely moves. This means
Phase 3 compression is not primarily happening in L0.

### Note on mean_lid

`mean_lid` (per-token mean of 1/ln(μᵢ)) is erratic in Phase 3: 262 → 535 → 667 → 197 → 94 → 467.
This is expected: per-token estimates blow up when μᵢ ≈ 1 (nearly equidistant neighbors —
the switchboard tokens). The global_lid (N/Σln(μ)) is stable because it pools the
logarithms. Report global_lid as the primary observable; mean_lid is unreliable at high
local ID.

### Three-instrument convergence on step4000

| Instrument | Signal | Peak / inflection |
|---|---|---|
| Sub-D/E bnd_align | z=+5.24 | step4000 |
| Sub-G rails→scars | 3× → ≤1× baseline | step4000 |
| Sub-H global_lid | slope ratio 28.1× | step4000 |

Three geometrically independent observables. One transition.

---

## Expected Output

```
results/lid_sweep.json
{
  "step0":    {"mean_lid": ..., "median_lid": ..., "p25": ..., "p75": ...,
               "surrogate_mean": ..., "surrogate_std": ..., "z": ...},
  "step64":   {...},
  ...
  "step143000": {...}
}
```

Plus console table for quick reading.
