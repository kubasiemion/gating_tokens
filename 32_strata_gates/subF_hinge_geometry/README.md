# Sub-experiment F — Hinge Geometry

**Status:** Complete 2026-06-09. PE1 falsified, PE2 confirmed, PE3 falsified (inverted), PE4 partially confirmed.
**Script:** `../l0_hinge_geometry.py`
**Output:** `results/l0_hinge_geometry.json`, `results/l0_hinge_geometry.log`
**Parent:** Exp 32 — Strata and Gates
**Depends on:** Sub-D (L0 crease geometry) + Sub-E (surrogate null, z=+5.24 confirmed)

---

## Why Sub-D was insufficient

Sub-D measured bulk stratum properties — mean isotropy and mean boundary alignment
averaged over all tokens in each stratum. Opus correctly identified the confound:
global anisotropy (representation degeneration) mechanically produces low within-stratum
isotropy and positive bnd_align without any special local structure. Sub-D looked at
the whole sheet when it should have been looking at the edge.

The object we are actually looking for is a **hinge**: a shared geometric structure at
the interface between two adjacent strata that pre-scores a fold direction. A hinge is
not a bulk property of either stratum — it is a joint property of their shared boundary.

---

## What a hinge is

A hinge has three properties that bulk measurements miss:

**1. Mutual alignment.** The fold direction is shared across the boundary. Stratum A's
leading eigenvector points toward B *and* stratum B's leading eigenvector points toward
A — antiparallel, across the interface. Global anisotropy pushes all eigenvectors in
the same global direction; a hinge requires them to point *at each other*.
Measurement: for each adjacent pair (A, B), compute the angle between A's leading
eigenvector and the A→B centroid direction, AND the angle between B's leading
eigenvector and the B→A direction. A hinge requires both to be small. A bulk
anisotropy confound predicts at most one to be small (the one that happens to align
with the global dominant axis).

**2. Face-to-face distance structure.** Two hinged strata are close *along* their fold
direction and farther apart *perpendicular* to it. Project the centroid-to-centroid
vector onto the leading eigenvector of each stratum. If inter-stratum distance is
smaller in the fold direction than in orthogonal directions — the strata are face-to-face,
hinge-ready geometry. If distance is isotropic in all directions — just two blobs
floating near each other, no preferential contact surface.
Measurement: `face_ratio = dist_along_leading / dist_perp_to_leading`. face_ratio < 1
= face-to-face. face_ratio ≈ 1 = isotropic separation.

**3. Boundary token geometry.** The crease is a thin contact region, not a gradual
gradient through the bulk. Tokens near the stratum boundary (closest to any token in
the adjacent stratum) should occupy a lower-dimensional local subspace than tokens
deep in the stratum interior. The crease is the dimension-drop at the interface.
Measurement: identify boundary tokens (nearest neighbor across the stratum boundary
within threshold ε) vs interior tokens (far from all boundaries). Compute local
intrinsic dimension (two-NN estimator) for each group. Prediction: boundary ID <
interior ID — the fold is a thin contact region.

---

## Hinge vs drift

**Drift:** strata translate relative to each other. Their internal geometry (eigenvectors,
isotropy) is unrelated to their relative motion. The centroid-to-centroid vector changes
direction and magnitude arbitrarily across training. No coordinated fold structure.

**Hinge:** strata develop correlated internal geometry at their shared boundary. The
fold direction in each stratum *is* the direction of approach. The boundary face is
lower-dimensional than the bulk. The strata may drift in any direction globally, but
at their interface they are converging on the face-to-face axis.

The discriminating observable: **mutual alignment grows as training progresses, even
after controlling for global anisotropy.** Drifting strata show no such coordination.
Hinged strata show it as a late-training development — consistent with the Sub-D
finding that boundary alignment peaks at step4000 and relaxes slightly as upper layers
crystallize. Under the hinge picture, the relaxation would reflect the upper layers
taking over the fold — reducing the need for extreme face-to-face orientation in L0
because the attention mechanism above now handles the crossing.

---

## Pre-registered predictions

Stated before any measurement. Do not edit.

**PE1 (mutual alignment).** For adjacent stratum pairs (A, B), the mean of
[cos(leading_A, A→B direction) + cos(leading_B, B→A direction)] / 2 exceeds the
single-sided bnd_align from Sub-D. Hinged geometry is symmetric; global anisotropy
is not. Specifically: at step4000, mutual_align > single_align by at least 20%
relative. If mutual alignment is no higher than single alignment, the Sub-D signal
was one-sided and likely global anisotropy.

**PE2 (face-to-face distance).** For adjacent pairs, mean face_ratio < 0.8 at
step4000 (strata are closer in the fold direction than perpendicular to it).
At step0, face_ratio ≈ 1.0 (random init — isotropic separation). The face-to-face
structure develops with training. If face_ratio ≥ 1.0 at step4000, the strata are
*not* face-to-face — they are side-by-side or isotropic, and the hinge picture fails.

**PE3 (boundary token ID).** Boundary tokens (nearest neighbor across stratum
boundary within ε = 5th percentile of all inter-stratum distances) have lower local
intrinsic dimension than interior tokens (beyond 50th percentile) in the trained
model (step143000). The crease is a thin region. If boundary ID ≥ interior ID, there
is no dimension-drop at the interface — the boundary is not geometrically special.

**PE4 (training dynamics).** Mutual alignment develops between step256 and step4000
(concurrent with isotropy collapse in Sub-D) and is flat after step4000. This would
confirm that hinge formation is a Phase 2 phenomenon and precedes the Q/K
crystallization in upper layers (Phase 3).

**Null (PE1–PE4 all fail):** Sub-D measured global anisotropy in local clothing.
No hinge structure. The embedding table is a passive lookup table shaped by global
gradient pressure, not an active participant pre-scoring fold directions. Rewrite
Sub-D findings accordingly.

---

## Surrogate null extension

The surrogate from Sub-D (Gaussian with same global covariance) should also be run
through the hinge measurements. Specifically: compute mutual_align and face_ratio
for the surrogate clusters and compare to the trained table. Global anisotropy will
produce some mutual alignment and some face-to-face structure by chance — the test
is whether the trained table exceeds the surrogate distribution on these metrics,
not whether it exceeds zero.

**This is the null that matters.** If trained mutual_align > surrogate 95th percentile
at step4000 → hinge signal beyond global anisotropy. If not → global anisotropy
explains all of it.

---

## Open question: what tokens live at the hinges?

If PE1–PE3 are confirmed, the boundary tokens are the most interesting output.
Prior expectation from the gate taxonomy: gate-prone tokens (' of', ' to', ',', '-',
' the') should be over-represented in the boundary token set. These tokens habitually
live near stratum crossings during inference — if the hinge pre-scores fold directions
at L0, those tokens should be geometrically embedded near the hinge faces rather than
in stratum interiors.

This is the direct connection between the L0 geometry and the gate taxonomy. A
boundary token at a hinge face in embedding space = a gate-prone token in inference.
Same object, two projections.

---

## Relationship to Sub-D

Sub-D established: strata become anisotropic during training. Sub-E asks whether
that anisotropy is *oriented relative to neighboring strata* (hinge) or just *globally
aligned* (bulk anisotropy confound). Sub-D is a necessary precursor — without the
anisotropy there is no hinge — but it is not sufficient. Sub-E is the discriminating
test.

The ⚠️ overreach from Sub-D is the hypothesis this sub-experiment tests. The kill-test
named in Sub-D (Q/K low-rank direction alignment with L0 crease directions) remains
the ultimate test of the full origami claim and is staged as a follow-on to Sub-F,
not a replacement for it.

---

## Results (complete 2026-06-09)

### Measurements

```
step         mutual   single   face_r   bnd_id   int_id
step0         0.017    0.018    0.018    151.98   150.95
step64        0.019    0.016    0.016    145.63   159.97
step256       0.019    0.020    0.020    150.11   151.83
step1000      0.133    0.113    0.115    131.08   130.08
step4000      0.137    0.154    0.159    121.32    77.98
step32000     0.124    0.135    0.137    181.48    84.24
step143000    0.110    0.109    0.111    162.28    74.98
```

Surrogate null (20 Gaussian draws, same global covariance):
```
step0:     z_mutual=-1.05  z_face=-0.70  z_bnd_id=+1.62  — no signal
step4000:  z_mutual=+7.08  z_face=+7.81  z_bnd_id=-1.42  — SIGNAL (mutual+face)
step143000: z_mutual=+3.20  z_face=+2.99  z_bnd_id=+7.69 — SIGNAL (all three)
```

### PE verdicts

**PE1 — FALSIFIED.** mutual (0.137) < single (0.154) at step4000; the mutual signal is
real (z=+7.08 beyond surrogate) but is *weaker* than single-sided. Perfect symmetry
does not hold — the nearest neighbor's leading eigvec does not point back toward k as
strongly as k's eigvec points toward the neighbor. Global anisotropy partially explains
the asymmetry (the global dominant axis preferentially aligns with one side of the
nearest-neighbour pair).

**PE2 — CONFIRMED in letter; geometry needs reinterpretation.** face_ratio = 0.159 < 0.8
at step4000, z=+7.81 above surrogate. However: face_ratio ≈ single_align for small
values (algebraic identity), so PE2 and PE1 are nearly the same measurement.
face_ratio << 1 means the strata are elongated *perpendicular* to the direction
toward their nearest neighbour — parallel-needles geometry, not needles pointing at
each other. The hinge picture that predicted PE2 assumed face-to-face = face_ratio << 1,
but the geometric consequence is the *opposite* of a hinge: the needles are
side-by-side, not end-to-end.

**PE3 — FALSIFIED, INVERTED.** Predicted bnd_id < int_id (thin crease). Got
bnd_id = 162 vs int_id = 75 at step143000; z_bnd_id = +7.69 beyond surrogate. The
boundary region has *higher* intrinsic dimension than the interior, not lower.
This is the sharpest new finding — see below.

**PE4 — PARTIALLY CONFIRMED.** Development jump: step256 (0.019) → step1000 (0.133),
squarely in the Phase 2 window. Flat prediction fails: mutual alignment *declines*
through Phase 3 (step4000: 0.137 → step143000: 0.110). The decline is actually
consistent with the upper-layer crystallization story from Sub-B — Phase 3 Q/K
collapse takes over the fold, reducing the demand on L0 boundary orientation.

### What the PE3 inversion tells us

At step0: bnd_id ≈ int_id ≈ 151 (both nearly isotropic; no distinction).

Over training: int_id drops sharply (151 → 130 → 78 → 75). The stratum interiors
*crystallize* — they settle into low-dimensional attractors. bnd_id stays high (121 →
162) and may even increase in Phase 3. The boundary region does not compress.

The fold does not produce a thin, low-D crease. Instead:
- **Stratum interiors** become the settled, low-D, needle-like attractors.
- **Stratum boundaries** become a complex, high-dimensional transitional zone —
  geometrically richer than either interior, accommodating the transition between
  the two attractors on either side.

This is more consistent with Robinson et al.'s negative-Ricci-curvature picture:
stratum boundaries are the high-curvature, complex regions; interiors are the
low-curvature attractors. The origami "fold line" metaphor is wrong — there is no
thin crease. There is a high-D interface between two crystallizing lobes.

### Revised picture

The ⚠️ origami overreach from Sub-D requires revision on one point:
the geometry at the stratum interface is NOT a fold line (1D crease). It is a
high-dimensional transitional manifold. The strata elongate as needles during Phase 2,
but they elongate *parallel* to each other and perpendicular to their separation —
not pointing at each other. The boundary between them grows *more* geometrically
complex (higher ID) as the interiors crystallize.

The three-phase timing story (Phase 1 clumsy fold, Phase 2 crease scoring, Phase 3
precision fold) survives in terms of timing, but the "crease" object is not a
thin line — it is a high-dimensional interface whose complexity grows as the
flanking attractors settle.

### Open question: what tokens live at the interface?

Boundary tokens (closest to another stratum centroid, bottom 5th percentile) at
step143000 occupy a higher-dimensional zone with ID ≈ 162. The follow-up question
from the pre-registered design still stands: are gate-prone tokens (' of', ',', '-',
' the') over-represented in this high-D boundary set? If yes, the boundary is not
just geometrically special — it is the set of tokens that habitually live near
constraint-automaton crossings during inference. Not yet run.
