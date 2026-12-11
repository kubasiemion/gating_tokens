# Sub-experiment D — L0 Crease Geometry

**Status:** Complete 2026-06-09.
**Parent:** Exp 32 — Strata and Gates
**Script:** `../l0_crease_geometry.py`
**Output:** `../results/l0_crease_geometry.json`, `../results/l0_crease_geometry.log`

---

## Question

Do the L0 embedding strata have internal geometry — oriented structure, crease lines —
or are they isotropic blobs? If the fold geometry that upper layers exploit during
inference is pre-scored in the embedding table, we should see anisotropic within-stratum
structure that develops and orients toward stratum boundaries during training.

## Method

Embedding table extracted at 10 checkpoints (no forward passes needed — weight-only
analysis). K-means clustering into 20 strata. Per-stratum PCA gives:

- **str_gap**: ratio of largest to second eigenvalue within each stratum. Gap=1 → isotropic.
  Gap>>1 → elongated sheet with a dominant direction.
- **isotropy**: ratio of smallest to largest eigenvalue. 1=sphere, 0=needle.
- **bnd_align**: cosine of leading eigenvector with direction to nearest stratum centroid.
  High = the dominant within-stratum direction points toward the stratum boundary.

## Pre-registered prediction

**PD0 (falsification condition):** L0 strata are isotropic throughout training —
gap ≈ 1, isotropy ≈ 1, bnd_align ≈ 0. If confirmed: no crease structure, L0 is a
passive lookup table, fold geometry is created entirely by upper layers.

## Result — PD0 FALSIFIED

```
       step   str_gap  isotropy  bnd_align
      step0     1.011    0.8214      0.020
     step64     1.014    0.8204      0.017
    step256     1.017    0.8116      0.024
   step1000     1.249    0.3738      0.113   ← crease formation begins
   step4000     1.430    0.2072      0.154   ← mature crease structure
  step16000     1.431    0.2025      0.121
  step32000     1.441    0.1980      0.135
  step64000     1.380    0.2070      0.118
 step100000     1.372    0.1985      0.092
 step143000     1.415    0.2102      0.109
```

L0 strata are not isotropic. Embedding vectors within each stratum go from
near-spherical (isotropy=0.82 at random init) to strongly elongated sheets
(isotropy=0.20 by step4000). Leading eigenvectors orient toward stratum boundaries
(bnd_align rises from 0.020 to 0.154). The crease structure is real.

## Timing — three phases

**Phase 1 — Clumsy fold (step0 → step64):**
Behavioral metrics collapse (mean_h drops massively in Sub-B). The upper layers
shape behavior fast via gradient. The embedding table is unchanged: isotropy=0.82,
gap=1.01, bnd_align=0.02 — still random. The step64 behavioral change is entirely
driven by upper layers.

**Phase 2 — Crease scoring (step256 → step4000):**
The embedding table develops crease structure. Isotropy collapses (0.81 → 0.21),
gap grows (1.02 → 1.43), boundary alignment rises (0.02 → 0.15). Concurrent with
behavioral stabilization (Sub-B: H[t] dynamics plateau at step4000). The gradient
signal at the embedding level is slow and cumulative — it reads off where the upper
layers repeatedly needed to fold, and pre-scores those directions.
Note: at step256 the global gap opens (1.002 → 1.295) before the within-stratum
geometry moves — large-scale structure precedes fine-grained crease formation.

**Phase 3 — Precision fold (step32000 → step143000):**
Q/K matrices in L3/L4/L5 collapse to low rank (backward crystallization wave, Sub-B).
L0 crease structure is already mature and flat from step4000 onward. The upper layers
crystallize their attention matrices along crease directions that L0 has already
established. The lag between crease formation and Q/K crystallization is roughly one
order of magnitude in training steps.

**Boundary alignment relaxation:** bnd_align peaks at step4000 (0.154) and decreases
slightly to 0.109 at step143000. The leading eigenvectors are most boundary-aligned
when creases are freshest. As upper layers crystallize and take over boundary-crossing,
pressure on the embedding table relaxes — the fold mechanism above no longer needs L0
maximally oriented because it knows exactly where to apply force.

---

## Suggestive overreach ⚠️

*The following narrative fits the data but goes well beyond what is directly measured.
Treat as a generative conjecture, not a finding.*

The three phases map onto an origami metaphor: you take the sheet and fold it clumsily
into roughly the desired shape (Phase 1 — upper layers drive behavior). You observe the
structure — where did the material want to bend, where did the constraint intersections
land? You apply creases at the right places (Phase 2 — embedding table pre-scores fold
directions from accumulated gradient signal). Then you fold again, with precision
(Phase 3 — Q/K matrices crystallize along the pre-scored lines, the fold is now clean).

Under this reading: the embedding table is not a passive lookup table that upper layers
write to. It is an active participant in a two-stage process — receiving rough gradient
signal from the clumsy early fold, organizing that signal into crease geometry, and then
providing pre-scored fold directions for the upper-layer crystallization that follows.
The sheet remembers where it was bent.

What would strengthen or kill this: show that the Q/K low-rank directions in L3/L4/L5
at step143000 are aligned with the L0 crease directions established at step4000. That
is the direct measurement of "upper layers folding along pre-scored lines." Not done here.

---

## Open questions

1. **Stratum identity:** are the 20 k-means strata semantically interpretable? The
   stratum with highest boundary alignment may contain gate-prone tokens (' of', ' to',
   ',', '-') that habitually live near stratum boundaries — the direct connection to
   the gate taxonomy.

2. **Step256 coincidence:** the onset of crease formation (step256 → step1000) coincides
   with the step256 bounce in activation space (model temporarily more uncertain, Sub-B).
   Connection unclear — possibly the same transition seen from two projections.

3. **Size scaling:** is crease formation timing model-size dependent? Pythia-160M/410M
   would test whether the three-phase structure generalises and whether the lag between
   Phase 2 and Phase 3 scales with depth.
