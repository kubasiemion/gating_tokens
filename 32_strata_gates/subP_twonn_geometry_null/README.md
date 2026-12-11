# Sub-experiment P — TwoNN Geometry Null and Sub-L Estimator Audit

## Question

Does TwoNN correctly estimate intrinsic dimension across different geometries,
including k-branch stars? And what does TwoNN give for the actual Pythia embedding
vectors, replacing the LB-MLE used in Sub-L?

## Motivation

Fable 5 audit (2026-06-10): Sub-L used Levina-Bickel MLE with values exceeding ambient
dimension (Q3 median=13195 in 512D, middle=9409) — unambiguous saturation. Fable's
critique: "a star of k one-dimensional branches reads as dimension ≈ 1 with multiplicity,
not dimension k." If TwoNN also inflates at branch junctions, the Q3 high-LID result
could be a junction artifact rather than genuine high dimensionality. This sub-experiment
tests both claims empirically.

## Results

### Synthetic calibration (n=2000, ambient 512D, TwoNN k=3)

| geometry | true d | LID global | LID branch | LID junction |
|---|---|---|---|---|
| 1D line | 1 | **1.1** | — | — |
| 2D disk | 2 | **2.0** | — | — |
| 3-sphere surface | 3 | **3.0** | — | — |
| 10D ball | 10 | 8.8 | — | — |
| 6-star (thin, 1D branches) | 1 | **1.0** | 1.0 | **1.1** |
| 6-star (thick, 2D branches) | 2 | **2.1** | 2.1 | 2.0 |
| 6-star (512D orthogonal dirs) | 1 | **1.0** | 1.0 | 1.0 |
| 6 clusters (local ≈50D) | ~50 | 16.3 | — | — |
| 512D random (ambient) | 512 | 130.3 | — | — |

**TwoNN is accurate for d=1, 2, 3 manifolds.** The 6-branch star gives LID ≈ 1.0
everywhere, including at the junction (1.1, barely above branches). This holds regardless
of whether branches point in 6D or 512D ambient space. **Fable's critique is correct:**
branching geometry does not inflate TwoNN. The estimator reads k-dimensional branching as
dimension 1 because r2/r1 at a junction still tracks the nearest two neighbors, which are
typically along one branch (or the two nearest branches, still giving a 1D ratio). The
junction is a singularity, not a high-dimensional region.

Note: TwoNN substantially underestimates at high dimension (512D random → 130.3, not 512).
All reported values should be interpreted as lower bounds in genuinely high-dimensional
settings.

### Sub-L audit — TwoNN on Pythia-70M embedding matrix

| zone | n | LID (TwoNN) | Sub-L LID (LB-MLE k=50) |
|---|---|---|---|
| Q1 | 629 | **28.1** | 163 |
| Q2 | 629 | **26.3** | 141 |
| Q3 | 629 | **49.7** | 13,195 |
| Q4 | 629 | **157.3** | 2,627 |
| middle | 22636 | **15.0** | 9,409 |
| interior | 25152 | **9.2** | 778 |
| switchboard | 2516 | **53.6** | 454 |

**Q3/Q1 ratio under TwoNN: 1.8× (Sub-L LB-MLE reported 81×).** The 81× was entirely
estimator saturation. Under the correct bounded estimator, Q3 is modestly elevated
relative to Q1 but not dramatically so.

## Findings

### Finding 1: The 81× ratio is an LB-MLE artefact (CONFIRMED)

TwoNN gives Q3/Q1 = 1.8×. The LB-MLE gave 81× because Q3 tokens (rare, diverse) have
nearly flat distance profiles (all k=50 neighbors at roughly equal distances), causing
LB-MLE to saturate at extremely large values exceeding ambient dimension. TwoNN, using
only the r2/r1 ratio of the two nearest neighbors, is immune to this saturation mode.

The 81× number should be struck from all quantitative claims in this program.

### Finding 2: Within the switchboard, LID is monotone with inverse frequency

| zone | TwoNN LID | approx. frequency rank |
|---|---|---|
| Q1 (most frequent) | 28.1 | most common |
| Q2 | 26.3 | 2nd most common |
| Q3 | 49.7 | 3rd most common |
| Q4 (least frequent) | 157.3 | least common |

Q4 > Q3 > Q1 ≈ Q2. The ordering is approximately monotone with inverse frequency.
This is consistent with a rarity artifact: rare tokens receive fewer gradient updates,
their embeddings remain closer to random initialization (higher effective dimensionality).
The Q3 "saddle point" hypothesis predicted a non-monotone peak at Q3 specifically; the
data is monotone. **The Q3 as special loaded-wildcard geometry is not supported by TwoNN.**

The LB-MLE Sub-L result that showed Q3 as non-monotone (Q3 median 13195 >> Q4 median
2627) was driven by the estimator saturating at different rates for different token
populations, not by true geometry.

### Finding 3: Broad structural ordering survives (switchboard > interior)

Under TwoNN:
- Switchboard (53.6) >> interior (9.2): 5.8× ratio — real and significant
- Middle (15.0) > interior (9.2): 1.6× — real but modest
- These are lower bounds (TwoNN underestimates in high-D); the true LID ordering holds

The claim that switchboard tokens collectively have higher local intrinsic dimensionality
than interior tokens survives. The claim that Q3 specifically is the "loaded wildcard"
saddle-point population (distinguished from Q1 by 81×) does not survive. The separation
is between switchboard-as-a-whole and interior, not between Q3 and Q1 within the
switchboard.

### Finding 4: Q4 is the anomalous zone, not Q3

Under TwoNN, Q4 has by far the highest LID (157.3 — approaching the 512D ambient random
value of 130.3). Q4 tokens are the rarest in the switchboard. Their embeddings may be
near-random initialization with minimal gradient convergence. They are a distinct
population: not "loaded wildcards at saddle points" but "undertrained vocabulary items
with diffuse, near-random representations."

Sub-J found the switchboard to have bimodal dynamics; this may reflect Q4 (diffuse
random) vs Q1/Q2/Q3 (converged but at different geometry types).

## Revisions to prior sub-experiments

### Sub-L

All quantitative claims citing the 81× ratio or LB-MLE values above 512 are retracted.
The qualitative finding (SW > INT in LID) is confirmed. The "two geometrically distinct
joker populations" narrative requires revision: the primary split is between the bulk of
the switchboard (Q1/Q2/Q3, LID 26–50) and the interior (LID 9.2), not between Q3 and Q1.
Q4 is a third population (near-random, LID 157).

### The Joker Window conjecture

Was blocked on "TwoNN per-token bounded estimator cross-check for Sub-L." That check is
now complete. The result: the extreme 81× LID ratio was an artefact; 1.8× is real but
modest. The conjecture's quantitative grounding is substantially weaker than presented.
The conjecture is **unblocked but substantially weakened**: Q3 tokens are modestly higher-
LID than Q1 but not dramatically so, and the ordering is consistent with rarity rather
than domain-boundary geometry.

### Sub-O (Ollivier-Ricci curvature)

Sub-O findings are unaffected: the Ollivier-Ricci computation is independent of LB-MLE
and operates on the residual stream (not static embeddings). The Sub-O L6 result
(κ Q1 < κ interior) stands.

## Files

- `../subP_twonn_geometry_null.py` — script
- `results/twonn_geometry_null.json` — full results
