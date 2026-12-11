# Sub-L — Per-token Local Intrinsic Dimensionality

**Status:** pre-registered, not yet run  
**Script:** `l0_per_token_lid.py`  
**Model:** Pythia-70M (consistent with Sub-I/Sub-J)  
**Checkpoints:** step143000 (primary), step1000 (for PL2)  
**Output:** `subL_per_token_lid/results/lid_summary.json`

---

## Question

Sub-I established that switchboard tokens sit at the boundary of all strata simultaneously
(bottom 5% cross_dist from any stratum centroid). Sub-J showed that some switchboard tokens
have anti-persistent update dynamics (Q3, suit-conditional jokers). Robinson et al.
(2410.08993) found negative Ricci curvature at stratum boundaries in LLM representations.

**Do the switchboard tokens occupy the negatively-curved saddle-point region of the
embedding manifold?**

If they do, their k-NN neighbourhood should sample from multiple strata (locally
isotropic, higher effective dimension). Interior tokens sit deep in a single attractor
basin (neighbourhood pulled in one direction, lower effective dimension).

Per-token local intrinsic dimensionality gives a direct, computable signal.

---

## Estimator

For each token embedding x_i, find k nearest neighbours at distances r_1 ≤ ... ≤ r_k.
Levina-Bickel MLE:

```
d̂_i = [ (1/(k-1)) Σ_{j=1}^{k-1} ln(r_k / r_j) ]^{-1}
```

This is computed independently per token — it measures how the distance distribution
within the local neighbourhood deviates from a uniform spherical shell. Higher d̂ =
neighbourhood is more isotropic / less concentrated in a low-dimensional subspace.

Primary k = 50. Sensitivity checks at k = 20 and k = 100.

---

## Geometric prediction

```
interior token (basin center)
  → k-NN neighbourhood drawn entirely from one stratum
  → neighbourhood lies near a single low-dimensional subspace
  → low local LID

switchboard token (saddle point)
  → k-NN neighbourhood samples from 3–5 strata in multiple directions
  → neighbourhood is more isotropic
  → high local LID
```

This is the vocabulary-level instantiation of Robinson et al.'s claim: the points of
maximum negative Ricci curvature (saddle points between basins) are the points of highest
local intrinsic dimensionality.

---

## Pre-registered Predictions

**PL1:** `median LID(switchboard) > median LID(interior)` at step143000, with KS D ≥ 0.1.  
Falsification condition: D < 0.1, or interior > switchboard.

**PL2:** The LID gap (SW median − INT median) is larger at step143000 than at step1000.  
At step1000, basins have not yet consolidated; the strata are still forming and switchboard
tokens have not yet been "left behind" at the saddle point. By step143000, basin walls are
sharp and the distinction should be maximal.  
Falsification condition: gap shrinks or reverses from step1000 to step143000.

**PL3:** Within the switchboard, Q3 tokens (anti-persistent quartile from Sub-J, suit-
conditional jokers) have higher local LID than Q1 tokens (most frequent, stable jokers).  
Q3 tokens' update dynamics reflect oscillation between domain pulls, suggesting their
embeddings sit at the intersection of more distinct basin boundaries — more multi-strata
neighbourhood, higher LID.  
Falsification condition: Q3 median < Q1 median, or KS D < 0.1.

---

## Inputs

| File | Source |
|------|--------|
| `results/token_geography_step143000.json` | Sub-I — zone, cross_dist, pct_rank per token |
| `checkpoints/pythia-70m/step143000/` | standard checkpoint |
| `checkpoints/pythia-70m/step1000/` | standard checkpoint (for PL2) |

Zone labels from step143000 are used for **both** step comparisons in PL2, so the
same token populations are compared across time.

Q1/Q3 frequency quartile assignments within the switchboard are recomputed from a BOS
forward pass at step143000, replicating the Sub-J method exactly.

---

## Scale extension predictions (registered 2026-06-10, before running)

**PS1:** Q3/Q1 ratio ≥ 10× at Pythia-160M.  
Rationale: strata are cleaner at 160M → suit-conditional pull on word-prefix fragments
is stronger → higher local LID for Q3, same or lower for Q1.  
Falsification: ratio < 10× at 160M.

**PS2:** Q3/Q1 ratio < 10× at Pythia-14M and Pythia-31M.  
Rationale: below the threshold the strata are morphological, not semantic domains. There
is no "suit" for a token to be conditional on. The switchboard is whitespace at both
scales — all Q1–Q4 tokens are similar whitespace strings with no cross-domain pull.  
Falsification: ratio > 10× at 14M or 31M.

**PS3:** Middle zone median LID > interior median LID at all scales above threshold
(70M, 160M). At 14M/31M (below threshold), the prediction does not apply because the
zone boundaries are not semantically meaningful.  
Falsification: interior ≥ middle at 70M or 160M.

---

## Connection to Robinson et al.

Robinson et al. 2410.08993 demonstrate that LLM representation spaces form a stratified
manifold with negative Ricci curvature at stratum boundaries. Our instruments:

- **Sub-D (bnd_align):** measures crease sharpness at stratum boundaries — proxy for
  curvature direction, not magnitude
- **Sub-I (cross_dist):** identifies which tokens are closest to stratum boundaries —
  identifies the boundary *population*, not their curvature
- **Sub-L (local LID):** directly measures neighbourhood isotropy — the clearest
  computable proxy for local curvature available without constructing the full graph

If PL1 holds, we can state: the switchboard tokens are the vocabulary instantiation of
the negatively-curved boundary region in Robinson et al.'s picture. This bridges their
geometric claim (curvature of the representation space) to ours (identity of specific
tokens at those positions).

---

## Results

**Status:** Complete (2026-06-10). All three predictions tested.

### Summary table

| Zone / Group | n | median LID (k=50) | IQR |
|---|---|---|---|
| switchboard | 2516 | 454 | [83, 14879] |
| middle | 22636 | 9409 | [418, 35735] |
| interior | 25152 | 778 | [155, 25550] |
| **SW Q1 (most frequent)** | 629 | **163** | [93, 385] |
| SW Q2 | 629 | 141 | [52, 7113] |
| **SW Q3 (anti-persistent)** | 629 | **13195** | [2693, 33304] |
| SW Q4 (least frequent) | 629 | 2627 | [69, 19375] |

At step1000 (pre-consolidation), all zones are nearly indistinguishable: medians
97–103, IQRs of width ~25. The differentiation is a Phase 2/3 product.

---

### PL1: FALSIFIED

KS D=0.131, p≈10⁻³⁴ — significant, but **direction reversed**: SW < INT at all k.

```
k= 20:  SW=178   INT=304   D=0.080
k= 50:  SW=454   INT=778   D=0.131
k=100:  SW=906   INT=1548  D=0.134
```

Consistent across all neighbourhood sizes.

**Why the prediction was wrong:** The bulk of the switchboard (Q1/Q2 — punctuation,
function morphemes) forms a compact, mutually similar cluster of structurally neutral
tokens. These tokens resemble each other closely, so their k-NN neighbourhoods are
concentrated → small ln(r_k/r_j) ratios → high estimated LID? No — *concentrated*
neighbourhood means all distances are similar → ln(r_k/r_j) ≈ 0 → LID estimate →
large. But Q1 median = 163, which is low not high. The Q1 tokens have a *very tight*
compact cluster with genuinely small within-cluster distances.

Re-examination: Q1 tokens (`,`, `.`, `(`, `)`, ` the`, `'s`, `ing`) are among the most
common tokens in every domain. Their embeddings converge to a tight neutral-zone pocket
under gradient averaging. Their 50 nearest neighbours are all other structurally neutral
tokens at similar small distances — the neighbourhood is compact *and* geometrically
simple (low-dimensional). Low LID reflects that they sit in a concentrated, flat sub-
region of embedding space, not at a saddle point.

Interior tokens are deep in semantic strata. Each stratum is semantically rich — a
biology interior token's 50 nearest neighbours span diverse sub-concepts (immunology,
metabolism, anatomy). The internal diversity of the stratum gives a more isotropic
neighbourhood → intermediate LID.

The middle zone (5–50% cross_dist) has the highest median LID of all (9409). These
tokens are neither committed to a stratum nor forming a tight neutral cluster. They are
scattered across the manifold in disorganised mixed-domain neighbourhoods — the highest
local dimensionality, not the switchboard.

---

### PL2: FALSIFIED

Gap (SW − INT) = −3.53 at step1000 and −324.10 at step143000. The direction is wrong
at both checkpoints (SW < INT throughout), and the gap grows in the wrong direction.

The absolute LID values diverge dramatically from step1000 to step143000:
```
             step1000  step143000  Δ
switchboard  97.77     454.25      +356
middle       102.81    9409.06     +9306
interior     101.30    778.35      +677
```

At step1000 the geometry is essentially isotropic everywhere (all medians ~100). By
step143000, the middle zone has exploded in LID while switchboard and interior remained
relatively suppressed. Phase 2 consolidation does not just separate strata — it creates
a high-dimensional "frontier" between them (the middle zone) while compressing the
interiors and the neutral cluster independently.

---

### PL3: CONFIRMED

KS D=0.658, p≈10⁻¹²⁹. Q3 median = 13195, Q1 median = 163. **An 81× ratio within
the same switchboard zone.**

Q3 tokens (word-prefix fragments: `'icrosoft'`, `' tradem'`, `'gorithm'`, `' researc'`)
have local LID matching or exceeding the middle zone median. Their k-NN neighbourhoods
span multiple semantic domains — each Q3 token sits at the intersection of competing
stratum influences rather than at the neutral pocket. These are the tokens that match
the Robinson et al. saddle-point prediction.

Q1 tokens (punctuation, function morphemes) have low LID (163) — compact neutral
cluster, not a saddle point.

---

### Interpretation: Two geometrically distinct joker populations

The Joker Hypothesis requires refinement. The switchboard is not geometrically uniform:

**Empty wildcards (Q1/Q2):** Low local LID (~140–163). They sit in a compact,
low-dimensional neutral pocket of embedding space. Their neighbours are other neutral
tokens. Not a saddle point in the Robinson et al. sense — rather a *flat region*
between basins, compressed and self-similar.

**Loaded wildcards (Q3):** High local LID (~13000). They genuinely span multiple
semantic stratum influences. Their neighbourhoods are pulled in competing domain
directions. These are the tokens most consistent with the Robinson et al.
negatively-curved boundary geometry.

The Q4 bimodal distribution (median 2627, IQR spanning ~69 to ~19374) likely reflects
the bimodal structure found in Sub-J: frozen (low-mag, low-LID) and structurally
neutral (high-LID) tokens mixed in the rare-token tail.

**Revised statement:** The Robinson et al. saddle-point geometry is instantiated by the
*Q3 sub-population* of the switchboard, not by the switchboard as a whole. The Q1
neutral cluster is a distinct geometric object — a compressed pocket rather than a
saddle. Both are jokers; they serve the same routing function by different geometric
mechanisms.

**Middle zone as the manifold frontier:** The unexpected finding is that the middle zone
has the highest local LID. These tokens are not "between" strata in a neutral sense —
they are at the highest-entropy region of the manifold, with maximally mixed, multi-
domain neighbourhoods. They may represent tokens in the process of stratum assignment
that never fully committed, or tokens with genuinely multi-domain semantics that the
model cannot cleanly assign. This warrants its own investigation.

---

## Scale extension results (2026-06-10)

Ran Sub-L on all four Pythia sizes. Results table (k=50, step143000):

```
model       d     sw_med   mid_med   int_med   Q1_med   Q3_med   Q3/Q1   SW>INT?
----------- ----  -------  -------   -------   ------   ------   -----   -------
pythia-14m   128       48      424       443       21       33    1.6×    NO
pythia-31m   256      387      778       481      425       84    0.2×    NO
pythia-70m   512      454     9409       778      163    13195   81.0×    NO
pythia-160m  768     3643     3871       812     3591     3943    1.1×    YES
```

### PS1: FALSIFIED (Q3/Q1 = 1.1× at 160M, not ≥ 10×)

The word-prefix fragment tokens that were Q3 at 70M are no longer in the 160M
switchboard — they have been promoted to specific sub-strata by the finer
representational resolution at 160M (consistent with Sub-K). The 160M switchboard is
whitespace; its Q3 slot is medium-frequency whitespace tokens, which have no
suit-conditional property. Q1, Q2, Q3 all cluster around 3600–4200 (nearly identical);
only Q4 (rarest whitespace) is low (298). The mechanism of suit-conditional pulling does
not operate when the switchboard no longer contains word-prefix fragments.

**The Q3/Q1 ratio peaks at 70M and collapses on both sides.** This is a window
phenomenon: the mechanism requires (a) semantic strata to have formed (above the
threshold) and (b) the ambiguous tokens to not yet have been promoted to sub-strata.
70M is the only size where both conditions hold simultaneously.

### PS2: CONFIRMED at both 14M and 31M

Q3/Q1 = 1.6× at 14M, 0.2× at 31M (both < 10×). Below the capacity threshold, the
switchboard is whitespace and the frequency-quartile structure within it reflects
whitespace context-specificity, not semantic domain-straddling. At 31M the ratio inverts
(Q3 < Q1) because medium-frequency whitespace tokens (Q3) are more context-specific
(e.g., 4-space Python indentation) than most-frequent whitespace (Q1), giving more
homogeneous, lower-LID neighbourhoods.

### PS3: CONFIRMED at 70M and 160M; reversed at 14M

Middle > interior at 31M (778 vs 481), 70M (9409 vs 778), and 160M (3871 vs 812).
At 14M, interior (443) > middle (424) — reversed. The middle-zone frontier effect
emerges between 14M and 31M and strengthens monotonically above threshold.

### The SW/INT direction flip at 160M

At 14M, 31M, 70M: SW < INT (switchboard lower than interior).  
At 160M: **SW > INT** (D=0.174, p≈10⁻⁶¹) — direction reversed.

This is the Robinson et al. prediction held at 160M, not 70M. At 160M:
- Interior tokens sit in tightly compressed semantic basins (biology, code, verb classes).
  Their 50 nearest neighbours are all within the same domain → concentrated neighbourhood
  → low LID (812).
- Whitespace switchboard tokens span multiple basin boundaries — at 160M these are the
  truly irreducible cross-domain tokens, genuinely sampled from diverse contexts →
  high LID (3643).

At 70M, the switchboard contained Q1 tokens (punctuation) that formed a tight neutral
cluster (LID=163), keeping the switchboard median below interior. At 160M, punctuation
and function morphemes have been absorbed into sub-strata, leaving only cross-domain
whitespace in the switchboard — and this genuinely spans multiple strata.

**Summary:** The Robinson et al. saddle-point geometry holds at 160M for the entire
switchboard. At 70M it holds only for Q3 tokens within the switchboard. The Q1 neutral
cluster (punctuation at 70M, whitespace at 160M) is only a genuine saddle in the 160M
geometry — in the 70M geometry it is a compressed pocket with its own low-dimensional
structure. As scale increases and strata sharpen, the neutral-zone tokens become
genuinely saddle-like because the basins on either side are more tightly compressed.
