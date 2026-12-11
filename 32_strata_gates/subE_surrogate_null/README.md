# Sub-experiment E — Surrogate Null for L0 Crease Geometry

**Status:** Complete 2026-06-09.
**Parent:** Exp 32 — Strata and Gates
**Refines:** Sub-D (L0 Crease Geometry)
**Script:** `../l0_surrogate_null.py`
**Output:** `../results/l0_surrogate_null.json`, `../results/l0_surrogate_null.log`

---

## Why this experiment exists

Opus critique of Sub-D (cold read, no priors):

> PD0 says strata stay isotropic throughout training. Nobody who has looked at
> trained embedding tables would predict that. The development of strong global
> anisotropy — the narrow-cone / representation-degeneration phenomenon — is one
> of the most robustly replicated facts about these matrices. A gradient-trained
> passive lookup table develops it too. So PD0 was false before the experiment ran,
> for reasons that have nothing to do with folds, creases, or upper layers.
> Every number in the table is what you'd expect from global anisotropy alone,
> pushed through k-means + PCA. He falsified a null no one held and skipped the
> null that would have hurt.

The critique is correct. PD0 was a strawman. The null that matters: does the trained
embedding table show boundary alignment **beyond** what is explained by its global
covariance structure? If global anisotropy alone explains bnd_align=0.154, then
Sub-D showed nothing beyond a known phenomenon.

---

## Method

For each target checkpoint:
1. Load trained embedding table E (50304 × 512)
2. Fit global PCA on E — captures the full global covariance structure
3. Generate N=20 surrogate tables by sampling N(0, global_cov): same shape, same
   global anisotropy, no additional local structure
4. K-means cluster each surrogate (k=20, same parameters as Sub-D)
5. Compute isotropy, gap, bnd_align for each surrogate
6. Compare trained metrics to surrogate distribution: z-score and p95 threshold

The surrogate has the same global anisotropy by construction. Any excess in the
trained table is local structure beyond global shape.

---

## Results

```
                    trained    surr_mean   surr_p95    z        verdict
step4000
  bnd_align:        0.154       0.074       0.099     +5.24    SIGNAL
  isotropy:         0.207       0.551        —       −120.17   SIGNAL
  gap:              1.430       1.035        —       +139.60   SIGNAL

step143000
  bnd_align:        0.109       0.068       0.084     +3.54    SIGNAL
  isotropy:         0.209       0.576        —        −76.88   SIGNAL
  gap:              1.415       1.045        —        +61.62   SIGNAL
```

---

## Verdicts

**Surrogate null REJECTED at both checkpoints.** bnd_align exceeds the surrogate
p95 at both step4000 (0.154 vs p95=0.099, z=+5.24) and step143000 (0.109 vs
p95=0.084, z=+3.54). There is boundary alignment structure in the trained embedding
table that is not explained by its global covariance.

**Opus was partially right:** global anisotropy does produce spurious bnd_align
(surrogate baseline 0.074, not zero). This is the confound Sub-D missed. PD0 was
the wrong null.

**The core claim survives with correction:** the trained table's bnd_align is more
than double the surrogate mean (0.154 vs 0.074 at step4000) at z=+5.24. Local
inter-stratum orientation exists beyond global shape. The crease structure is real —
but it must be stated as "bnd_align exceeds anisotropy-matched surrogate at z=+5.24,"
not as "PD0 falsified."

**Isotropy and gap:** both also far exceed surrogate (z=−120, z=+140). Within-stratum
compression and elongation are beyond global anisotropy too. The trained strata are
more needle-like than a Gaussian with the same global shape — additional local
compression at the cluster level, on top of the global cone collapse.

**Phase 3 relaxation holds:** bnd_align z drops from +5.24 (step4000) to +3.54
(step143000). The signal weakens but remains significant. Consistent with Sub-D's
Phase 3 interpretation: upper layers crystallize and take over boundary-crossing,
reducing the demand on L0 for maximal boundary orientation.

---

## What this licenses — and what it doesn't

**Licensed:** the trained embedding table has local inter-stratum orientation structure
that is not explained by global anisotropy. Something about training causes within-stratum
leading eigenvectors to point toward neighboring strata more than a matched Gaussian
would. This is a real geometric property of the trained embeddings.

**Not licensed:** whether this structure is a *hinge* in the origami sense — symmetric
across the boundary, face-to-face, with a lower-dimensional crease region. The surrogate
null only establishes that the signal is real. It does not establish that it has the
geometric character the origami picture requires.

The discriminating tests — mutual alignment, face-to-face distance ratio, boundary
token ID drop — are the subject of Sub-F.

---

## Correction to Sub-D

The Sub-D README should be read with the following amendment:

- "PD0 FALSIFIED" → correct but for the wrong reason. PD0 was a strawman.
- "The crease structure is real" → survives, but the evidence is the surrogate
  null result (z=+5.24), not the raw bnd_align number alone.
- The suggestive overreach section (⚠️) remains correctly flagged.
- The three-phase timing narrative is unaffected — it describes when the signal
  develops, not whether it is real. The surrogate null confirms the signal is real.
