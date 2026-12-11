R1. Cluster-count sweep

Repeat with:

k = 10, 20, 40, 80, 160

Track:

str_gap
isotropy
bnd_align

Goal:

Show that crease emergence is not an artifact of k=20.

R2. Alternative partitions

Replace k-means with:

Gaussian mixtures
spectral clustering
random Voronoi partition (negative control)

Goal:

Demonstrate that anisotropy is a property of the geometry, not the clustering algorithm.

R3. Null calibration

Construct synthetic clouds having:

same covariance spectrum
random orientation

Measure expected bnd_align.

Goal:

Put a p-value or z-score on the observed alignment.

Right now 0.154 is hard to interpret.

Priority 2 — Rails vs scars

This is the most important discriminant.

R4. Update-flow projection

For each checkpoint:

ΔE
t
	​

=E
t+Δ
	​

−E
t
	​


Project onto crease directions identified at step4000.

Measure:

r(t)=
∥ΔE
⊥
	​

∥
∥ΔE
∥
	​

∥
	​


Prediction:

origami model:
r > 1

Persistent preference means rails.

R5. Crease persistence

Track the step4000 principal directions forward.

Measure:

cos(v_4000, v_t)

through training.

Question:

Do creases remain stable after formation?

This is the geometric version of memory.

Priority 3 — Cross-layer coupling

This is where the story becomes mechanistic.

R6. Alignment with Q/K crystallization

The obvious one.

Compare:

L0 crease directions at step4000

against

dominant Q/K singular vectors

later.

Even weak but systematic alignment would be exciting.

R7. Lead-lag analysis

For each checkpoint:

crease_strength(t)
QK_rank(t)
behavior_metric(t)

Compute lagged correlations.

Question:

Which signal consistently leads which?

You already have hints, but formalizing this matters.

R8. Predictive power test

Train a tiny regression:

future Q/K rank collapse
~
current crease statistics

If early crease metrics predict later crystallization, the causal story gains weight.

Priority 4 — Gate hypothesis

Your open question #1 is potentially rich.

R9. Boundary-token enrichment

For tokens near stratum boundaries:

measure enrichment of:

punctuation
articles
prepositions
high-frequency glue tokens

Prediction:

If gates are real, these should be overrepresented.

R10. Boundary-crossing frequency

Run corpus statistics.

For each token estimate:

how often local context causes
representation to switch strata

Then correlate with boundary alignment.

This directly connects geometry to usage.

Priority 5 — Falsifiers

Every program needs a guillotine.

F1. Direction scrambling

Randomly rotate crease directions within strata.

If all downstream correlations survive:

crease interpretation weakened
F2. Early-direction irrelevance

If step4000 directions show no predictive relationship whatsoever to:

future embedding updates
Q/K structure
behavior

then creases are likely historical scars.

F3. Model-size scaling

Run:

70M
160M
410M

Prediction from origami picture:

rough fold
→ crease formation
→ crystallization

should persist,

while timing ratios may scale with depth.

If the sequence disappears entirely, the mechanism is probably not fundamental.

If I had to rank them

Top three:

R4 Update-flow projection (rails vs scars)
R6 Alignment between L0 creases and later Q/K directions
R1/R2 Robustness to clustering choices