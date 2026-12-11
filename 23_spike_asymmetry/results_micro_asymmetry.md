# Exp 23 — Micro Asymmetry Check (post-surrogate)

## Question

Does the spike shape asymmetry (exit/entry slope ratio) show any signal
specifically at committed gate tokens — high committed_frac responses where
fibers are more active and synchronization events should be stronger?

## Method

Join spike_shapes.tsv (Stage 1a) with texture.tsv (Stage 1b) on (source,
gate_pos) to recover computed committed_frac per gate token. Split by
tercile. Filter: both slopes > 0.05 (isolated spikes only), |ratio| < 10
(outlier exclusion). N=12,948 gate tokens.

## Results

| Subset | n | mean ratio | median ratio | >1 fraction |
|---|---|---|---|---|
| ALL | 12,948 | +1.066 | +1.000 | 0.464 |
| high-cf (committed) | 4,278 | +1.072 | +1.000 | 0.476 |
| mid-cf | 4,363 | +1.086 | +1.000 | 0.465 |
| low-cf (leisure) | 4,307 | +1.039 | +0.999 | 0.450 |

Median = 1.000 exactly across all terciles. The >1 fraction is below 0.5
everywhere — if anything, slightly more spikes are entry-steeper than
exit-steeper. No gradient across committed_frac.

## Interpretation

The micro asymmetry is absent at the individual gate level regardless of
regime. The spike shape is symmetric whether the trajectory has purpose or
not. This is not noise — it is a stable result across 12,948 gate tokens
spanning the full range of committed_frac.

The carrier maintenance event is genuinely symmetric. Individual gate tokens
— recurring synchronization checks within a stable regime — are cheap,
fast, and symmetric in both committed and leisure generation. The cost
asymmetry predicted by the barrier model (binding expensive, unbinding
gradual) does not appear at this scale.

The asymmetry, if it exists, lives at the regime-crossing scale. The
+0.213/−0.164 C→U/U→C depth asymmetry already documents a crossing-level
asymmetry. That asymmetry is real. Whether it is driven by barrier
synchronization or by the simpler structural explanation (the two H
distributions have different geometry and the classifier labels the
crossing at different phases of the spike) remains untested.

The individual gate token is the wrong unit for this conjecture.
