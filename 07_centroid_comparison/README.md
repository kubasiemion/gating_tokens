# centroid_comparison — Are the attractor poles model-invariant?

*Started 2026-04-20 · experiments/07_centroid_comparison/*

---

## Motivation

The cross-model geometric invariance claim — that GPT-4o and Flash occupy similar
positions in the (H, dH/dt) phase portrait — was never directly tested. The Flash
section analysis in `sections/` used GPT-4o centroids applied to Flash data, not
independently fit Flash centroids. `trajectory_artifacts_flash.json` is a copy of
the GPT-4o artifacts.

The transition matrices were the comparison object; pole positions were assumed
shared. This experiment tests that assumption.

---

## The geometric claim

Under the theoretical frame, the four section states correspond to attractor basins
in the (H, dH/dt) phase portrait. The claim is that these basins exist at similar
positions across models — that the basin topology is in Language (the task), not
in any particular model architecture.

This is a stronger and less tautological claim than the h_start gap:
- The h_start gap follows algebraically from classifying by entropy trajectory
- The centroid positions are structural: if Flash independently finds the same poles,
  the topology is in the training data, not in the fitting procedure

---

## Conjecture

k=4 centroids fit independently to Flash sections land near the GPT-4o centroids.
Specifically:
- The mean_H values for matched states differ by < 0.05
- The inter-basin distance (wired_tight ↔ deep_vacuum in mean_H) is similar
- The overall centroid L2 distance (in original feature space) is small relative
  to within-cluster variance

**Anticipated complication:** deep_vacuum is absent from Flash in the GPT-4o-labeled
analysis. If k=4 is fit independently to Flash, the fourth cluster may not correspond
to deep_vacuum at all — it may split wired_prose or shallow_vacuum. The appropriate
k for Flash may be 3, not 4. The silhouette sweep will determine this.

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| Flash k=4 independent centroids match GPT-4o (Δmean_H < 0.05 per state) | Geometric invariance confirmed — topology is model-independent |
| Flash centroids differ substantially in position | Topology is model-specific; cross-model framing needs qualification |
| Flash silhouette favours k=3, not k=4 | deep_vacuum is not a Flash attractor; four-state vocabulary is GPT-4o-specific |
| Flash k=4 fourth cluster ≠ deep_vacuum (different mean_H, different character) | Pole structure differs — naming by GPT-4o vocabulary is not appropriate for Flash |

---

## Results (2026-04-20)

Silhouette scores for Flash independently fit:

| k | silhouette |
|---|-----------|
| 2 | 0.319 |
| 3 | 0.223 |
| 4 | 0.175 |
| 5 | 0.178 |
| 6 | 0.185 |

Flash prefers k=2. The four-state vocabulary is GPT-4o's natural geometry,
not Flash's.

Centroid positions — mean_H per state (threshold Δ < 0.05):

| state | GPT-4o | Flash | delta | match? |
|-------|--------|-------|-------|--------|
| wired_tight | 0.214 | 0.115 | −0.100 | NO |
| wired_prose | 0.405 | 0.247 | −0.159 | NO |
| shallow_vacuum | 0.610 | 0.380 | −0.230 | NO |
| deep_vacuum | 0.732 | 0.483 | −0.249 | NO |

Inter-basin distance WT↔DV (mean_H): GPT-4o 0.517, Flash 0.368.

Flash "deep_vacuum" at mean_H=0.483 sits inside GPT-4o's shallow_vacuum range.
Flash's fourth cluster is not deep_vacuum — it is the highest-H uncommitted state
that Flash can reach, which corresponds to GPT-4o's middle range.

### Interpretation

The absolute pole positions differ, but the result is expected — not a
falsification.

The compressed Flash basin structure is the direct consequence of distillation
removing deep_vacuum. This is documented in `sections/README.md`:
*"deep vacuum is the primary casualty of distillation."* Without deep_vacuum
pulling the high-H end of the spectrum, all Flash states shift downward. The
inter-basin distance shrinks accordingly (0.517 → 0.368).

What survives:
- The relative topology (ordering WT < WP < SV < DV in mean_H) is preserved
- The transition structure (WT self-loop, SV→vacuum gradient) captures the
  meaningful dynamics; this was the intended comparison object in sections/

What does not survive:
- Absolute pole positions are model-specific
- The four-state vocabulary is GPT-4o-centric; Flash's natural clustering is k=2
  (committed vs uncommitted)

### Consequence for the h_start gap

If Flash basins are compressed across the board, the h_start gap (0.201 vs 0.202)
cannot be explained by shared absolute pole positions. The h_start gap is not
measuring basin separation — it is measuring prompt-imposed opening constraint.
The same prompts (perpetuity, forecasting) impose the same opening entropy
structure on any model, regardless of where that model's basins sit. The gap
is in the task, not in the attractor topology.

Experiments 06 and 07 together separate two claims that were conflated in P3DC:
1. Opening entropy gap ~ 0.20 across models — this reflects task structure, not model structure
2. Geometric invariance of pole positions — this is model-specific, compressed by distillation

---

## Tooling

`sections/fit_centroids.py` — general tool introduced by this experiment:

```
python sections/fit_centroids.py \
    --inp   sections/sections_flash.jsonl \
    --model gemini-2.5-flash \
    --out   sections/trajectory_artifacts_flash_independent.json

python sections/fit_centroids.py --compare \
    sections/trajectory_artifacts.json \
    sections/trajectory_artifacts_flash_independent.json
```

This replaces the previous practice of silently copying GPT-4o artifacts for new
models. Any future model (Pro, o3, etc.) can be fitted and compared with the same
tool.

---

## Design

1. Run `fit_centroids.py` on `sections/sections_flash.jsonl`
2. Inspect silhouette scores — does k=4 win, or does Flash prefer k=3?
3. Name clusters by mean_H rank (ascending → wired_tight, wired_prose,
   shallow_vacuum, deep_vacuum)
4. Run `--compare` against GPT-4o `trajectory_artifacts.json`
5. Report: per-state mean_H delta, inter-basin distance, L2 distance in feature space

---

## Reinterpretation (2026-05-14)

The k-means clustering and "attractor basin" language in this experiment describe
real structure, but the mechanism is now better understood. The features being
clustered (mean_H, gh_mean, speed, loops100) are all derived from Gaussian-smoothed
H_raw, which is a KDE of the underlying gate-token point process — not a smooth
orbital trajectory in any dynamical-systems sense.

**What remains valid:**
- Flash's compression relative to GPT-4o is a genuine empirical finding: Flash
  produces responses with lower spread across commitment states, preferring k=2
  over k=4 clustering.
- The per-state mean_H deltas and inter-basin distances are valid descriptive
  statistics of gate-density patterns across models.
- The k=4 vs k=2 asymmetry likely reflects Flash generating less phase-separated
  responses — gate-tokens more uniformly distributed rather than clustered into
  distinct dense/sparse phases (consistent with Gemini's lower spectral coherence
  in exp 15: 60% significant vs GPT-4o 81%).

**Language that needs updating:**
- "attractor basin" → "gate-density regime"
- "orbital compression" → "reduced gate-density variance"
- "basin geometry" → "gate-clustering pattern"

See `experiments/16_token_walk/gate_density_theory.md` and
`experiments/17_gate_density/README.md`.

---

## Files

```
README.md                   this file
run.py                      wrapper: fit Flash, compare, write results
results.json                comparison table (written by run.py)
```
