# Sub-41e — Attention Distance: Local or Long-Range After Fossilization?

*Pre-registered 2026-06-15. Motivated by sub41d finding: L4 gate-token attention
entropy sharpens 9× more on rule-learnable text than topology in the step1000→step4000
window. Entropy cannot distinguish the mechanism.*

---

## The question

Sub-41d established that per-head attention entropy on gate tokens decreases in the
step1000→step4000 fossilization window for 70M on seqB — and that this sharpening is
content-specific (2× more than topology) and layer-localised (L4, 9× ratio). The
productive falsification of C3 showed the discriminating quantity is content-specificity
of sharpening, not absolute magnitude.

But entropy alone cannot tell us *why* the distribution narrows. Two mechanisms produce
identical entropy:

- **Induction-style (long-range)**: the head learns to attend to a single distant token
  — the previous occurrence of the same pattern. Narrow distribution, high distance.
- **Geometric-cache (local)**: the fold geometry encodes constraint-relevant context into
  nearby positions. The head no longer needs to look far. Narrow distribution, low distance.

These have completely different implications. The fold-geometry account predicts that
after fossilization, gate-token attention in L4 becomes *more local* on rule-learnable
text: the intersection is cheaper because it is spatially nearer in attention space.
The induction account predicts the opposite: heads get sharper by finding a more precise
long-range target.

**Primary metric**: mean attention distance on gate tokens per head, across checkpoints.
`dist[h, t] = Σ_s attn[h, t, s] · (t − s)`

Normalised by position: `rel_dist[h, t] = dist[h, t] / t` (fraction of available context
used; ∈ [0, 1] for t ≥ 1). Used for cross-text comparisons to remove sequence-length bias.

---

## New: step2000 checkpoint

Exp 41 locates the geometric percolation (L0 crease completion, gate-density collapse)
in the step2000→step4000 window. Sub-41d measured only step1000 and step4000, so it
could not distinguish whether the L4 signal begins at the crease onset (step2000) or
only appears after the crease completes (step4000).

step2000 is available on disk for both 14M and 70M. Adding it localises the attention-
distance change within the fossilization window and tests whether attention and geometry
co-vary at the same granularity the crease measurements allow.

---

## Pre-registered predictions

**D1 (direction, L4, 70M seqB):**
Mean normalised attention distance on gate tokens in L4 *decreases* from step1000 to
step4000 for Pythia-70M on seqB. The fold geometry makes gate-token resolution more
local: the relevant constraint context has been compressed into nearby positions.

Falsification: if distance *increases* (or stays flat), the L4 sharpening is not geometric
— it is induction-style long-range lookup. The fold story fails at the mechanism level.

**D2 (content control, L4, 70M topology):**
The same L4 heads show no comparable distance decrease on topology text in the same
window. Topology never geometrically percolates (Exp 41c F1); its gate-token resolution
stays long-range (or unchanged).

**D3 (capacity control, L4, 14M seqB):**
Pythia-14M shows no distance decrease in L4 on seqB. 14M achieves semantic percolation
(induction circuits form) but builds no fold geometry (Exp 41b F1). If fold geometry
drives locality, 14M should show no locality shift. Note: sub-41d showed 14M sharpens
entropy equally on seqB and topology — the absence of content-specificity there is the
capacity-control signature. We expect the same absence here.

**D4 (content-specificity ratio):**
The ratio |Δ rel_dist seqB| / |Δ rel_dist topology| (step1000→step4000) is > 1.5 for
70M and < 1.3 for 14M. Mirrors the sub-41d entropy finding (2.05× vs 0.99×) with a
directional prediction for this metric.

**D5 (layer localisation):**
Among all layers, L4 shows the largest Δ rel_dist magnitude (most negative) for 70M
seqB in the step1000→step4000 window. Sub-41d established L4 as the fossilization layer;
the distance metric should concentrate there too.

**D6 (timing within the window, step2000):**
For 70M seqB L4: the Δ rel_dist from step2000→step4000 is larger in magnitude than
the Δ from step1000→step2000. Rationale: the L0 crease completes in step2000→4000
(Exp 41, largest single gate-density-collapse window). If L4 attention distance tracks
the crease, most of the locality shift should occur after the crease begins, not before.

Falsification: if most of the shift falls in step1000→step2000 (before the crease), the
attention change *leads* the geometry — a more surprising and theoretically interesting
result.

**D7 (gate-specificity, 70M seqB L4):**
Δ rel_dist on gate tokens is more negative than Δ rel_dist on tick tokens. The locality
shift is specific to positions that require constraint re-sync, not a general compression
of attention range.

---

## Design

### Models and checkpoints

- **Pythia-14M**: step0, step1000, step2000, step4000, step143000
- **Pythia-70M**: step0, step1000, step2000, step4000, step143000

All on disk.

### Text

Same as sub-41d:
- **seqB**: counting 900→1020 (rule-learnable, geometrically percolates for 70M)
- **topology**: free-form reasoning (never percolates at any size)

### Instruments

Forward pass with `output_attentions=True, attn_implementation='eager'`. For each
layer/head/position, compute:

```
dist[l, h, t]     = Σ_s attn[l, h, t, s] · (t − s)          # raw distance
rel_dist[l, h, t] = dist[l, h, t] / max(t, 1)                # normalised ∈ [0,1]
```

Aggregate per gate/tick split (same gate detection as sub-41d: detect_gates with
θ=0.5, prom=0.3). Primary metric: mean rel_dist over gate positions per head per
checkpoint.

Delta: step4000 − step1000 (primary) and step2000 − step1000, step4000 − step2000
(timing decomposition for D6).

---

## What this does NOT cover

**Absolute locality.** We measure Δ rel_dist (change across checkpoints), not absolute
rel_dist. A head with rel_dist=0.3 at step143000 could be attending to a position ~0.3t
tokens back; whether that is "local" in a meaningful sense depends on the template period
(~26 tokens per carry cycle in seqB). A follow-on would normalise by template period.

**Which specific positions are attended.** A decrease in mean distance could mean uniform
spreading toward nearby positions, or routing from one distant target to one nearby target.
Visualising the actual attention maps on representative gate tokens would distinguish these.

**Q and K matrices.** We observe attention weights (Q·K^T post-softmax), not Q and K
projections separately. Key-vector alignment with L0 stratum boundaries — the direct test
of "K matrices rotate toward crease directions" — remains a separate experiment.

---

## Files

```
sub41e_attention_distance/
    README.md          — this file
    attn_distance.py   — script
    results/
        attn_distance.json   — per-checkpoint per-head rel_dist + delta matrices
```

---

## Results

*Run 2026-06-15. Device: CUDA. Models: Pythia-14M, Pythia-70M. Checkpoints: step0,
step1000, step2000, step4000, step143000. Texts: seqB, topology.*

### Normalised attention distance trajectory (70M, gate tokens, per-layer mean)

```
              step0   step1000   step2000   step4000
seqB   L0:   0.498      0.441      0.259      0.172
       L1:   0.499      0.086      0.134      0.167
       L2:   0.499      0.065      0.086      0.101
       L3:   0.503      0.231      0.236      0.260
       L4:   0.498      0.273      0.254      0.190  ← localises
       L5:   0.501      0.102      0.109      0.155

topology
       L0:   0.501      0.451      0.400      0.312
       L1:   0.501      0.236      0.237      0.214
       L2:   0.498      0.171      0.173      0.180
       L3:   0.501      0.393      0.432      0.427
       L4:   0.498      0.406      0.467      0.452  ← goes long-range
       L5:   0.506      0.200      0.205      0.206
```

step0: uniform ~0.5 across all layers, both texts. Step1000: L1 and L2 snap to very
short range (0.086 and 0.065 on seqB) — induction heads forming at semantic percolation.
After that the two texts diverge at L4: seqB localises, topology goes the other way.

### Prediction verdicts

| Label | Status | Notes |
|---|---|---|
| D1: 70M seqB L4 Δ rel_dist < 0 | **CONFIRMED** | Δ = −0.0833 |
| D2: 70M topology L4 \|Δ\| smaller than seqB | **CONFIRMED** | topology Δ = +0.047, opposite direction |
| D3: 14M seqB L4 no comparable decrease | **CONFIRMED** | 14M L4 Δ = +0.0496 (positive) |
| D4: content-specificity ratios | **CONFIRMED** | 70M: 1.78 > 1.5 — 14M: 0.59 < 1.3 |
| D5: L4 is most-negative layer (70M seqB) | **NOT CONFIRMED** | L0 is most negative (−0.268); L4 second (−0.083) |
| D6: 2k→4k contribution > 1k→2k (L4) | **CONFIRMED** | 1k→2k: −0.019  2k→4k: −0.064 |
| D7: L4 gate Δ more negative than tick | **CONFIRMED** | gate: −0.083  tick: +0.020 |

6/7 confirmed. D5 falsified productively (see Finding 3).

### Findings

#### Finding 1: The L4 sharpening is local — the fold-geometry story holds

D1 confirmed. 70M L4 gate attention distance decreases from step1000 (0.273) to
step4000 (0.190). The sharpening in entropy (sub-41d, −2.006 mean Δ in L4) corresponds
to attending more locally — not to locking onto a single distant target. The fold
geometry makes constraint re-sync cheaper by encoding the relevant context into nearby
positions, not by making induction-style long-range lookup more precise.

#### Finding 2: Topology L4 goes the opposite direction

Not just "smaller decrease": 70M topology L4 goes from 0.406 (step1000) to 0.452
(step4000), increasing through the fossilization window. Gate attention in L4 becomes
*more long-range* on topology while becoming more local on seqB. The divergence is
content-specific and starts in the step1000→step2000 window (topology L4 increases
while seqB L4 begins its decrease).

Content-specificity ratio at L4:
- 70M: |seqB Δ| / |topology Δ| = 0.083 / 0.047 = **1.78** (confirmed > 1.5)
- 14M: |seqB Δ| / |topology Δ| = 0.050 / 0.085 = **0.59** (confirmed < 1.3;
  14M actually localises *more* on topology than seqB at L4 — no content-specificity)

#### Finding 3: D5 falsified — L0 and L4 are jointly content-specific, not L4 alone

L0 has the largest absolute Δ rel_dist for 70M seqB (−0.268), not L4 (−0.083).
D5 is not confirmed. However, the content-specificity differential (seqB Δ − topology Δ)
is nearly identical for L0 and L4:

| layer | seqB Δ | topology Δ | differential |
|---|---|---|---|
| L0 | −0.268 | −0.139 | **−0.129** |
| L1 | +0.081 | −0.022 | +0.103 |
| L2 | +0.035 | +0.009 | +0.027 |
| L3 | +0.029 | +0.033 | −0.004 |
| L4 | −0.083 | +0.047 | **−0.130** |
| L5 | +0.052 | +0.006 | +0.047 |

L0 and L4 each carry −0.13 of content-specific locality shift. L1–L3 and L5 carry
essentially none (or go the wrong direction). The fossilization signal is a two-layer
phenomenon: the embedding layer (L0) and the penultimate layer (L4), both developing
content-specific locality in the same window.

L1 goes the opposite direction on the content-specificity differential (+0.103): induction
heads in L1 become *more long-range* specifically on seqB (0.086→0.167) while staying
roughly flat on topology (0.236→0.214). This confirms the sub-41d finding: L1 heads
broaden specifically on rule-learnable text as the fold consolidates, consistent with
induction heads relaxing as the geometric cache takes over the re-sync task.

#### Finding 4: L4 develops a gate/tick dissociation

At step0, gate and tick tokens have identical L4 attention distance (~0.50). Through
training they diverge:

| step | L4 gate | L4 tick | gate − tick |
|---|---|---|---|
| step0 | 0.498 | 0.500 | −0.002 |
| step1000 | 0.273 | 0.257 | +0.016 |
| step2000 | 0.254 | 0.310 | −0.056 |
| step4000 | 0.190 | 0.278 | −0.088 |

Gate tokens attend locally; tick tokens attend long-range. The dissociation grows
monotonically through the fossilization window and is entirely absent at random
initialisation. Mechanistically: gate tokens (re-sync points) exploit the fold geometry
to resolve constraint intersections locally; tick tokens (template) still need to look
back over the full context to maintain positional and format consistency. The fold
makes intersection cheap; it does not compress the template.

L4 tick Δ = +0.020 (longer range) vs L4 gate Δ = −0.083 (shorter range). D7 confirmed.

#### Finding 5: h5 anomaly — one L4 head goes strongly long-range on seqB

70M seqB L4 per-head Δ gate:
h0: −0.067  h1: −0.221  h2: −0.211  h3: −0.177  h4: −0.070  **h5: +0.456**  h6: −0.164  h7: −0.212

Seven L4 heads go local (range −0.07 to −0.22). Head h5 goes strongly long-range
(+0.456), moving in the opposite direction. h5 also goes long-range on tick tokens
(+0.115). This head is not captured by the gate-vs-tick dissociation — it is doing
something categorically different from its L4 neighbours in the fossilization window.
One interpretation: as other L4 heads consolidate local constraint lookup, h5 takes on
a compensatory long-range role (perhaps tracking positional context that the local heads
no longer cover). The h5 anomaly is present on seqB but not topology — it is
rule-specific, not a general training artefact.

#### Finding 6: D6 confirmed — timing is crease-aligned

L4 gate rel_dist change, 70M seqB:
- step1000→step2000: −0.019 (19% of total)
- step2000→step4000: −0.064 (77% of total)

The bulk of the locality shift falls in the step2000→step4000 window — exactly the
window in which Exp 41 locates the L0 crease completion (largest gate-density collapse,
LID cliff). Attention locality in L4 tracks the geometric percolation timeline, not the
semantic percolation onset (step1000).

For topology L4: step1000→step2000 is +0.061 (going long-range); step2000→step4000 is
−0.014 (slight reversal). The timing patterns diverge: seqB L4 shifts local during the
crease window; topology L4 shifts long-range in the same window.

### Interpretation

Sub-41d established that L4 attention *sharpens* content-specifically in the fossilization
window. Sub-41e answers what the sharpening means: gate tokens in L4 attend more *locally*.
The fold geometry built during step2000→4000 compresses constraint-relevant context into
nearby positions; L4 exploits this by shortening its attention range on gate tokens
specifically.

The gate/tick dissociation (Finding 4) is the clearest mechanistic signature: the fold
helps with re-sync events (gate tokens) but not with template tracking (tick tokens).
This matches the percolation picture precisely — the fold geometry makes rule-learnable
token intersections cheap, leaving the template structure (which does not benefit from
the fold) still requiring global attention.

D5's falsification (Finding 3) refines the layer story: both L0 and L4 develop equal
content-specific locality (−0.13 differential each), while L1 broadens content-specifically
(induction heads relaxing). The fossilization signal in attention is distributed across
at least three mechanisms — L0 locality, L4 locality, L1 broadening — operating
simultaneously in the step2000→4000 window.

### What this leaves open

**h5 identity.** The single L4 head going strongly long-range (+0.456) on seqB is the
sharpest anomaly in the data. What does it attend to? Visualising h5's attention map on
representative gate tokens at step4000 would determine whether it is attending to a
specific structural position (e.g. previous carry, sequence start) or diffusely scanning.

**L0 mechanism.** Both L0 and L4 localise content-specifically (−0.13 differential each),
but they are at opposite ends of the stack. L0 is the embedding lookup; L4 is the
penultimate representation layer. Are they responding to the same fold geometry via
different paths? L0 locality might reflect that the fold clusters rule-relevant token
embeddings into nearby positions in vocabulary space; L4 locality might be a downstream
consequence. An ablation on L0 crease structure (subK method) applied at step4000 would
test whether L0's locality is upstream of L4's.

**Key-vector alignment.** This experiment measures where attention goes. The direct test
of the fold-geometry mechanism — whether L4 key vectors rotate toward L0 stratum
boundaries in the step2000→4000 window — remains unrun.

---

### Refinement on h5 (post-analysis)

The "one interpretation" offered in Finding 5 (compensatory long-range role) was
underspecified. Crossing sub-41d and sub-41e data tightens it considerably.

In sub-41d, h5 has Δ entropy = −3.03: the most sharply sharpening head in the entire
dataset. In sub-41e, h5 Δ distance = +0.456: the most strongly long-range L4 head.
Maximum sharpening + maximum distance = attending to one specific distant token, very
precisely. That is not diffuse long-range attention and not a "compensatory" role; it is
the functional signature of an induction or copy head — a head that has, during the
fossilization window, locked onto a specific far-back position in context.

Seqb is 1545 tokens with repeated rule structure; topology is 138 tokens with no
repetition. An induction head has a rich target in seqB and no target in topology. This
explains why h5's behaviour is rule-specific (absent on topology) rather than a general
training artefact.

The corrected picture for L4 at step4000: **two qualitatively different mechanisms
coexist**. h1, h2, h3, h4, h6, h7 build the local fold cache for gate re-sync (entropy
sharpens, distance decreases). h5 is an induction head doing precise long-range lookup
on repeated rule patterns (entropy sharpens more, distance increases). Calling h5 an
anomaly presupposes all L4 heads should do the same thing — that assumption was implicit
in the prediction and was wrong.

What would confirm the induction interpretation: h5's attention map at step4000 on a
gate token in seqB should show a single sharp peak at the previous structurally
analogous position, not a diffuse long-range distribution.
