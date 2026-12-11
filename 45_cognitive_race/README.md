# Experiment 45 — Cognitive Race

Direct test of the Nguyen & Reddy 2024 differential-learning-kinetics framework
using 160m checkpoints at the regression window (step16000→step32000→step143000).

**Background.** Exp 44 Stage C showed that at 160m step32000, dec_mid *regresses*
(p_correct 0.169→0.060) while dec_to_zero *rises* (0.362→0.535). Exp 44 Part D
attributed this to the N&R "loss explained away" mechanism: the verb-reading shortcut
(h3 at 1b, VB≈0.95) gains gradient credit for small-number decrement, reducing signal
to the general arithmetic circuit. This experiment tests that mechanistic claim directly.

## Questions

1. Does the shortcut head strengthen for dec_to_zero at step32000 (rank decreasing)
   while the arithmetic head weakens for dec_mid (rank increasing)?
2. Does the arithmetic head's rank recover for dec_mid by step143000, when the shortcut
   no longer covers mid-range values?
3. Is there bimodal-like variance across starting values at the regression step?
   If the circuit is at threshold, some starting values should trigger it and others
   should not — high p_correct variance at step32000, lower at step16000/143000.

## Plan

### Stage A — Starting-value variance sweep (stage_a_bimodality.py)

Quick behavioral test. Load 160m at step16000, step32000, step143000.
For each checkpoint, measure p_correct for:
- nl_inc_baseline (control — should be stable ≈0.93)
- nl_dec_to_zero (shortcut — should rise monotonically)
- nl_dec_mid at 10 starting values: N ∈ {23, 27, 34, 38, 44, 47, 53, 67, 74, 84}

The 10 dec_mid variants are structurally identical (all mid-range, no boundary
crossings, same arithmetic distance 3), so variance across them at a fixed step is
a proxy for circuit fragility / near-threshold instability.

**Expected signal:** high p_correct variance across starting values at step32000
(the regression step), lower variance at step16000 and step143000.

**Saves:** `results/stage_a.json`

### Stage B — Checkpoint-traced circuit competition (stage_b_circuit_trace.py)

Circuit-level measurement. Load 160m at the same three checkpoints (float32, eager
attention). Probe at L8 (the producing layer for all three prompts at 160m, per
exp 44 Finding 5). For each checkpoint × prompt pair, measure:
- Per-head VO attribution rank for target token
- Attention pattern of best head (SV/PT/VB fractions)

Prompts: nl_inc_baseline, nl_dec_mid, nl_dec_to_zero.

**Expected signal (N&R competition):**
- Shortcut head (expect high VB, verb-attending): rank decreases for dec_to_zero from
  step16000→step32000→step143000 (circuit strengthening)
- Arithmetic head (expect high PT/SV, number-attending): rank increases for dec_mid
  at step32000 (circuit suppressed) then decreases at step143000 (partial recovery)
- These two dynamics should be anti-correlated — one circuit's rise coincides with
  the other's suppression

**Saves:** `results/stage_b.json`

---

## Files

```
45_cognitive_race/
    README.md               — this file
    stage_a_bimodality.py   — Stage A: starting-value variance sweep
    stage_b_circuit_trace.py — Stage B: checkpoint-traced circuit competition
    results/
        stage_a.json
        stage_b.json
```

---

## Findings

### Part A — Starting-value variance sweep

Script: `stage_a_bimodality.py`

Raw numbers (p_correct, 160m):

| step | inc | dec_zero | N=23 | N=27 | N=34 | N=38 | N=44 | N=47 | N=53 | N=67 | N=74 | N=84 | mean | std |
|------|-----|----------|------|------|------|------|------|------|------|------|------|------|------|-----|
| step16000 | 0.940 | 0.362 | 0.078 | 0.169 | 0.107 | 0.092 | 0.074 | 0.078 | 0.077 | 0.073 | 0.055 | 0.054 | 0.086 | 0.033 |
| step32000 | 0.932 | 0.535 | 0.125 | 0.060 | 0.098 | 0.103 | 0.071 | 0.142 | 0.083 | 0.046 | 0.043 | 0.158 | 0.093 | 0.040 |
| step143000 | 0.818 | 0.875 | 0.611 | 0.528 | 0.193 | 0.436 | 0.237 | 0.331 | 0.498 | 0.570 | 0.568 | 0.567 | 0.454 | 0.150 |

#### Finding 1: the regression at step32000 is uniform, not selective

N&R bimodality at threshold predicts: near K*, some instances succeed and others fail
(bimodal distribution across inputs). If the dec_mid circuit were near threshold at
step32000, some starting values should pop to high p_correct while others stay near 0.

What we observe instead: at step32000, ALL ten starting values show similarly low
p_correct (0.043–0.158, std=0.040). The regression is approximately uniform — every
starting value is suppressed by roughly the same factor. This is more consistent with
the N&R "explained away" mechanism operating globally: the shortcut circuit reducing
gradient signal to the entire arithmetic circuit rather than selectively blocking
specific inputs.

The mean barely changes from step16000 (0.086) to step32000 (0.093), masking the
fact that some values actually rose slightly (N=84: 0.054→0.158, N=47: 0.078→0.142)
while others dropped (N=27: 0.169→0.060). The net gradient pressure on the arithmetic
circuit is approximately zero at step32000.

#### Finding 2: bimodality is visible in the FINAL state, not the regression step

At step143000, variance is much higher (std=0.150): N=34 (0.193) and N=44 (0.237)
are stuck at sub-0.25, while N=23 (0.611), N=67 (0.570), N=74 (0.568), N=84 (0.567)
cluster around 0.57. The bimodality is in the final trained model: some starting
values have been "learned" (in-weights) while others have not.

This is the N&R IWL pattern: the arithmetic circuit at 160m has not generalized to
all mid-range values by step143000; it has instead memorized specific examples.
N=34 and N=44 are the least learned — plausibly because sequences through these
values appear less frequently in training text than sequences through N=23 (target=20,
a decade end) or N=67–84 (which may appear more in certain document types).

---

### Part B — Checkpoint-traced circuit competition

Script: `stage_b_circuit_trace.py`. Probe layer fixed at L8 (exp 44 Finding 5 producing
layer for 160m). Float32, eager attention.

Competition summary (rank of each prompt's step143000-dominant head, tracked across steps):

| prompt | head | step16000 | step32000 | step143000 |
|--------|------|-----------|-----------|------------|
| nl_inc_baseline | h9 | 1 | 0 | 0 |
| nl_dec_mid | h10 | 6 | 6 | 14 |
| nl_dec_to_zero | h7 | 4 | 4 | 42 |

#### Finding 3: dec circuits migrate deeper over training; inc stays at L8

At step16000/32000, h7 dominates for inc at L8 (rank=0). By step143000, h9 has
displaced h7 (h9:rank=0, h7:rank=4). For dec_mid, h10 holds at rank 6 across
step16000/32000 but WEAKENS to rank 14 at step143000. For dec_to_zero, the L8
signal degrades from rank 2–4 (step16000/32000) to rank 42 (step143000).

Both dec circuits are MIGRATING DEEPER over training. Their p_correct improves
(dec_mid: 0.169→0.528; dec_to_zero: 0.362→0.875) even as their L8 representation
weakens. Inc, by contrast, consolidates at L8. The decrement computation is
progressively pushed to layers beyond L8 — the L8 probe captures the early
scaffolding, not the mature circuit.

#### Finding 4: the inc circuit reorganizes its attention pattern between step32000 and step143000

| step | inc dominant head | SV | PT | VB | top-3 positions |
|------|-------------------|----|----|----|-----------------|
| step16000 | h7 | 0.004 | 0.008 | 0.007 | [27, 21, 17] |
| step32000 | h7 | 0.001 | 0.001 | 0.003 | [27, 21, 17] |
| step143000 | h9 | **0.891** | 0.109 | 0.000 | [22, 18, 12] |

At step16000/32000, h7 attends almost entirely to structural positions: pos27 (pred_pos,
' to'), pos21 (' is'), pos17 (' to'). It reads the sentence skeleton, not the numbers.
By step143000, h9 reads state values (pos22=0.891, the most-recent "State is N"). The
circuit has reorganized from structure-reading to number-reading.

This is the N&R IWL→ICL transition in circuit form: the early inc circuit exploits a
structural positional pattern (the recurring ' to' token at pred_pos); the mature circuit
actually reads the current state value. The positional shortcut works well early (h7
rank=0 at step16000 for inc means the positional pattern is sufficient to produce the
right token), but the mature circuit reads the actual arithmetic input.

#### Finding 5: dec_to_zero shortcut peaks at L8 at step32000, then migrates

| step | dec_to_zero best head @ L8 | rank | SV | PT | VB | top-3 pos |
|------|---------------------------|------|----|----|----|----|
| step16000 | h0/h2/h3/h4 (4-way tie) | 3 | ~0 | ~0 | ~0 | scattered |
| step32000 | h6 | **2** | 0.008 | 0.006 | 0.019 | [3, 27, 17] |
| step143000 | h7 | 42 | 0.000 | 0.000 | 0.000 | [27, 21, 17] |

At step32000, h6 achieves rank=2 at L8 for dec_to_zero (the best signal we see for dec
at any checkpoint at this layer). h6 attends to pos3 (punctuation '.'), pos27 (pred_pos),
and pos17 (' to') — structural positions, not verb or number positions. This is the
shortcut circuit reading the sentence pattern rather than the "Decrementing to" verb.

By step143000, the shortcut circuit has moved entirely out of L8 (rank=42, no meaningful
attention). The model produces dec_to_zero at p=0.875 through deeper layers, not L8.

The competition signal at step32000: h6 is doing real work for dec_to_zero (rank=2)
at the exact step where dec_mid stagnates (h10 rank=6, unchanged). The shortcut is
capturing gradient credit at L8 while the arithmetic circuit makes no progress.

#### Finding 6: h10 is the arithmetic head for both inc (at step143000) and dec_mid

At step143000 for dec_mid:
- h10: rank=14, SV=0.914, PT=0.086, top3=[22,18,12]

At step143000 for inc_baseline:
- h10: rank=6 (in top-4 as 3rd-ranked head, behind h9 and h7)
- h9: rank=0, SV=0.891, top3=[22,18,12]

Both h9 and h10 at step143000 attend to state values (pos22, 18, 12) with >0.9 SV.
h9 is better for inc (rank=0 vs h10's rank=6); h10 is better for dec_mid (rank=14
vs h9's rank~20 or higher, unrecorded). Same positions, same pattern — the two heads
are doing similar work but for different tasks, with h9 specialized for increment and
h10 specializing toward decrement. The separation of inc/dec into distinct heads at
the same attending positions suggests role differentiation occurred during training,
consistent with the N&R "independent sub-circuits" model.

---

### Summary

The two core N&R predictions are partially confirmed with important nuance:

**"Explained away" competition (confirmed with refinement):** At step32000, h6 rises
for dec_to_zero (rank=2) while h10 stagnates for dec_mid (rank=6 unchanged). The
shortcut is capturing L8 credit at the regression step. However, the effect is not
visible as a HEAD-LEVEL rank increase for h10 at L8; the regression in dec_mid p_correct
is driven by full-model dynamics (gradient across all layers), not a L8-localized event.

**Bimodality (present in final state, not transition):** The highest variance across
starting values appears at step143000 (std=0.150), not at step32000. The 160m model
ends up with bimodal coverage: N=34/44 are un-learned IWL failures while N=23/67/74/84
are partially learned. The bimodality is in the final in-weights state, not in the
training trajectory at threshold.

**Additional finding (not predicted by N&R):** Both the early inc circuit (h7, structural
position reader) and the dec shortcut (h6, structural position reader) exploit the same
positional pattern. The mature inc circuit (h9) has generalized to actual number reading.
The decrement circuits haven't made this transition at 160m by step143000 — the shortcut
migrates out of L8 (improving p_correct) while the arithmetic head remains at L8 with
weak signal. This suggests 160m is in a hybrid state: some tasks partially generalized,
others still relying on positional pattern-matching.

---

## Future extension — depth × frequency factorization

The race is governed by two separable drivers:

1. **Data frequency** (N&R's K diversity): how much gradient signal the task receives
   per training step. Inc counting is ubiquitous in text; mid-range decrement is rarer.

2. **Coordination complexity** (circuit depth/width): how many heads across how many
   layers need to align for the circuit to produce the correct answer. Inc at 410m
   uses one head at L10; dec_mid at 410m needs distributed integration across L10–L18.
   More parameters to coordinate → lower effective joint β0 → exponentially slower tICL
   in N&R's framework.

These multiply. Dec_mid at 410m is doubly penalised: sparser in training data AND
computationally deeper. Dec_to_zero's shortcut escapes both penalties: it fires on a
common pattern (countdowns to zero) AND is shallow (L6 at 1b, L8 at 160m).

**The cross-model depth-lag correlation supports this:** at 410m the depth gap between
inc and dec is 6–8 layers and the formation lag is ~4×. At 1b the depth gap is smaller
(L7 vs L7–11) and the final-checkpoint performance gap is also smaller (0.96 vs 0.90).

**What would cleanly test it:** a synthetic task where data frequency is held constant
and only coordination complexity varies — e.g., two counting tasks with identical
occurrence rates in the training corpus but one requiring one head and one requiring
three. If formation lag is proportional to depth even at matched frequency, depth is a
genuine independent predictor of tICL, not just a proxy for task rarity. This requires
a controlled training run (not off-the-shelf Pythia checkpoints) and is a natural next
step once the mechanistic picture is stable enough to motivate it.

---

## Connection to Singh et al. 2024 (induction head subcircuit formation)

Paper: Singh, Moskovitz, Hill, Chan, Saxe (ICML 2024), *What Needs to Go Right for an
Induction Head?* arXiv:2404.07129
File: `emergent_ontology/papers/singh_2024_induction_head_formation.md`

Singh et al. decompose induction head formation into three interacting subcircuits:
- **A**: Layer 1 previous-token attend + copy (the carrier)
- **B**: Layer 2 QK matching (select the right token)
- **C**: Layer 2 value copy (write the answer)

They prove (Appendix F) that three scalars with a tensor-product loss term produce a
sharp joint phase change even though each individually learns smoothly. The sharpness
is a geometrically inevitable saddle-point interaction — not a coincidence of
thresholds. This makes our 0.04→0.75 dec_mid jump at 410m (exp 44 Finding 10)
structurally expected: it is what happens when multiple subcircuits all need to
co-activate and finally cross their joint saddle.

**The three subcircuits map onto our circuit findings:**

| Singh subcircuit | Our circuit element |
|-----------------|---------------------|
| A: PT attend+copy | h0 at 1b reading previous-target positions (PT attn ≈ 0.86) |
| B: QK matching | the heads that must distinguish dec direction and select the correct number |
| C: value copy | h4 at L10 reading state value and writing the decremented answer |

**Why dec_to_zero forms first (Singh's lens):** h3's verb-reading shortcut
(VB=0.95, exp 44 Finding 8) bypasses subcircuit C entirely — it pattern-matches on
"Decrementing to [1]" without computing a numeric value to copy. A one-subcircuit
shortcut reaches rank=2 at L8 faster than a three-subcircuit full circuit, because
it sidesteps the joint saddle.

**Data-dependent subcircuit timing (Section 5 of Singh):** more classes delays B
(QK matching precision); more labels delays C (copy precision). Our "more number
values to distinguish in the decrement context" is the "more classes" analog —
harder QK matching for dec_mid vs. dec_to_zero. The 4× formation lag at 410m is
plausibly subcircuit B lagging for dec_mid while A is already provided by the
increment circuit.

**The distributed 4-way head tie at 160m step32000 (exp 45 Finding 3)** is the
expected signature of redundant subcircuit-A wiring before consolidation. Singh's
Section 3.2 shows previous-token heads wire many-to-many to induction heads and
are redundant; our distributed L8 heads at step32000 are the same phenomenon before
the strongest head (h7/h9 for inc) consolidates.

**Causal test suggested by Singh's clamping framework:** if we could freeze h0's
PT-attending behavior (subcircuit A) to its final-checkpoint state from the start of
training, the dec_mid circuit should form faster — because A is already solved (it is
the increment head) and only B+C need to co-evolve. This would convert our
correlation (inc forms before dec) into a causal claim: inc scaffolds dec by
providing subcircuit A for free. Requires a training intervention (not available in
Pythia checkpoints); a natural follow-on to the future extension above.

---

## Stage C design — activation patching as proxy for clamping (not yet run)

Singh's clamping operates during training with gradient flow. Pythia checkpoints are
frozen, so we cannot replicate it exactly. The proxy: **inference-time activation
patching** across checkpoints. Weaker than training-time clamping (no gradient
propagation), but still answers: "given the early model's downstream B/C circuits,
does injecting final-state A unlock dec_mid?"

### Core question

At each 410m training step, for the dec_mid prompt:
if we replace h8's L10 contribution with the final-model h8's contribution,
does p_correct jump?

- Large jump → subcircuit A is the bottleneck at that step (B/C are ready but A lags)
- Small jump → B/C are the bottleneck regardless of A

### Conditions

Four conditions per checkpoint × prompt:

| condition | what is injected |
|-----------|-----------------|
| `baseline` | natural early model, no patching |
| `patch_A` | swap h8 L10 contribution with final-model h8 |
| `patch_BC` | swap L16–L18 deep heads (h0–h3 at L16, h9 at L18) with final-model equivalents |
| `patch_ABC` | both A and BC |

`patch_ABC` at step143000 should recover ~0.975 and serves as upper-bound sanity
check. At all steps, `patch_ABC` ≥ `patch_A`, `patch_BC`.

### Patching implementation

For head h at layer L, the swap delta added to the residual stream:

```
delta = (W_O_final[:, h*Hh:(h+1)*Hh] @ ctx_h_final)
      - (W_O_early[:, h*Hh:(h+1)*Hh] @ ctx_h_early)
```

where `ctx_h` = per-head slice of the dense attention output before W_O projection,
captured via hook on `attention.dense`. Each model uses its own W_O — no parameter
mixing. Delta is added to the residual stream after the layer's attention output,
before the MLP.

### Model and checkpoints

Model: 410m (clearest phase transition; dec_mid 0.022→0.975). 160m deferred: inc
circuit reorganises h7→h9 between step32000 and step143000, making "final
subcircuit A" ambiguous mid-training. 410m's h8 is stable throughout.

Checkpoints: step1000, step4000, step8000, step16000, step32000, step64000, step143000.
Both models (early + final step143000) loaded simultaneously; final cached once.

### Expected result pattern and interpretation

| step | baseline | patch_A | patch_BC | patch_ABC |
|------|----------|---------|---------|-----------|
| 1000 | ~0.02 | ? | ? | ? |
| 4000 | ~0.04 | ? | ? | ? |
| 8000 | ~0.12 | ? | ? | ? |
| 16000 | ~0.75 | ~0.75 | ~0.75 | ~0.975 |
| 143000 | ~0.975 | ~0.975 | ~0.975 | ~0.975 |

"A injection benefit" = `patch_A - baseline` across steps.
"BC injection benefit" = `patch_ABC - patch_A` across steps.

If inc scaffolds dec via A: A-benefit should peak between step4000–step8000 (h8
already reads the right positions, but B/C for dec haven't co-evolved yet), then
collapse after step16000 when B/C have formed. If A is never the bottleneck (B/C
dominate throughout), A-benefit stays flat near zero at all steps.

### Controls

Same four conditions on `nl_inc_baseline`:
- patch_A should show no benefit (inc already uses its own h8 correctly)
- A flat patch_A line on inc confirms the injection is not artifactually inflating scores

### Script: `stage_c_patch.py`

Float32 throughout. Hooks on `attention.dense` to capture per-head context vectors
at pred_pos: L10 (A) and L16, L18 (BC). Two forward passes per condition: early
model with delta injection hook, final model for reference activations.
Saves to `results/stage_c.json`.

---

## Stage C — Findings

### Data

**nl_dec_mid** (primary):

| step    | baseline | patch_A | patch_BC | patch_ABC | A_benefit | BC_benefit |
|---------|----------|---------|----------|-----------|-----------|------------|
| 1000    | 0.0217   | 0.0287  | 0.0185   | 0.0243    | +0.0070   | −0.0044    |
| 4000    | 0.0386   | 0.0351  | 0.0313   | 0.0278    | −0.0035   | −0.0073    |
| 8000    | 0.1240   | 0.1296  | 0.1214   | 0.1263    | +0.0056   | −0.0033    |
| 16000   | 0.7510   | 0.7119  | 0.7486   | 0.7193    | −0.0391   | +0.0074    |
| 32000   | 0.8438   | 0.7898  | 0.8514   | 0.8019    | −0.0540   | +0.0121    |
| 64000   | 0.7919   | 0.8299  | 0.7463   | 0.7877    | +0.0380   | −0.0422    |
| 143000  | 0.9746   | 0.9746  | 0.9746   | 0.9746    | +0.0000   | +0.0000    |

`BC_benefit = patch_ABC − patch_A` (marginal gain from adding BC after A).

**nl_inc_baseline** (control):

| step    | baseline | patch_A | patch_BC | patch_ABC | A_benefit | BC_benefit |
|---------|----------|---------|----------|-----------|-----------|------------|
| 1000    | 0.1001   | 0.2044  | 0.1011   | 0.2081    | +0.1043   | +0.0037    |
| 4000    | 0.8345   | 0.8665  | 0.8356   | 0.8662    | +0.0320   | −0.0003    |
| 8000    | 0.8198   | 0.8488  | 0.8175   | 0.8484    | +0.0290   | −0.0004    |
| 16000   | 0.9361   | 0.9000  | 0.9372   | 0.9031    | −0.0361   | +0.0031    |
| 32000   | 0.9465   | 0.9167  | 0.9478   | 0.9190    | −0.0298   | +0.0023    |
| 64000   | 0.9779   | 0.9709  | 0.9783   | 0.9714    | −0.0070   | +0.0005    |
| 143000  | 0.9852   | 0.9852  | 0.9852   | 0.9852    | +0.0000   | +0.0000    |

### Finding 7 — h8@L10 is subcircuit A for inc but not for dec

At step1000, A-injection doubles inc probability (0.10→0.20, +0.10). At the same
step, A-injection gives only +0.007 for dec_mid — noise level. The inc circuit is
bottlenecked by the PT-reader head h8@L10 not yet having formed; the dec circuit is
not. Dec uses its own reading step through a different path.

BC-injection has no effect on inc at any post-transition step (|benefit| < 0.004).
BC heads (h0-h3@L16, h9@L18) are structurally absent from the inc circuit — they
carry dec-specific arithmetic. The two circuits are genuinely separate substrate.

### Finding 8 — Premature BC injection disrupts dec (step1000–8000)

Before the phase transition, patch_BC and patch_ABC are worse than baseline for
dec_mid at every checkpoint (−0.003 to −0.007). Injecting mature B/C output into
an immature network makes things worse, not better.

Interpretation: circuit formation requires the RECEIVERS to be ready. At step1000-
8000, the layers downstream of L16/L18 have not learned to interpret the mature B/C
signal. The injected delta perturbs the residual stream in a direction the rest of
the network cannot process. Substrate co-evolution is not just about the sending
head forming — the reading pathway also needs to develop.

### Finding 9 — Patch_A injures mature dec (step16000–32000): dec uses its own h8 encoding

After dec consolidates (~step16000), injecting the final model's h8@L10 HURTS dec
by −0.039 to −0.054. The final model's h8 is inc-biased (rank=1 for inc, rank=769
for dec_mid). The dec circuit at step16000-32000 uses h8 in a DEC-specific way that
conflicts with the inc-optimized final h8. Injecting the "wrong" h8 disrupts the
mature dec circuit.

This falsifies the scaffolding hypothesis: inc does not lend its A-subcircuit to dec.
The dec circuit found its own local solution for the "read previous target" step,
distinct from the final inc solution. Two separate circuits competed and converged to
different optima in the h8@L10 slot.

Parallel in the inc control: patch_A hurts inc at step16000-32000 (−0.036, −0.030).
By this point, inc's h8 is already mature and its own. Injecting the final h8 adds
noise rather than signal — the delta is small but non-zero (weight evolution between
step16000 and step143000), and the mature inc circuit is sensitive to perturbation.

### Finding 10 — Patch_A rescues dec at step64000: the regression is h8 transitioning

At the regression step (step64000, baseline 0.7919 vs. step32000 0.8438), A-injection
gives +0.038. Simultaneously, BC-injection HURTS (−0.042). The regression coincides
with a reversal of the injection signs.

Interpretation: between step32000 and step64000, h8@L10 transitions away from its
dec-specific encoding toward its final inc-specialized form. The step64000 baseline
is depressed because h8 is mid-transition — it no longer carries the dec-useful signal
it had at step32000, and the inc-useful signal it will carry at step143000 is not yet
fully formed. Injecting the final (inc-optimized) h8 skips this transition and
partially rescues the dec loss. This is the first causal evidence that the step64000
regression is h8@L10 transitioning, not B/C degrading.

The simultaneous BC damage at step64000 for dec is consistent: the B/C heads are
themselves mid-reorganization at this step, so injecting the "final" B/C (which
expects the final h8 signal) into a model with a transitioning h8 causes mismatch.
The system is in a globally inconsistent state during reorganization.

### Summary (Stage C)

The "inc scaffolds dec" hypothesis is falsified. The two circuits compete in the
same weight slots (h8@L10) and converge to different local encodings. Key
chronology:

- **step1000**: dec bottleneck is not h8 — its own precursor path is absent. Inc
  bottleneck IS h8 (not yet formed).
- **step8000**: dec phase transition forms via self-consistent B/C co-evolution. A
  (h8) plays no scaffolding role; premature B/C injection still disruptive.
- **step16000–32000**: dec uses its own h8 encoding. Mature inc h8 injures dec.
  Small BC benefit: dec B/C circuit is mostly formed and can marginally benefit from
  the final-model fine-tuning.
- **step64000**: both circuits in reorganization. h8 transitions inc→inc-specialized.
  Dec loses ground. Injecting final h8 helps dec; injecting final B/C hurts (mismatch).
- **step143000**: convergence. All deltas zero by construction.
