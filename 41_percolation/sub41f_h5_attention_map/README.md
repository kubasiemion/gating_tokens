# Sub-41f — h5 Identity: What Does the Long-Range Induction Head Attend To?

*Pre-registered 2026-06-15. Motivated by cross-referencing sub41d and sub41e results
for 70M L4 head h5: Δ entropy = −3.03 (most sharpened in dataset) and Δ rel_dist =
+0.456 (most long-range L4 head on seqB). Combined signature = sharp lock onto specific
distant position(s). Sub41e Refinement note identified this as induction-head behaviour.
This sub-experiment tests that identification directly.*

---

## The question

After fossilization (step4000), L4h5 in Pythia-70M attends to gate tokens in seqB with:
- Very low entropy (effective ~3 tokens from Δ = −3.03 applied to step1000 baseline)
- High relative distance (Δ rel_dist = +0.456 from step1000 baseline)
- Content-specificity: this pattern is absent on topology and in 14M

"Sharp + distant" has three distinct mechanistic readings:

**H-BOS**: h5 locks onto the start token (position 0 or 1-5). Sharp because BOS is
unique; distant because BOS is far from late positions. Predicts: peak attended position
is always near 0, regardless of the gate token's position t. Correlation r(t, peak_pos)
≈ 0.

**H-induction**: h5 attends to the previous occurrence of a matching structural pattern
in seqB — one that is NOT a short-range recency pattern (one line back = ~8 tokens) but
a genuinely distant match. Predicts: peak_pos tracks t with a large offset. Correlation
r(t, peak_pos) > 0.5 AND mean offset (t − peak_pos) > 50 tokens.

**H-positional**: h5 attends to a fixed structural landmark (e.g. the carry token at
position ~800 corresponding to 999→1000). Predicts: peak_pos is approximately constant
for many gate tokens, concentrated around a specific position, but not near 0.

SeqB context: counting from 900 to 1020, "State is N. Incrementing to N+1." ~8-10
tokens per line, ~1545 tokens total. Only one depth-3 structural carry (999→1000) at
roughly token position 800. Most repeated tokens (State, is, ., Incrementing, to, digits)
recur at short range. Any induction pattern with offset > 50 is genuinely long-range in
this context.

---

## Primary metric

For each gate token at position t, extract the raw attention weight vector
attn[L4, h5, t, :] ∈ R^t. Report:
- `peak_pos(t)` = argmax over s ∈ [0, t)
- `top1_weight(t)` = max weight (concentration)
- `top3_weight(t)` = sum of top-3 weights
- `offset(t)` = t − peak_pos(t)

Scatter plot of (t, peak_pos(t)) is the primary diagnostic. The shape of this scatter
immediately distinguishes H-BOS (horizontal cluster near peak_pos=0), H-induction
(diagonal band with large offset), and H-positional (vertical cluster at fixed peak_pos).

---

## Pre-registered predictions

**F1 (induction hypothesis — the primary bet):**
On seqB step4000, h5 gate tokens: Pearson r(t, peak_pos) > 0.5 AND mean offset
(t − peak_pos) > 50 tokens. The peak attended position scales with the gate token's
position, not near a fixed landmark.

**F2 (BOS falsification — the sharpest alternative):**
If mean peak_pos < 30 and r(t, peak_pos) < 0.2, h5 is a BOS-sink. The induction
interpretation is wrong. High distance at step4000 would then be a positional artefact
(BOS is farther from late gate tokens), not content-specific lookup.

**F3 (emergence):**
h5 on seqB at step1000: r(t, peak_pos) and/or mean offset is smaller than at step4000.
The sharp long-range pattern develops during the fossilization window.

**F4 (local-head control):**
h1 on seqB step4000 gate tokens: mean offset (t − peak_pos) < 20 tokens. Local cache
heads attend within a short window; their peak_pos should closely lag t.

**F5 (topology control):**
h5 on topology step4000 gate tokens: mean top1_weight lower than on seqB, OR
r(t, peak_pos) lower. On the 138-token topology text with no repeated counting structure,
no long-range induction target exists.

---

## Design

- Model: Pythia-70M only (h5 anomaly is 70M-specific)
- Checkpoints: step1000, step4000 (fossilization comparison)
- Texts: seqB (primary), topology (control)
- Heads examined: h5 (primary), h1, h7 (local controls)
- Layer: L4 (penultimate, established as fossilization layer)
- MIN_T: 20 (exclude early positions where most of the attention space is trivially
  small, inflating top1_weight)
- Gate detection: same θ=0.5, prom=0.3 as sub41d and sub41e
- Attention: `attn_implementation='eager'` required for transformers 5.9.0 / GPT-NeoX

Output: JSON with per-(step, text, head) list of gate token records plus aggregate
statistics. Scatter data (t, peak_pos) saved for visualisation.

---

## Files

```
sub41f_h5_attention_map/
    README.md          — this file
    attn_h5_map.py     — script
    results/
        attn_h5_map.json   — per-gate-token records + aggregate stats
```

---

## Results

*Run 2026-06-15. Device: CUDA. Model: Pythia-70M. Layer: L4. Heads: h5, h1, h7.
Checkpoints: step1000, step4000. Texts: seqB, topology.*

### Aggregate statistics

```
      step        text  head      n   mean_peak  mean_off  median_off  r(t,pk)   top1  bos_frac
  step1000        seqB    h5    466       751.7      20.3         6.0   +0.998  0.044      0.02
  step1000        seqB    h1    466       715.1      56.8        31.0   +0.988  0.036      0.11
  step1000        seqB    h7    466       735.6      36.4        12.0   +0.994  0.106      0.14
  step1000    topology    h5     38        42.7      34.0        17.0   +0.454  0.115      0.55
  step4000        seqB    h5    207        22.6     706.8       686.0   +0.172  0.638      0.99
  step4000        seqB    h1    207       716.2      13.2        13.0   +1.000  0.220      0.03
  step4000        seqB    h7    207       719.3      10.1        12.0   +1.000  0.508      0.03
  step4000    topology    h5     36        45.3      31.1        15.5   +0.556  0.172      0.36
```

### Peak position distribution — h5, seqB, step4000

| peak_pos | count | fraction |
|---|---|---|
| 3 | 201 | 97.1% |
| 13 | 3 | 1.4% |
| 1300, 1338, 1402 | 1 each | 0.5% each |

Position 3 in seqB tokenises as `"."` — the period that terminates "State is 900.",
the first sentence of the counting sequence. Position 13 is `" is"`, the start of line 2.

### Prediction verdicts

| Label | Status | Notes |
|---|---|---|
| F1: H-induction — r > 0.5 AND mean_offset > 50 | **NOT CONFIRMED** | r = 0.172 (< 0.5); mean_offset = 706.8 but for wrong reason (see below) |
| F2: H-BOS — mean_peak < 30 AND r < 0.2 | **CONFIRMED** | mean_peak = 22.6; r = 0.172; 97.1% at pos=3 |
| F3: step4000 pattern stronger than step1000 | **CONFIRMED** | top1 went 0.044 → 0.638; qualitative transition confirmed |
| F4: h1 mean_offset < 20 (local-head control) | **CONFIRMED** | h1: 13.2  h7: 10.1 |
| F5: h5 topology top1 lower than seqB | **CONFIRMED** | topology: 0.172  seqB: 0.638 |

4/5 confirmed. F1 not confirmed; F2 (the falsification) confirmed.

### Findings

#### Finding 1: h5 is a first-gate-token anchor head, not an induction head

H-BOS confirmed. At step4000, 97.1% of gate tokens have their peak attention at
position 3 with ~75% mean weight concentration (top1 typically 0.70-0.80 per token).
Position 3 is `"."` — the first period in seqB, the sentence terminator for
"State is 900." — the first gate token in the sequence.

h5's interpretation: "I am a sentence boundary. Check back to the first sentence
boundary in this text to confirm I belong to the same structured format." This is
not generic BOS attention (positions 0-2 are "State", " is", " 900") — it is
specifically the first token of the SAME TYPE as the current gate token.

The 3 cases peaking at position 13 (`" is"`) are early gate tokens (t < 30) that
haven't yet fully cleared the BOS vicinity; they converge to position 3 by t=34.

#### Finding 2: The sub41e distance anomaly resolves completely

The +0.456 Δ rel_dist for h5 in sub41e was not induction. At step1000, h5 attended
~20 tokens back (2 lines, diffuse, top1=0.044). At step4000, h5 attends to position
3 (fixed, sharp). For a gate token at t=700, offset goes from ~20 to ~697 — a 35×
increase. The "long-range" signal was an artefact of a fixed early anchor growing
distant from late gate tokens as the sequence progressed.

Similarly the entropy anomaly in sub41d (Δ = −3.03, most sharpened head): at step1000
h5 is diffuse (top1=0.044); at step4000 it concentrates 63.8% of weight at one token.
Low entropy + long distance = single sharp lock onto a fixed early position. Not
induction; this is the correct reading.

#### Finding 3: h1 and h7 are clean local recency heads

At step4000 on seqB, h1 and h7 have r(t, peak_pos) = +1.000 exactly and mean offsets
of 13.2 and 10.1 tokens respectively. They are attending to ~1-2 lines back with
perfect tracking of the current position. Top1 weights of 0.22 and 0.51 confirm they
are substantially concentrated (h7 more so) rather than diffuse.

The comparison with h5 is clean: h1/h7 track the immediately preceding structure
(local fold cache); h5 tracks the beginning of the structured format (global anchor).
These two roles are complementary and both sharpen during the fossilization window —
h1/h7 from diffuse to local-concentrated, h5 from local to fixed-global.

#### Finding 4: h5 transition is a qualitative bifurcation, not a gradual shift

step1000/seqB/h5: r = +0.998, mean_offset = 20.3, top1 = 0.044. h5 was tracking t
closely (r near 1), attending 2 lines back, diffusely. This pattern is similar to h1
and h7 at step1000 — all three were local recency heads.

step4000/seqB/h5: r = +0.172, mean_offset = 706.8, top1 = 0.638. h5 broke from the
local-recency pattern entirely. The drop in r from 0.998 to 0.172 is the clearest
indicator: h5 stopped tracking t at all and locked to a fixed position.

The bifurcation timing aligns with the fossilization window (step2000→4000) established
by the parent experiments. Whether the transition is gradual within that window or
abrupt at a specific step would require step2000 data, which was not run for this
sub-experiment.

#### Finding 5: topology shows weaker, partially diffuse version of the same pattern

h5 on topology at step4000: mean_peak=45.3, bos_frac=0.36, top1=0.172. About 36% of
gate tokens peak near BOS; the remainder are scattered. Topology text has no repeated
sentence-structure (no recurring periods in a counting format), so there is no
meaningful "first gate token" to anchor to. h5 partially still attends near the start
but with much less concentration and consistency than on seqB.

This confirms F5 and the content-specificity story: the anchor mechanism is specific
to text with repeated structured boundaries, not a general property of h5.

### Interpretation

The productive falsification of F1 (H-induction) sharpens the picture of L4's role
considerably. After fossilization, 70M L4 contains at minimum three distinct head
roles:

- **Local cache (h1, h7, probably h2-h4, h6)**: attend 10-15 tokens back on gate
  tokens (r=1.000), sharply tracking the immediately preceding structure. These are
  the heads doing the fold-geometry local constraint re-sync identified in sub41e.
- **Global anchor (h5)**: attends to the first gate token in the sequence, providing
  a fixed format-type signal regardless of current position. Content-specific (seqB >>
  topology).
- **Template tracking (tick tokens across all heads)**: remains long-range, confirmed
  by the gate/tick dissociation in sub41e (gate Δ = −0.083, tick Δ = +0.020 at L4).

The h5 anchor role explains why h5 went "long-range" in sub41e: the offset from a
fixed early position grows linearly with t. It also explains the entropy collapse
(sub41d): attending to one token sharply minimises entropy. And it explains the
content-specificity: seqB has a meaningful anchor (first period = first gate type);
topology does not.

The induction interpretation required h5 to be doing something structurally creative —
reaching back to find matching content. The BOS-anchor interpretation is simpler: h5
maintains a global format register by pointing at the sequence's first structural
marker, while other L4 heads handle local context. Division of labor, but the roles
are more elementary than "induction vs local" — they are "global format" vs "local
recency."
