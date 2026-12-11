# Exp 47: Stride-2 Counter

**Hypothesis:** Does the model count by 2? Can the "+2: " hint override the stride-1 hex carry circuit?

**Design:** Parallel decimal and hex stride-2 sequences with and without an explicit "+2: " hint prefix. Key diagnostic: `hint_hex_trap` — "0x0f + 2 = 0x11" vs stride-1 reflex "0x10". Tested at step143000 (final) across four model sizes.

---

## Stage A — Behavioral sweep (step143000, all sizes)

### Findings

**1. Decimal stride-2: cleanly learned by 410m and 1b.**
`hint_dec_easy` (p=0.86 @ 410m, 0.80 @ 1b), `hint_dec_odd` (0.90, 0.79), `hint_dec_tens` (0.80, 0.69), `hint_dec_cross` (0.53, 0.59). The "+2:" hint reliably activates stride-2 counting in decimal, including across the 100-boundary. Even without the hint, 410m/1b achieve 0.61–0.69 on the easy case. 160m is marginal (0.33–0.53). 70m is at chance (~0.18) across all decimal probes.

**2. Hex stride-2 (non-carry, easy): only 1b succeeds.**
`bare_hex_mid` = 0x0a+2 = 0x0c (no carry): 1b=0.95, 410m=0.53, 160m=0.14, 70m=0.18. Stride-2 hex counting in the lower nibble (no carry) is a 1b capability that 410m only partially acquires.

**3. The "+2: " hint HURTS hex at 410m.**
`bare_hex_mid` (0.53) vs `hint_hex_mid` (0.33) at 410m. The hint redirects computation away from the hex counting circuit toward a less capable representation. At 1b the hint causes a small drop too (0.95 → 0.92). The "+2:" hint is a decimal attractor.

**4. Hex stride-2 with carry: all models fail.**
`hint_hex_carry` (+2: 0x08..0x10 → 0x12): 410m top="14"(0.265) vs "12"(0.261) — essentially tied, wrong. 1b top="11"(0.499) vs "12"(0.145) — stride-1 reflex from the carry result (0x10+1=0x11). No model achieves p_correct > 0.27.

**5. Stride-1 reflex overwhelmingly dominates `hint_hex_trap`.**
"+2: 0x0b, 0x0d, 0x0f, 0x" → target "11" (0x11), stride-1 wrong = "10" (0x10).
Results: 1b p_correct=0.056, p_wrong=0.779. 410m p_correct=0.056, p_wrong=0.299.
The "+2: " hint does nothing against the hex carry circuit. Even 160m (p_wrong=0.008) and 70m (p_wrong=0.010) don't predict the correct stride-2 answer — they just spread probability more uniformly. The hex carry circuit is deeply entrenched in 1b and completely overrides the stride hint.

**6. Summary dissociation table (step143000):**

| prompt            | 70m   | 160m  | 410m  | 1b    |
|-------------------|-------|-------|-------|-------|
| hint_dec_easy     | 0.19  | 0.48  | 0.86✓ | 0.80✓ |
| hint_dec_cross    | 0.20  | 0.33  | 0.53  | 0.59  |
| bare_hex_mid      | 0.18  | 0.14  | 0.53  | 0.95✓ |
| hint_hex_mid      | 0.16  | 0.13  | 0.33  | 0.92✓ |
| hint_hex_carry    | 0.023 | 0.015 | 0.261 | 0.145 |
| hint_hex_trap     | 0.004 | 0.004 | 0.056 | 0.056 |
| (p_wrong trap)    | 0.010 | 0.008 | 0.299 | 0.779 |

Decimal stride-2 and hex stride-2 (non-carry) are acquired at 410m scale; hex stride-2 across carry is not acquired at any scale tested. Larger scale sharpens the stride-1 reflex rather than adding stride-2 flexibility.

---

*Next: Stage B — checkpoint emergence sweep for hint_dec_easy (410m) and bare_hex_mid (1b). When does each capability emerge? Does hex stride-2 (non-carry) share grokking dynamics with the stride-1 carry circuit?*

---

## Stage B — Checkpoint emergence (pythia-410m, three probes)

Note: only pythia-410m has a full checkpoint ladder; pythia-1b only has step143000.
All three probes run on pythia-410m.

**Probe A** `hint_dec_easy` — decimal stride-2 (target " 12"):

| step   | p_correct |
|--------|-----------|
| 1000   | 0.079     |
| 2000   | 0.159     |
| 3000   | 0.134     |
| 4000   | 0.278     |
| 5000   | 0.618     |
| 6000   | 0.394     |
| 7000   | 0.519     |
| 8000   | 0.615     |
| 16000  | 0.586     |
| 32000  | **0.743** |
| 64000  | **0.885** |
| 100000 | 0.814     |
| 143000 | 0.858     |

**Probe B** `bare_hex_mid` — hex stride-2 no-carry (target "c"):

| step   | p_correct |
|--------|-----------|
| 1000   | 0.056     |
| 4000   | 0.109     |
| 5000   | 0.231     |
| 8000   | 0.118     |
| 32000  | 0.295     |
| 64000  | 0.131     |
| 100000 | 0.496     |
| 143000 | 0.530     |

**Probe C** `hint_hex_trap` — stride-1 reflex (target "11", wrong "10"):

| step   | p_correct | p_wrong |
|--------|-----------|---------|
| 1000   | 0.001     | 0.001   |
| 3000   | 0.003     | 0.029   |
| 4000   | 0.009     | 0.103   |
| 16000  | 0.014     | 0.083   |
| 32000  | 0.038     | 0.202   |
| 64000  | 0.057     | **0.578** |
| 100000 | 0.036     | 0.166   |
| 143000 | 0.056     | 0.299   |

### Findings

**7. Decimal stride-2 shows two-phase grokking at 410m.**
First unstable emergence at step5000 (p=0.618), followed by a sharp dip at step6000 (0.394) suggesting the initial circuit is unstable. Plateau from step6000–step16000 (~0.4–0.6). Proper grokking jump at step32000 (0.74 → 0.89 at step64000). Classic two-phase pattern matching exp 46's hex carry emergence.

**8. Hex stride-2 (non-carry, 410m) is a noisy slow climb with no grokking jump.**
p_correct rises from ~0.06 to 0.53 over 143k steps, but non-monotonically (0.23 at step5k, drops to 0.12 at step8k, 0.13 at step64k, then recovers to 0.53 at step143k). No sharp phase transition. The hex stride-2 non-carry capability is partially present but never reaches mastery at 410m scale — qualitatively different dynamics from both decimal stride-2 and hex stride-1 carry.

**9. The stride-1 carry reflex (hint_hex_trap) builds and then OVERSHOOTS.**
p_wrong rises from 0.001 at step1k to 0.578 at step64k — then retreats to 0.166 at step100k and 0.299 at step143k. This matches exp 46's producing-layer stability finding: the carry circuit crystallizes during the grokking phase, peaks in confidence, then partially destabilizes as competing circuits mature (matching N&R "explained-away" dynamics). Meanwhile p_correct (stride-2 "11") stays flat near zero throughout — the "+2:" hint NEVER enables stride-2 hex prediction at any checkpoint.

**10. Dissociation: the "+2: " hint teaches decimal but cannot teach hex.**
The hint is effective for decimal because the model can map "+2: " onto its decimal arithmetic representation. For hex, the carry circuit (which fires based on the "0x0f" pattern, independent of the hint) always wins. The hint might even suppress hex counting as seen in finding 3 (hint_hex_mid < bare_hex_mid at 410m). Decimal and hex arithmetic appear to use independent representations that cannot cooperate through a shared hint token.

*Next: Stage C — circuit localization. Key question: does decimal stride-2 (hint_dec_easy) share any circuitry with hex stride-1 carry? Or are they fully independent? Target: attention head attribution and logit-lens at the grokking transitions (step5000, step32000, step64000).*

---

## Stage C — Circuit localization (pythia-410m, step5000/32000/64000/143000)

Three probes: `hint_dec_easy` (decimal stride-2 with "+2:" hint), `bare_dec_easy`
(decimal stride-2, no hint control), `hint_hex_trap` (hex carry reflex, tracking
the wrong token "10" which is what the carry circuit actually produces).

**Producing layer summary:**

| step    | hint_dec_easy | bare_dec_easy | hex carry wrong (L21 ref) |
|---------|---------------|---------------|---------------------------|
| 5000    | L18           | L18           | L19                        |
| 32000   | L13           | L14           | L21                        |
| 64000   | **L11**       | L14           | L21                        |
| 143000  | **L11**       | L16           | L21                        |

**Attention at producing layer (dominant positions):**

`hint_dec_easy` (all checkpoints): pos0='+' dominates (0.65–0.71), secondary = last element " 10".
`bare_dec_easy` (all checkpoints): pos0='2' dominates (0.68–0.87), secondary = commas.
`hint_hex_trap` at L21 (all checkpoints): pos0='+' dominates (0.80–0.84), secondary = "x"/"0" tokens.

### Findings

**11. Decimal stride-2 and hex carry are produced by different layers.**
Decimal stride-2 (hint_dec_easy) settles at **L11** by step64k; hex stride-1 carry
consistently produces at **L21**. These are 10 layers apart. The decimal circuit is
*upstream* of the carry circuit — they cannot directly interfere at their producing
layers. This rules out same-circuit competition; the two capabilities are architecturally
separate.

**12. The "+2:" hint shifts the decimal producing layer 5 layers earlier.**
Final producing layer: hint_dec_easy = L11, bare_dec_easy = L16. The '+' token at pos0
gives the decimal circuit a distinctive anchor that enables earlier resolution. Without
the hint, the circuit requires more downstream processing (L16 vs L11). This is the
mechanistic reason the hint improves p_correct (0.86 vs 0.69 at step143k).

**13. Producing layer migrates upstream during training — both circuits.**
hint_dec_easy: L18 → L13 → L11 → L11. hex carry wrong: L19 → L21 → L21 → L21. The
decimal circuit migrates upstream (more efficient) while the hex carry circuit migrates
*downstream* (L19→L21), becoming more reliant on later layers. This is consistent with
the hex carry circuit needing more downstream context (L22–L23) to suppress competing
circuits, as found in exp 46 Stage E.

**14. All three circuits attend ~0.70–0.90 to pos0 — but read different content.**
The model uses pos0 as a structural sequence anchor regardless of token identity:
- hint circuits: pos0='+' (arithmetic marker from "+2: " prefix)
- bare decimal: pos0='2' (first number in sequence)
- hex carry at L21: pos0='+' (same, since hint_hex_trap also starts with "+2: ")

Critically: the hex carry circuit at L21 ALSO reads pos0='+' but still outputs the
wrong stride-1 answer. The '+' marker does NOT redirect the carry circuit — it is read
positionally (as "sequence start") not semantically (as "hint to use stride-2"). The
decimal circuit (L11) and carry circuit (L21) both anchor at pos0 but interpret it
through different K/V representations.

**15. At step5000, both circuits are at similar layers (L18–L19); by step32000 they
diverge sharply.** Decimal circuit jumps to L13 (grokking transition); carry circuit
drifts to L21. The grokking jump in decimal stride-2 (step32k) coincides with the
circuit relocating from L18 to a more upstream, efficient layer — same Singh saddle-point
signature as exp 46: subcircuit crystallizes when upstream routing stabilizes.

**16. The hex carry circuit's wrong-token rank at L21 reaches rank=1 by step64k.**
At step64000 (the p_wrong=0.578 peak): both correct and wrong producing layers are L21,
and the wrong token reaches rank=1. By step143k the correct token is not produced even
at L23 (rank=3 only). The carry circuit is not failing to suppress the wrong answer —
it never computes the right answer at all; it is hardwired to the stride-1 output
regardless of the "+2:" hint.

**Summary: two independent circuits, one hint token, different layer depths.**
The "+2:" hint is read at pos0 by both circuits (L11 for decimal, L21 for carry) via
positional anchoring, but only the decimal circuit has learned to use the '+' token
as a semantic stride-2 trigger. The carry circuit treats pos0 as a fixed anchor
independent of content, and its L21 computation is entrenched enough (rank=1 by step64k)
that no downstream signal can override it.
