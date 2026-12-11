# Sub-41o — Attention Attribution and Checkpoint Sweep

*v1 archived in `wrong-tier-labels/`. v2 run 2026-06-16 with corrected tier
assignments from sub-41m v2.*

---

## Why v1 was invalidated

Sub-41o v1 was designed as a direct follow-on to sub-41m v1. Its pre-registered
conjectures C1 and C2 were explicitly built on sub-41m v1's tier assignments:

> "Sub-41m established that 160M compiles **9 letter-animal pairs** and 410M
> **contaminates 4** of them."

Both of those claims are wrong. See sub-41m README for the two measurement bugs
(Fix A — H metric, Fix B — context design). Under the corrected sub-41m v2
tier assignments, the "compiled" and "non-compiled" groups used to interpret
sub-41o v1's attention weights were defined incorrectly.

**The contamination framing** sub-41o v1 used was also wrong: letters that
output a *different* animal than our text had a different prior, not
contamination. Sub-41o v2 drops this framing entirely.

---

## Method — Part A: mechanism at step143000

**Context (short):** `"A is for ant, B is for bear, C is for cat, D is for dog,\n{L} is for"`
pred_pos = last token ("for"). One forward pass per letter.

**Tool:** logit-lens trace at every layer (hidden states from
`output_hidden_states=True`) + four-checkpoint decomposition at the producing
layer + per-head contribution analysis at the producing layer window.

**Producing layer:** first hidden-state index where LL top-1 is orth (starts
with letter L); layer convention: prod_L = hs_idx − 1. −1 = embedding already
orth.

**Per-head contribution:** for each head h at layer l, compute
`h0 + W_O_h @ ctx_h[pred_pos] + bias/n_heads` and run LL on it. If top-1 is
orth, head h is an "orth head" at layer l.

Script: `attn_attribution.py` (run at step143000 for 160M and 410M, short and
full context).

---

## Method — Part B: checkpoint sweep

**Same short context.** For each of 24 checkpoints (step0 → step143000), for
each letter, record the full logit-lens trace at all layers. step9000 is
corrupted on disk and skipped.

**Output per checkpoint × letter:** full trace (top1, H, orth at every layer),
prod_L, tier at the final hidden state.

Script: `layer_trace_sweep.py`

---

## Method — Part C: QK vs VO timing at 160M

**Question:** does L8h10 learn WHERE to attend (QK: attend to the letter token)
before or after it learns WHAT to write (VO: write a letter-initial token)?

**Same short context as Part B.** Single forward pass with
`output_attentions=True, attn_implementation="eager"` to extract attention weights.

Per checkpoint × letter:
- **QK signal:** `out.attentions[8][0, 10, pred_pos, letter_pos]` — attention
  weight of L8h10 at pred_pos attending to the letter token position
- **VO signal:** `prod_L ≤ 8` — does orth first appear at or before L8 in the
  logit-lens trace?

QK threshold for "active": attention weight > 0.15 (uniform baseline ≈ 1/seq_len
≈ 0.042 for 24-token sequences).

Note: `attn_implementation="eager"` causes float16 precision divergence from the
standard SDPA path at step143000 (fully-trained weights produce extreme values
that accumulate errors). Step143000 data is excluded from Part C conclusions.
Early checkpoints (step0–step2000) also show noise in both signals before the
head is functional.

Script: `attn_pattern_sweep.py`

---

**Tier measurement note:** the trace's per-layer orth detection uses the logit
lens (float32 re-computation). The tier classification at the final state uses
the model's actual output logits (float16 → float32) to match sub-41m v2
measurements. The two can diverge slightly for borderline H values (~2.0) due
to float16 vs float32 precision; actual logits are authoritative for tier.

---

## Part A findings — mechanism at step143000

### 160M: L8h10 is the universal letter-routing head

At 160M, the producing layer for 22/26 letters is **L8**, and attribution is
`attn` (the attention component of L8 alone writes the orth token). Within L8,
head 10 — **L8h10** — is the single head responsible for 22/26 letters. For
most letters, L8h10 alone produces the first-letter token with H < 0.5 (near
certainty). Every other head at L8 writes "animal" (non-orth, the category
token).

The layer immediately before, **L7h8**, consistently writes "animal" across all
letters with very low H (~0.02–0.20). L7h8 appears to be the animal-category
head that sets up context for L8h10 to write the letter-specific token.

Exceptions: I (MLP at L0), O (MLP at L7), B (heads L6h7+h10 instead of L8),
C (cooperative, no single head dominates).

**160M has a single-head letter-routing circuit: L7h8 (category) → L8h10 (letter).**

### 410M: distributed, no universal head

At 410M, no single head dominates across all letters. The producing layer varies
widely: 0 (K, from embedding), 4–6 (A, C), 13–17 (most letters), with no
convergence to a single layer.

L13h5 appears as an orth head for G, P, R, T, O — it is a multi-letter head but
covers far fewer letters than L8h10 did at 160M. Attribution is more mixed
(`coop`, `both`) compared to the clean `attn` at 160M.

Notable: at L16 for letter M, all 15 heads simultaneously write an M-orth token
("mult"), making the entire layer devoted to M. This is anomalous and
letter-specific.

**410M has a distributed letter-routing circuit; the mechanism is less localised
than at 160M.**

---

## Part B findings — checkpoint sweeps (410M: 24 checkpoints, 160M: 9 checkpoints)

### Finding 1: T=tiger is the first T1 letter at 410M (step32), then regresses

At step32, T→tiger reaches T1. It holds at step64 then drops to T2 at step128
and never recovers to T1 (T2 at step143000, top1=tiger but H ≥ 2.0). Tiger is the
first parametric prior to crystallise at 410M and the only one to lose T1 confidence.

### Finding 2: D=dog is the first stable T1 at both models

At 410M: D→dog reaches T1 at step3000, holds permanently.
At 160M: D→dog reaches T1 at step4000, holds permanently.
Dog is the most stable early prior across both sizes.

### Finding 3: layer-13 explosion at step4000 (410M)

**The dominant structural finding for 410M.** Between step3000 and step4000, the
producing-layer table goes from scattered per-letter layers (D=16, B=12, C=1,
K=2, …) to almost all letters converging on **prod_L=13** simultaneously. The T2
count jumps from 7 to 15 (and 14 T3 → T2 in one step).

At step4000, the model has installed a general-purpose letter→animal routing
computation in layer 13 for essentially all letters. None are T1 yet (the
orthographic constraint is wired but specific animals haven't crystallised), but
the route is there.

This is not gradual — it is an abrupt step-change. It is the mechanistic birth
of the letter-routing circuit at 410M.

### Finding 4: 160M shows the same explosion — between step4000 and step5000

At step4000, 160M has only D with a producing layer (prod_L=5); 8 T2 letters show
orth only in top5 (not top1). At **step5000**, 16+ letters are already at prod_L=8.
The jump is equally abrupt.

Both models install their letter-routing circuit at approximately the same absolute
training step (~4000–5000 steps), despite differing in depth, width, and routing
layer. The "slot is ready before the animal occupies it" pattern holds for both.

### Finding 5: T1 emergence timeline at 410M (corrected with actual logits)

| first T1 | letters |
|----------|---------|
| step32   | T (transient) |
| step3000 | D |
| step6000 | B, E, T (T re-emerges) |
| step7000 | D, E, W |
| step8000 | D, M, W |
| step16000 | B, C, D, E, L, M, W |
| step32000 | B, C, D, E, F, G, L, M, O, R, W, Z |
| step64000 | A, B, C, D, E, F, G, J, M, O, R, W, Y |
| step100000 | A, B, C, D, E, F, G, H, J, K, M, O, P, R, W, Z |
| step143000 | B, C, D, E, F, G, H, J, K, L, M, O, R, W, Z (final: 15 T1) |
| never (T2) | I, N, Q, S, U, V, X |

The T1 build-up is rapid between step6000 and step100000 (roughly ×16 in training
steps). The final state has 15 T1 letters.

### Finding 6: T1 emergence at 160M (13 checkpoints)

| step   | T1 | letters |
|--------|----|---------|
| step4000 | 1 | D |
| step5000 | 0 | — (circuit wired, no T1 yet) |
| step8000 | 9 | E F G K M O S T W |
| step16000 | 17 | B D E F G H I J K L O R U V X Y Z |
| step32000 | 19 | D E F G H J K L M O R S T U V W X Y Z |
| step143000 | 12 | C D E F H J K L M O P Y (final) |

Peak at step32000 (19/26), then regression to 12/26 at the final checkpoint —
same late-training competition/regression as 410M.

Notable: several letters that were T1 at step32000 with non-canonical top-1
tokens (D=duck, M=monkey, W=worm, S=s-bare) regress to T2 at step143000 or
change to other animals (D→dog at step143000).

### Finding 7: peak T1 and late-training regression

At 410M, the T1 peak is **step100000 (16/26)**. The final state (step143000) drops
to 15/26. Some priors weaken slightly in the last 43,000 training steps (L drops
out at step143000 vs step100000).

At 160M, peak T1 is **step32000 (19/26)**. The final state (step143000) drops to
12/26 — a larger regression than 410M. Some of this is genuine weakening of priors
(S, T, W drop from T1 to T2); some is the specific animal changing (D: duck→dog,
M: monkey→m-bare).

### Finding 8: K and N use embedding-level routes throughout (410M)

K has prod_L=0 at nearly every checkpoint from step8 onwards — the K→k-bare prior
routes entirely through the first layer, bypassing L13. N has prod_L=-1 (embedding)
from at least step1000 onwards; "nose" is embedded from very early training.

These letters bypass the L13 routing circuit entirely.

---

## Part C findings — QK vs VO timing (160M, L8h10)

### Finding C1: QK precedes VO by approximately one training phase

The key comparison window is step4000–step5000, just as the routing circuit
installs:

| step   | QK>0.15 | VO@L8 | reading |
|--------|---------|-------|---------|
| step2000 | 0/26  | 4/26  | both noise — head not yet functional |
| step4000 | 20/26 | 2/26  | **QK crystallised, VO absent** |
| step5000 | 23/26 | 15/26 | VO follows one step later |
| step8000 | 26/26 | 24/26 | both saturated |
| step16000| 26/26 | 26/26 | fully operational |

At step4000, L8h10 already attends strongly to the letter token for 20/26
letters (mean attn ≈ 0.30–0.54 on the letter position; uniform baseline ≈ 0.04).
The VO signal — orth appearing at the L8 output — is present for only 2/26
letters at that same step. One training step later (step5000), VO fires for
15/26 letters while QK is already at 23/26.

**QK crystallises before VO by roughly one training step (~1000 gradient
steps) in wall-clock training time.**

### Finding C2: the "slot ready before the content" observation has a mechanistic basis

Part B showed that the routing circuit (prod_L = 8 for all letters) forms at
step5000, before any letter reaches T1 (T1=0 at step5000). Part C gives the
mechanism: at step4000 L8h10 has already learned to attend to the letter token
(QK), but its value/output projection does not yet carry the letter→animal
content. The head "knows where to look" one step before it "knows what to
write."

### Finding C3: QK attention strengthens monotonically through step16000

The attention weight on the letter token grows from ~0.03 (random, step0) to
~0.30–0.55 (step4000) to ~0.60–0.93 (step8000) to ~0.69–0.96 (step16000).
By step16000, nearly all attention mass is concentrated on the letter token
for most letters. At step32000 the weights drop slightly (~0.43–0.88),
suggesting some redistribution as the circuit matures.

---

### Finding 9: I never acquires a stable animal prior at either model

At 410M, I's top-1 = "idiot" throughout late training (prod_L=13, T2 at final).
"Idiot" satisfies orth but is not an animal. No animal for I has crystallised at
any checkpoint at either size.

---

## Interpretation

**The L13 transition at step4000 (410M) is the mechanistic birth of the
letter-routing circuit.** The orthographic constraint wires through L13 all at
once for 20+ letters in a single step; specific animals then crystallise
individually over the next ×40 in training steps (step4000 → step143000).

**The L13 circuit (410M) and L8h10 circuit (160M) are analogous.** Both are
a specific network locus where letter→animal routing is concentrated. 160M uses
a single head (L8h10 for 22/26 letters); 410M uses an entire layer (L13) as
the primary routing layer, with individual letters later developing shallower
routes as their priors sharpen.

**Both models show the same two-phase pattern:**
1. A routing circuit forms abruptly at ~step4000–5000 (L13 at 410M, L8 at 160M)
2. Specific letter–animal pairs crystallise into T1 one by one over the next ×6–×30
   in training steps

The circuit appears before any prior fully crystallises — the "slot" is ready
before the specific animal occupies it.

**The explosion happens at the same absolute training step (~4000–5000) for both
models**, despite a 2.5× parameter-count difference. This suggests the trigger is
a corpus-level threshold (enough co-occurrences of letter–animal pairs have been
seen) rather than a compute-budget threshold.

---

## Open questions

**Why step4000 for both models?** This corresponds to ~2.8% of total training. A
plot of loss curve or gradient norm at this step would reveal whether it aligns with
a known phase transition in Pythia training dynamics.

**I=idiot:** why does 'i' route to "idiot" rather than an animal? A logit-lens
probe at L13 for the 'I' token across checkpoints would show whether any
I-initial animal ever competed with "idiot" for the I-slot.

---

## Files

```
sub41o_attn_attribution/
    README.md                         — this file
    attn_attribution.py               — Part A: mechanism at step143000 (160M, 410M)
    layer_trace_sweep.py              — Part B: checkpoint sweep, all-layer trace
    attn_pattern_sweep.py             — Part C: QK vs VO timing at L8h10 (160M)
    results/
        attn_attribution.json         — Part A results
        layer_trace_160m_410m.json    — Part B results (both sizes, all checkpoints)
        attn_pattern_sweep.json       — Part C results (160M, 13 checkpoints)
    wrong-tier-labels/                — v1 (flawed tier assignments)
        README.md
        attn_attribution.py
        results/
```
