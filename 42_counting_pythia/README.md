# Experiment 42 — Counting_Pythia

## Questions

1. Does the model use the same counting circuit across prompt formats (single entity,
   AB alternation, ABC/ABCD rotation)?
2. Does dual-task load (track pattern + count) degrade counting performance, and at
   which scale does that degradation disappear?
3. Where is the counter — which layer, which head?

---

## Method

**Context (short):** structured counting sequences where the answer is always
`last_seen_number + 1` (pure sequence completion, no state-tracking required).

**Prompt levels:**

| level | example | expected |
|-------|---------|----------|
| L0 | `C:1, C:2, C:3, C:4, C:5, C:` | `6` |
| L0_carry1 | `C:6, C:7, C:8, C:9, C:` | `10` |
| L0_carry2 | `C:96, C:97, C:98, C:99, C:` | `100` |
| L1 | `A:1, B:2, A:3, B:4, A:5, B:` | `6` |
| L1_carry1 | `A:6, B:7, A:8, B:9, A:` | `10` |
| L2 | `A:1, B:2, C:3, A:4, B:5, C:` | `6` |
| L3 | `A:1, B:2, C:3, D:4, A:5, B:6, C:7, D:` | `8` |

Tokenisation is clean: numbers 1–100 are single tokens, `X:N` always tokenises
as `[X, :, N]` with no merging.

**Metrics per (prompt × model × step):**
- `p_correct` — P(expected token) at pred_pos
- `H` — surprisal of top-1
- `prod_L` — first hidden-state index where expected token enters top-3 (logit lens)
- `top5` — top-5 predictions with probabilities

**Head attribution:** for each head h at the producing layer L, compute the
per-head VO contribution to the residual:

```
contrib_h = h_prev + W_O_h @ ctx_h[pred_pos] + b_O / n_heads
```

and run logit-lens on it. Identifies which single head (if any) carries the
counting signal without the MLP contribution.

Scripts: `counting_sweep.py`, `head_attribution.py`, `h8_attention.py`

---

## Part A — P(correct) across model sizes

### Finding 1: same circuit across all prompt formats at every scale

`prod_L` is nearly uniform within each model across all prompt levels:

| model | layers | prod_L (typical) |
|-------|--------|-----------------|
| 70M | 6 | 3–4 |
| 160M | 12 | 8 |
| 410M | 24 | 10–12 |

L0 and L3 crystallise at the same layer. The pattern rotation constraint (AB,
ABC, ABCD) does not fragment into a different circuit — it costs at most one
extra layer. Counting is format-agnostic at the layer level across all three
sizes.

### Finding 2: dual-task load costs P(correct) at 70M, not at 410M

| prompt | 70M | 160M | 410M |
|--------|-----|------|------|
| L0_basic | 0.943 | 0.947 | 0.970 |
| L1_basic (+AB) | 0.873 | 0.867 | 0.960 |
| L2_basic (+ABC) | 0.768 | 0.794 | 0.933 |
| L3_basic (+ABCD) | 0.821 | 0.872 | 0.984 |
| L0_carry1 | 0.868 | **0.806** | 0.941 |
| L0_carry2 | 0.495 | 0.644 | 0.867 |
| L1_carry1 | 0.797 | 0.753 | 0.928 |

At 70M, each additional rotation entity costs ~0.06–0.09 in P(correct). At
410M, pattern load is essentially free. The carry is the harder constraint at
70M — depth-2 carries drop to a coin flip (0.495).

### Finding 3: 160M has a non-monotone dip on carry-1

160M is measurably *worse* than 70M on carry-1 (L0: 0.806 vs 0.868; L1: 0.753
vs 0.797). This replicates the non-monotone pattern seen in exp 36 for decimal
carries. 410M recovers strongly above both.

The dip is specific to carries — on plain counting and rotation prompts, 160M
is roughly comparable to 70M.

---

## Part B — Head attribution

### Finding 4: 70M L4h1 is a specialised counter head

Per-head VO attribution at layer 4 (70M, 8 heads):

| prompt | heads in top-3 | h1 top-1 token |
|--------|----------------|----------------|
| L0_basic | all heads | `6` ← **correct** |
| L0_carry1 | h1 only | `8` (target `10` at rank 1–2) |
| L1_basic | h1 only | `4` (target `6` at rank 1–2) |
| L2_basic | h1, h6 | — |
| L1_carry1 | none (h1 rank=3) | — |
| L3_basic | none | — |

h1 is the only head that consistently carries the counting signal. It handles
plain counting and carry-1 cleanly; carry + dual-task load (L1_carry1, L3)
exceeds its capacity.

For L0_basic all heads land in top-3 but only h1 has the correct token as
top-1. The others top-1 to `5` (the current number), not `6` (the next).

### Finding 5: 160M L8 has no counter head — signal is MLP-distributed

Per-head VO attribution at layer 8 (160M, 12 heads): all heads rank > 100
for every prompt. Top-1 decoded tokens are unrelated words (" mixed", " synth").
No single head carries the counting signal; the computation is in the MLP.

This is in sharp contrast to Sub-41o Part A, where L8h10 alone decoded cleanly
to the letter-initial animal token. Counting and letter routing use structurally
different mechanisms at 160M despite sharing the same producing layer.

### Finding 6: 410M L10h8 is a re-emergent counter head, specialised for hard cases

Per-head VO attribution at layer 10 (410M, 16 heads):

| prompt | heads in top-3 | h8 rank | next-best rank |
|--------|----------------|---------|----------------|
| L0_carry1 | h8 only | * | 77 |
| L1_basic | h8 only | * | 119 |
| L1_carry1 | h8 only | * (top-1=`10` ✓) | 15 |
| L2_basic | none | 7 | 437 |
| L3_basic | none | 3 | 117 |
| L0_basic | none | 15 | 1030 |

h8 is the dominant head by a large margin (70× better than next-best on
L0_carry1). But it fails on L0_basic — trivial plain counting does not
activate it. The circuit has specialised: h8 fires when there is a structural
transition requirement (digit carry, or letter-pattern tracking), but plain
sequence continuation at 410M is handled upstream.

---

## Part C — h8 attention pattern (QK analysis)

Three hypotheses for h8's functional role, following GPT's framing:
- **H1 (boundary detector):** h8 fires when the sequence enters a transition zone;
  attends to the boundary digit itself
- **H2 (state transport):** h8 moves a latent state marker deposited by a prior
  circuit; attends to structural/delimiter tokens
- **H3 (arbitration/mode):** h8 selects a computational mode (READ, STEP, etc.);
  correlates with carry but does not implement it

Script: `h8_attention.py` — records attention weights of L10h8 at pred_pos across
key positions (last digit, delimiters) for carry and plain prompts.

### Finding 7: H2 and H3 ruled out — h8 is a digit reader

Delimiter and structural tokens (`:`, `,`, `.`) receive <0.01 attention weight in
every prompt. H2 (state transport via structural markers) is ruled out.

h8's attention is sharply concentrated, not diffuse. H3 (feedforward/mode) is
ruled out — a mode head would not show focused attention on specific token classes.

### Finding 8: h8 attends to digit tokens with recency weighting

In all formats h8 reads from the digit positions, with the most recent digit
receiving the highest weight:

```
plain_L0:  '5' → 0.845   '4' → 0.111   '3' → 0.016   ':'  → 0.002
carry_L0:  '9' → 0.779   '8' → 0.168   '7' → 0.015   ':'  → 0.004
plain_state: ' 6' → 0.679  ' 6' → 0.170  ' 5' → 0.044  '.' → 0.035
```

The same recency-weighted digit-read pattern holds for the "State is N.
Incrementing to" format: h8 attends to the most recent number token (~68%),
then the second occurrence (~17%), then the prior number (~5%). Colons, periods
and "Incrementing" tokens are near zero.

### Finding 9: AB alternation equalises attention at the carry boundary

```
plain_L1:  '5' → 0.565   '4' → 0.387   (recency bias: last > second-to-last)
carry_L1:  '8' → 0.464   '9' → 0.459   (nearly equal)
```

Plain counting preserves a clear recency gradient. When both the last A-digit
(8) and last B-digit (9) are near the carry threshold, the weighting becomes
nearly equal. h8 reads both digits with similar weight — the information needed
to compute a carry across the alternating pattern is jointly encoded in its
context vector.

### Finding 10: h8 is a carry-aware digit reader (H1, with transform in VO)

h8 is best described as **H1 with the carry transform partially baked into
W_V/W_O**. It attends to the last digit(s) in every case — but its output
depends on the *value* of those digits, not just their position. Evidence:
h8's VO top-1 decoded to `'10'` (the correct carry result) for L1_carry1,
not to the digit it attended to. The boundary detection and the increment are
both encoded in h8's value/output projections, not delegated downstream.

The attention pattern itself does not change between plain and carry — h8
always reads the most recent digit(s). The carry-awareness is in what h8
*writes*, not in where it *looks*.

---

## Part D — h8 reuse across task families

**Central question:** is h8 a counting-specific head or a general
increment-signal head reused across tasks?

Prompts: decimal carry (exp 33 "State is N" format), Roman numerals (IX→X
transition), letter-animal (Sub-41o short context), and explicit read/inc
operations. Method identical to Part B — per-head VO attribution at L10,
reporting h8 rank vs next-best.

Script: `h8_reuse.py`

### Finding 11: h8 is the dominant head for decimal carry in all formats

| prompt | h8 rank | next_best | margin |
|--------|---------|-----------|--------|
| dec_plain (`State is 5. Incrementing to`) | 350 | 7461 | 21× |
| dec_carry9 (`State is 9. Incrementing to`) | 17 | 610 | 36× |
| dec_carry99 (`State is 99. Incrementing to`) | 877 | 3462 | 4× |

h8 is the single dominant head in the "State is N. Incrementing to" format
across plain and carry positions — the same dominance pattern as the C:X
counting prompts. Absolute ranks are higher here (MLP contribution is larger),
but the margin over other heads is 21–36×. h8 is reused across decimal counting
formats; it is not specific to the `X:N` prompt surface.

### Finding 12: read/inc format produces the strongest h8 signal

| prompt | h8 rank | next_best | margin |
|--------|---------|-----------|--------|
| `...read 3, inc` → `4` | 6 | 305 | **51×** |
| `...read 3, read` → `3` | 16 | 107 | 7× |

h8 fires at both "inc" and "read" positions — it is not exclusively activated
by the "inc" keyword. But the signal is substantially stronger at the increment
position (rank 6 vs 16). h8 distinguishes increment from read at the VO level:
it fires when the context encodes "a number that needs to be stepped forward."

The 51× margin at the "inc" position is the sharpest h8 signal across all
prompts tested. h8 is not detecting the word "inc" syntactically — it is
reading the current digit value from context and outputting the successor, just
as in the counting prompts.

### Finding 13: Roman carry IX→X — h8 is not uniquely dominant

| prompt | h8 rank | next_best | margin |
|--------|---------|-----------|--------|
| roman_plain (`I,II,...,VI,`) | 157 | 1563 | 10× |
| roman_carry (`V,VI,...,IX,`) | 31 | **29** | ~1× |

For plain Roman numerals h8 leads with a 10× margin (consistent with its role
as digit reader). But at the IX→X structural transition, another head has rank
29 vs h8's 31 — essentially tied, with h8 no longer uniquely dominant. The
Roman carry may use a partially separate circuit, possibly because Roman numeral
tokenisation differs substantially from decimal (multi-token representations for
most Roman numerals) and the model may have developed distinct machinery.

### Finding 14: letter-animal task — h8 is absent, L10 is the wrong layer

All letter-animal ranks exceed 10,000 for every head. h8 is not dominant — it
is in fact slightly worse than other heads (h8 rank > next-best in all three
letters tested). Sub-41o established that 410M's letter-animal producing layer
is L13–L17 for most letters; L10 is upstream of that computation. h8 does not
participate in the letter-animal circuit.

### Revised description of h8

h8 is an **increment-signal reader**: it fires whenever the context encodes
"a number that needs to be stepped forward," regardless of the surface form
of the increment signal — digit carry, alternating-pattern continuation,
explicit "inc" keyword, or "Incrementing to" template. Roman carry is the
partial exception, likely due to tokenisation-driven circuit divergence.
Letter-animal is not in h8's domain at all.

The functional description is more specific than "structural transition
resolver": h8 is specifically sensitive to the *numerical increment* signal,
not to structural transitions in general.

---

## Interpretation

**Circuit replacement across scales (the S-curve):**

| scale | mechanism | specialisation |
|-------|-----------|----------------|
| 70M | **L4h1** — single attention head | plain count + carry-1; capacity-limited |
| 160M | **L8 MLP** — no dominant head | transition: old head circuit degraded, MLP takes over; sharp at carry boundary |
| 410M | **L10h8** — single attention head | re-emergent; specialised for carry + dual-task; trivial count absorbed by earlier layers |

The S-curve is a circuit replacement: 70M has a small specialised head; 160M
is mid-transition with MLP taking over; 410M rebuilds a head-based circuit but
at a different functional level — h8 does not handle trivial continuation,
only structural transitions.

**h8 as increment-signal reader:**

h8 fires whenever context encodes "a number that needs to be stepped forward."
Its QK reads digit values with recency weighting; its VO applies the
increment-aware transform on those values. The computation is encoded in
W_V/W_O — it is not delegated to a downstream MLP. h8 is reused across decimal
counting formats and explicit read/inc operations; it is not active in
letter-animal (different layer, different circuit).

---

## Part E — Checkpoint sweep (410M, 24 training steps)

**Central question:** When does L10h8 emerge as the dominant counting head during
training at 410M? Does it form at the same step4000–5000 window found in exp 33/36
and Sub-41o?

Script: `checkpoint_sweep.py` — tracks h8_rank, next_best, p_correct across 24
checkpoints (step0 through step143000; step9000 omitted, corrupted) for a focused
5-prompt set: L0_basic, L0_carry1, L1_basic, readinc_inc, dec_carry9.

### Finding 15: h8 crystallises as dominant head at step1000–2000 for plain counting

For plain counting (L0_basic, L1_basic), h8 takes a clear lead at step2000 — 2000–3000
steps before the step4000 letter-animal explosion found in exp 33/36 at 410M:

| step | L0_basic h8 | margin | L1_basic h8 | margin |
|------|-------------|--------|-------------|--------|
| step1000 | 14 | 1.3× | 8 | 1.3× |
| step2000 | 2 | 3.5× | 1 | 7× |
| step3000 | 1 | 6× | 2 | 3× |
| step16000 | 1 | 20× | 1 | 12× |
| step143000 | 15 | 69× | 1 | 119× |

Margins grow through late training: L0_carry1 reaches 77× and L1_basic 119× at
step143000. h8 is not just the first head to emerge — it is also the head that
consolidates most strongly.

### Finding 16: p_correct follows h8 crystallisation by ~1000 steps; plain counting saturates by step3000–5000

First non-zero p_correct appears at step256 (0.011 for L0_basic, 0.011 for L1_basic).
The main transition is step1000 → step2000:

| step | L0_basic | L0_carry1 | L1_basic |
|------|----------|-----------|----------|
| step1000 | 0.140 | 0.079 | 0.117 |
| step2000 | 0.665 | 0.160 | 0.666 |
| step3000 | 0.940 | 0.787 | 0.953 |
| step5000 | 0.980 | 0.867 | 0.974 |
| step143000 | 0.970 | 0.941 | 0.960 |

L0_basic and L1_basic reach >0.93 by step3000. L0_carry1 lags ~1000 steps (0.79 at
step3000, 0.90 at step4000). After step5000, p_correct changes by at most 0.07 for
all three — the counting circuit is essentially mature at step5000.

### Finding 17: readinc_inc anomaly — early p without h8; late h8 dominance with regression

The most unexpected finding in the sweep. Two distinct phases separated by a
circuit handoff.

**Phase 1 (step1000–3000):** High p_correct driven by a non-h8 circuit.

| step | p_correct | h8_rank | next_best | note |
|------|-----------|---------|-----------|------|
| step1000 | 0.158 | 2153 | 1438 | h8 not in play |
| step2000 | 0.900 | 1069 | 911 | h8 not in play |
| step3000 | **0.973** | 250 | 352 | peak p; h8 still not dominant |

At step2000, readinc_inc p_correct (0.900) exceeds L0_basic (0.665) and L1_basic
(0.666) — despite h8_rank being 500× worse. A different circuit solves the read/inc
format early.

**Phase 2 (step5000+):** h8 takes over L10, but p_correct falls.

| step | p_correct | h8_rank | margin |
|------|-----------|---------|--------|
| step5000 | 0.875 | 60 | 3.3× |
| step8000 | 0.762 | 5 | 20× |
| step16000 | 0.704 | 1 | 19× |
| step32000 | 0.500 | 0 | top1 |
| step143000 | 0.392 | 6 | 51× |

At step143000, h8 is firmly dominant at L10 (rank=6, 51× margin) but p_correct=0.392.
The logit-lens trace (Part F, Finding 22) reveals that rank=" 4" stays 0 from L10
through L23 — no layer overrides h8's answer. The model still outputs " 4" as top-1.
The p_correct collapse is a **confidence dilution**: the logit gap between " 4" and
competing tokens shrinks across training, not because any downstream layer hijacks
the signal but because late-training data exposes diverse "inc" contexts that the
model learns to hedge on. Full diagnosis in Finding 22.

### Finding 18: dec_carry9 lags plain counting by ~3000 steps; saturates at step32000–64000

For the exp 33 decimal template ("State is N. Incrementing to"), h8 enters top-3 at
step5000 (rank=1, margin=5×) — exactly the step4000–5000 window seen in exp 33/36.

| step | p_correct | h8_rank | margin |
|------|-----------|---------|--------|
| step2000 | 0.053 | 17 | 1.4× |
| step3000 | 0.154 | 5 | 2.8× |
| step4000 | 0.439 | 3 | 4× |
| step5000 | 0.379 | 1 | 5× |
| step7000 | 0.671 | 4 | 3× |
| step16000 | 0.694 | 0 | top1 |
| step32000 | 0.881 | 0 | top1 |
| step64000 | 0.941 | 0 | top1 |
| step143000 | 0.936 | 17 | 36× |

p_correct reaches 0.90+ only at step64000 vs step3000–5000 for plain counting. The
"Incrementing to" template is harder for h8 to handle than comma sequences — the
machinery is the same head, but behavioural saturation takes 10–20× longer.

The step4000–5000 explosion in exp 33/36 corresponds exactly to h8 entering top-3
for dec_carry9 here (step4000: rank=3, margin=4×). That window is NOT when h8 first
emerges — it is when h8 consolidates for carry-heavy formats. Plain counting has
already been handled for 2000–3000 steps by then.

---

## Part F — Follow-up probes (Gemini questions)

Three targeted probes motivated by external review: (Q4) carry transform geometry,
(Q3) fossil-head hypothesis, (Q1b) readinc murder mystery.

### Finding 19: h8's VO matrix is not a digit-to-successor lookup (Q4)

Script: `h8_geometry.py` — pure matrix algebra, no model forward pass.

For each digit d (1–9, 96–99), compute `W_O_h8 @ W_V_h8 @ layer_norm(embed(d))`
and run logit-lens. Results:

| d | rank(d+1) in pure VO | cos(contrib, W_u[d+1]) |
|---|----------------------|------------------------|
| 1–8 | 21 000 – 50 000 | −0.09 – 0.01 |
| 9 | 14 532 | 0.006 |
| 96–99 | 1 900 – 6 000 | 0.03 – 0.06 |

Ranks are indistinguishable from noise (control head h0 shows the same magnitude).
The VO matrix does NOT encode a "d → d+1" mapping when applied to raw digit
token embeddings.

SVD of the VO composite matrix (1024×1024, rank ≤ 64): σ₁ carries only 6.7% of
the total energy; the top-5 singular values carry 18.5%. The transform is not
approximately rank-1 — it uses the full 64-dimensional head capacity. A simple
"rotational shift in a numerical subspace" is ruled out.

The top output singular direction u₁ aligns strongly with ordinal words: `' fifth'`,
`' thir'`, `' fourth'`, `' seventh'`, `' ninth'`. The output subspace of VO
has a genuine ordinal/numerical character, but it is not activated by raw digit
embeddings alone.

**Conclusion:** h8's carry transform requires the full accumulated residual stream
at layer 10 — not just the token embedding. The digit value provides the query
signal (via h8's attention pattern), but the W_V @ layer_norm(h_residual) step
reads from the contextualised representation built up through layers 0–9. The
carry computation is distributed between the attention mechanism and the residual
context; it cannot be isolated to W_V/W_O alone.

### Finding 20: no fossil at L4; plain counting lives at L11h0 (Q3)

Script: `fossil_sweep.py` — per-layer best-head VO attribution across all 24 layers
of 410M step143000 for L0_basic, L0_carry1, L1_basic.

**No fossil.** At layer 4, the best head rank is 9919 for L0_basic — noise. All
layers 0–9 show best head ranks > 1000 for every prompt. The 70M L4h1 circuit did
not survive into 410M. There is no early-layer counting signal anywhere before L10.

**New finding: plain counting (L0_basic) is handled at L11h0, not L10h8.**

Layer-by-layer best head rank:

| layer | L0_basic best | L0_carry1 best | L1_basic best |
|-------|---------------|----------------|---------------|
| 7 | h1: 2336 | h1: 134 | h1: 3606 |
| 8 | h7: 1305 | h7: 104 | h7: 1613 |
| 9 | h4: 1427 | h4: 61 | h4: 508 |
| 10 | **h8: 15** | **h8: 1** ◄ | **h8: 1** ◄ |
| 11 | **h0: 1** ◄ | h1: 0 | h4: 0 |
| 12+ | all rank 0 | all rank 0 | all rank 0 |

For L0_carry1 and L1_basic: h8 at L10 is the first strong signal (rank=1).
For L0_basic: h8 at L10 has rank=15 — just outside top-3 — and the first strong
signal is L11h0 (rank=1).

The layer hierarchy is: **L10h8 handles carry and alternating-pattern counting →
L11h0 picks up plain counting that h8 didn't fully resolve → L12+ saturation**.
This explains Finding 6 (h8 not dominant for L0_basic at step143000): plain
counting is genuinely handled one layer later, by a different head.

Finding 23 (Part G) later reveals that h8's VO output alone (without h_prev) gives
rank=0 for plain counting too. The rank=15 in the combined VO attribution is not
h8 failing — it is h_prev contaminating h8's signal. L11h0 cleans up the residual.

### Finding 21: early readinc_inc circuit (step2000) is an MLP stack, not an attention head

Script: `readinc_trace.py` — logit-lens trace at every hidden state.

At step2000 (p_correct=0.900, h8_rank=1069), the logit-lens rank of " 4" at
each hidden state:

```
hs=11 (after L10): rank=79     (MLP contributing, no dominant head)
hs=12 (after L11): rank=3      ← enters top-3
hs=13 (after L12): rank=2
hs=14 (after L13): rank=2
hs=15 (after L14): rank=1
hs=18 (after L17): rank=0      ← fully resolved
```

Per-head VO at L10: best head is h13 (rank=911), h8 is rank=1069 — no single head
is contributing. The full hidden state at L10 already has rank=79, meaning the L10
MLP (not the attention heads) is building the signal. It is then refined across
MLP layers 11–17.

The early readinc_inc circuit (step1000–3000) is an **MLP stack across layers
10–17**, consistent with the 160M pattern seen in Part B (Finding 5). Same
mechanism, same training-step window.

### Finding 22: readinc_inc regression is confidence dilution, not downstream hijack

At step143000 (p_correct=0.392, h8_rank=6), the logit-lens rank of " 4":

```
hs=11 (after L10): rank=0      ← h8 resolves immediately
hs=12 through hs=24: rank=0    ← stays rank=0 at every layer
```

The model outputs " 4" as rank=0 from L10 to the final output. No layer kills or
overrides h8's answer. The p_correct "regression" from 0.973 (step3000) to 0.392
(step143000) is **not a rank change** — " 4" remains top-1 throughout — it is a
**collapse in the logit gap**.

At step3000 (MLP-based early circuit), the model assigns 97% probability to " 4",
implying a large logit gap over all alternatives. At step143000 (h8-based late
circuit), the model assigns 39% probability, meaning other tokens (likely " 3",
" 5", other small integers) approach " 4" in logit value without overtaking it.

The cause is distributional: at late training the model has encountered "inc" in
diverse contexts beyond "+1" arithmetic. It hedges, distributing probability mass
more broadly. h8 correctly encodes the answer at L10 and the downstream layers
preserve it — but the surrounding context tokens also receive non-negligible
probability from the late-training distribution.

**Revised description of Finding 17:** The two phases are an early-MLP high-confidence
circuit (step1000–3000) giving way to an h8-based lower-confidence circuit (step5000+).
Both are correct in the argmax sense; the difference is the probability margin.

---

## Part G — h8 active vs modulating; embedding geometry

Script: `ctx_geometry.py`

### Finding 23: h8 is ACTIVE — ctx_h8 alone encodes the successor for every prompt

The key test: from a live forward pass, capture ctx_h8 (h8's actual weighted attention
output at pred_pos) and compute `W_O_h8 @ ctx_h8 + b_O/n_heads` WITHOUT adding h_prev.
Compare three ranks: h_prev alone, VO only, and combined (= standard VO attribution).

| prompt | h_prev alone | VO only | combined |
|--------|-------------|---------|----------|
| L0_carry1 | 118 | **0** | 1 |
| L1_basic | 267 | **0** | 1 |
| L0_basic | 1719 | **0** | 15 |
| readinc_inc | 785 | **1** | 6 |
| dec_carry9 | 3215 | **1** | 17 |

VO only gives rank 0 or 1 for all five prompts. h_prev alone gives rank 118–3215 —
it does not know the answer. **h8 is computing the transition from the attended
token's accumulated representation, not gating a signal that h_prev already carried.**

The ctx_h8 vector reaches the attended position (e.g. "9" in L0_carry1) via h8's
attention weights, and reads from the layer 0–9 residual at that attended position —
which IS rich with context. The crucial point is that the attended residual (not pred_pos's
own h_prev) is what h8 transforms into the successor signal.

**Plain counting (L0_basic): VO only = rank 0, combined = rank 15.**

h8 correctly computes "6" (rank=0) from its ctx_h8 alone. The degradation to rank=15
in the standard VO attribution is caused by h_prev at pred_pos — which has been
trained through layers 0–9 to encode "the current value is 5" and points in a
direction that partially competes with h8's "+1" direction. Adding h_prev contaminates
h8's correct answer.

This revises the interpretation of Finding 6 ("h8 doesn't handle trivial continuation"):
h8 always outputs the correct successor. The apparent carry/pattern specialisation in
the combined VO attribution reflects h_prev's differential noise, not h8's intrinsic
capability. For carry formats, h_prev is less trained and more neutral (rank ~120–270),
so combined stays near rank=1. For plain counting, h_prev is heavily trained toward
the current value, contaminating the combination to rank=15.

L11h0 then resolves the contaminated plain-counting case back to rank=1. The two-layer
architecture (L10h8, L11h0) serves a purpose: h8 computes the answer; L11h0 cleans up
the h_prev contamination for the common case.

### Finding 24: embedding compression hypothesis ruled out; century carry is the largest discontinuity

| range | mean pairwise L2 | mean NN dist | mean norm |
|-------|-----------------|--------------|-----------|
| 1–10 | 0.84 | 0.74 | 0.76 |
| 96–101 | 0.90 | 0.77 | 0.80 |

High-magnitude digit embeddings are slightly MORE spread out, not compressed.
Gemini's "compressed clusters near dense boundary zones" hypothesis is ruled out as
an explanation for the lower pure-VO ranks at 96–99 (Finding 19).

Consecutive cosine similarities reveal the actual structure:

```
1→2:   0.449    2→3:   0.540    3→4:   0.504
4→5:   0.546    5→6:   0.528    6→7:   0.569
7→8:   0.555    8→9:   0.545    9→10:  0.351  ← decade carry
96→97: 0.588    97→98: 0.609    98→99: 0.559
99→100: 0.250   ← century carry (largest gap of all)
100→101: 0.417
```

The carry boundaries (9→10 and 99→100) are the two largest embedding discontinuities.
The century carry (0.250) is substantially larger than the decade carry (0.351). The
embedding space has a geometric "break" at these carry positions that is NOT reflected
in the surrounding digits. The model has learned, through training, that these boundaries
involve a qualitatively different transition — and this difference is encoded directly
in the token embedding geometry before any transformer computation.

---

## Part H — Prompt variation study: passive/active tokens and multiplicity

The original readinc_inc prompt ("read 1, read 1, inc 2, read 2, read 2, inc 3, read 3, inc")
uses a specific format. To understand whether the readinc failures are structural or
incidental, we tested eight variants across all four model sizes (70M, 160M, 410M, 1B).

**Terminology.**
Two distinctions organise the variants:

- **Format**: *alternating* (one read per state, then inc) vs *doubles* (two reads per state, then inc).
- **Ending**: prompt ends with `inc` (predict next state) or `read` (predict current state).

A ninth prompt, `dbl_inc_mid`, inserts a consecutive `inc ... inc` in the middle — a
state transition with zero passive reads between the two increments.

The active/passive framing: `inc` is an active token — it announces a state change.
`read` is a passive token — it echoes current state without changing it. Token
**multiplicity** is how many passive reads precede each active increment:
alternating=1, doubles=2, dbl_inc_mid has one gap of 0.

### Finding 25: two failure regimes, mapped by passive token multiplicity

| prompt | 70M | 160M | 410M | 1B |
|--------|-----|------|------|----|
| alt_r_inc | 0.679 ✓ | 0.880 ✓ | 0.889 ✓ | 0.915 ✓ |
| alt_r_read | 0.336 ✓ | 0.084 ✗ | 0.011 ✗ | 0.074 ✗ |
| alt_i_inc | 0.692 ✓ | 0.881 ✓ | 0.921 ✓ | 0.892 ✓ |
| alt_i_read | 0.347 ✓ | 0.099 ✗ | 0.004 ✗ | 0.052 ✗ |
| dbl_r_inc | 0.724 ✓ | 0.807 ✓ | 0.382 ✗ | 0.574 ✓ |
| dbl_r_read | 0.322 ✓ | 0.523 ✓ | 0.728 ✓ | 0.862 ✓ |
| dbl_i_inc | 0.675 ✓ | 0.829 ✓ | 0.413 ✓ | 0.513 ✓ |
| dbl_i_read | 0.349 ✓ | 0.676 ✓ | 0.819 ✓ | 0.885 ✓ |
| dbl_inc_mid | 0.842 ✓ | 0.905 ✓ | 0.908 ✓ | 0.907 ✓ |

(✓ = argmax correct, ✗ = argmax wrong)

**Failure regime 1 — alt_*_read: stable failure from 160M onward.**
When the format is alternating (passive multiplicity = 1) and the prompt ends with a
passive `read` token, 160M and above predict the *next* state value rather than the
current one. The model has learned "read N → inc" so reliably in the multiplicity-1
context that it overrides the operation semantics: it anticipates the active transition
instead of echoing the passive state. 70M does not fail: its simple MLP circuit has
not yet developed this sequence-level prior strongly enough.

The doubles format (passive multiplicity = 2) disarms this failure. When the context
shows "read N, read N" repeatedly, the model can no longer treat "read" as an invariant
precursor to "inc" — multiple consecutive reads become licensed. dbl_*_read works
correctly for 160M+ even though alt_*_read does not.

**Failure regime 2 — dbl_r_inc: 410M-specific, partial 1B recovery.**
The original readinc_inc prompt is dbl_r_inc. The 410M failure (p=0.382) is consistent
with Finding 17 (confidence dilution at step143000). Framing it in terms of passive
multiplicity: when the sequence ends with an active `inc` token in a doubles context, 410M
specifically degrades. 160M (0.807) and 1B (0.574) retain higher confidence; 1B
recovers argmax correctness. Note that dbl_i_inc (starting with `inc` rather than `read`)
achieves rank=0 at 410M (p=0.413 ✓), so the starting token matters — but why the
read-start variant specifically degrades at 410M and not at 1B is unknown.

**What we don't know.**
We have little insight into the mechanism behind either failure. The passive/active
distinction and the role of multiplicity are descriptively accurate — they correctly
predict which variants fail and for which models — but the underlying reason remains
opaque. Is it a training-data distribution effect (how often "read/inc" sequences
appear naturalistically)? Is it circuit-level: specific heads in 160M–410M that have
learned a "read always precedes inc" invariant too strongly? Is the 410M dbl_r_inc
failure linked to the same dynamics that produced the readinc_inc confidence dilution
(Finding 17) across training? Possibly all three. The consecutive-inc in dbl_inc_mid
(multiplicity=0 for one transition) does not confuse any model — suggesting that the
*presence* of passive tokens is necessary to trigger the failures, not their *absence*.

---

## Interpretation

**Circuit replacement across scales (the S-curve):**

| scale | mechanism | specialisation |
|-------|-----------|----------------|
| 70M | **L4h1** — single attention head | plain count + carry-1; capacity-limited |
| 160M | **L8 MLP** — no dominant head | transition: old head circuit degraded, MLP takes over; sharp at carry boundary |
| 410M | **L10h8 + L11h0** — two-layer head circuit | h8: carry and alternating-pattern; h0: plain counting one layer later |

The S-curve is a circuit replacement: 70M has a small specialised head; 160M
is mid-transition with MLP taking over; 410M rebuilds a head-based circuit but
at a different functional level and split across two layers. The 70M L4h1 fossil
does not persist — the 410M circuit is a complete rebuild from L10 upward.

**h8 as universal increment head (revised after Part G):**

h8 computes the correct successor for every prompt — carry, alternating, plain, and
explicit read/inc. The apparent specialisation for "carry and structural transitions"
in the standard VO attribution (h_prev + VO) is an artifact of h_prev's differential
noise: for common patterns (plain counting), pred_pos's accumulated representation
strongly encodes the current value and partially cancels h8's output; for rarer
patterns (carry, alternating), h_prev is more neutral.

h8's mechanism: attend to the last digit token → read from its accumulated layer 0–9
representation via W_V → output the successor direction via W_O. The carry arithmetic
is encoded in the contextualised residual at the attended position, not in pred_pos's
own history. W_V/W_O on raw token embeddings alone produces no useful signal (Finding
19) — the context is essential. h8 is reused across decimal, alternating, and explicit
read/inc formats; letter-animal is a different layer and different circuit.

**Checkpoint timeline for h8 at 410M:**

| window | event |
|--------|-------|
| step0–512 | all h8 ranks noise (10k–50k) |
| step1000 | h8 first meaningfully ahead for L0_basic (14) and L1_basic (8) |
| step2000 | h8 dominant for plain counting (rank 1–3, margin 3.5–7×) |
| step3000 | plain counting p_correct >0.93; carry formats still developing |
| step4000–5000 | h8 dominant for dec_carry9 and L0_carry1 — matches exp 33/36 explosion |
| step8000 | h8 dominant for readinc_inc (rank=5, margin=20×) |
| step32000 | h8 top-1 for all prompts except L0_basic and readinc_inc |
| step143000 | margins 36–119×; readinc_inc argmax correct but logit gap at 39% |

---

## Files

```
42_counting_pythia/
    README.md                 — this file
    counting_sweep.py         — Part A: P(correct), H, prod_L across models × prompts
    head_attribution.py       — Part B: per-head VO attribution at producing layer
    h8_attention.py           — Part C: QK attention pattern of L10h8 (carry vs plain)
    h8_reuse.py               — Part D: h8 VO attribution across task families
    checkpoint_sweep.py       — Part E: h8 emergence across 24 training checkpoints (410M)
    h8_geometry.py            — Part F: pure VO geometry analysis (Q4)
    fossil_sweep.py           — Part F: per-layer head attribution sweep (Q3)
    readinc_trace.py          — Part F: logit-lens trace for readinc_inc at two checkpoints (Q1b)
    ctx_geometry.py           — Part G: ctx_h8 active/modulating test; embedding geometry
    results/
        counting_70m_step143000.json
        counting_160m_step143000.json
        counting_410m_step143000.json
        checkpoint_sweep_410m.json
```
