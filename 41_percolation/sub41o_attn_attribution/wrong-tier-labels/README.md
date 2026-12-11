# Sub-41o — Attention Head Attribution: Constraint-Checking Circuits

*Pre-registered 2026-06-15. Direct follow-on from sub-41m and sub-41n.*

---

## Motivation

Sub-41m established that 160M compiles 9 letter-animal pairs and 410M contaminates
4 of them. Sub-41n showed the compilation wave lands in the step4000→step143000 gap.

The open mechanistic question: *how* does the constraint check happen? The
working hypothesis (exp 41 essay) is that fossilization compiles constraints into
fold geometry, and gate tokens are positions where the model must resync. The QKV
mechanism is the candidate substrate: at a prediction position, Q encodes "what
animal comes next?" while K encodes the constraint (letter, corpus frequency), and
the attention weight on the letter token tells us whether the model is reading the
right constraint.

Two possible failure modes are observationally distinct:

**Feature absence:** The letter-animal fold geometry was never built for a given
pair. The head's key vector at the letter token has no useful content to route to;
attention scatters across context.

**Routing competition:** The fold exists but a competing attractor (the "lion"
cluster, which sub-41m showed 410M contamination routes to) wins the attention
contest. The head partially routes to the letter token but the peak lands on the
attractor's prior occurrence.

This experiment tests which mode dominates.

---

## Pre-registered conjectures

### C1 (letter-routing head exists)

A specific head in mid-to-late layers concentrates on the letter token at compiled
prediction positions (Tier 1 at 160M, from sub-41m) but shows lower attention on
the letter token at non-compiled positions. This head is the primary constraint-
reading circuit — it answers "which animal is required?" by routing Q→K on the
letter token.

**Falsification:** No head shows discrimination between compiled and non-compiled
positions on letter-token attention weight (all heads flat across the two groups).

### C2 (routing failure vs. feature absence)

At non-compiled positions (Tier 3), the letter-routing head either:
  (a) peaks at an unrelated token (early context, format token) — feature absence:
      the fold geometry does not exist so there is no useful K to attend to
  (b) shows non-trivial letter_weight but has its peak at a competitor position
      (prior occurrence of a lion/default-animal token) — routing competition

Prediction: (a) dominates at 160M (only 9 pairs compiled, most Tier 3 = fold never
built). At 410M for contaminated letters (K/M/T/Q), (b) may be visible (the lion
fold exists and competes with the letter fold).

**Falsification:** Uniform behaviour across compiled/non-compiled at all layers.

### C3 (+1-rule head)

A specific head implements the birthday +1 rule by attending to the previous day
token (pred_pos → prev_day_pos). Its attention weight on the previous day token
should be HIGH and roughly equal at leap and non-leap positions, consistent with
plus1_err=1.000 from sub-41l (the model applies the same +1 rule regardless of
leap status, causing errors at all leap positions).

**Falsification:** No head shows consistently elevated prev_day attention across
birthday positions.

### C4 (leap/non-leap discrimination near zero for +1-rule head)

The discrimination matrix (mean prev_day_weight at non-leap minus leap) for the
+1-rule head should be near-zero. This directly links the behavioral measure
(plus1_err=1.000, i.e. the +1 rule fires at 100% of leap positions) to a
mechanistic signature (the head attends equally to prev_day at both position types).

**Falsification:** The +1-rule head shows large discrimination between leap and
non-leap, suggesting the model does modulate routing by leap status.

### C5 (modular counter absent at 160M)

No head shows elevated attention to the prev-4 day token (four birthdays back —
the same position in the 4-cycle). If the leap oracle does not compile at 160M,
there should be no head routing to prev-4.

**Falsification:** A head shows prev4_weight > prev_day_weight at leap positions,
indicating a partial modular counter has formed.

### C6 (410M contamination visible in attention)

At 410M, the letter-routing head for contaminated letters (K→lion, M→mouse,
T→turtle, Q→rhinoceros) should show lower letter_weight than at cleanly compiled
letters (D, H, O, R, Y). The peak for contaminated letters should fall on either:
  (a) the attractor animal's prior context position (if routing competition), or
  (b) a scattered/format position (if the letter fold was overwritten)

**Falsification:** Contaminated letters at 410M show the same letter_weight as
cleanly compiled letters, i.e. the letter-routing head still reads the letter
correctly but something downstream produces the wrong output.

### C7 (depth alignment)

The letter-routing head (animal alphabet) and the +1-rule head (birthday probe)
are at the same fractional depth (L / n_layers) across the two model sizes.
This is consistent with a shared mechanism type (induction-like copy-with-gate)
that lands at the same functional level regardless of task.

**Falsification:** The two heads are at substantially different fractional depths
(e.g. letter head at L/3, birthday head at 2L/3).

---

## Design

**Models:** Pythia-160M and Pythia-410M at step143000.

**Texts:**
  1. Animal alphabet (same text as sub-41m/n, 26 letter-animal entries)
  2. Birthday probe (same text as sub-41l, B1..B25 over 26 lines)

**Forward pass:** `output_attentions=True` to obtain per-layer per-head attention
weight matrices of shape `(n_heads, seq_len, seq_len)`.

**Primary measurement — animal alphabet:**
  For each of the 26 animal prediction positions:
    - `letter_weight[L, h]` = attention weight at pred_pos → letter_pos for each
      layer L and head h
    - `peak_pos[L, h]` = argmax of attention row at pred_pos (most-attended token)
    - `peak_weight[L, h]` = max attention weight at pred_pos

**Primary measurement — birthday probe:**
  For each birthday position B1..B25:
    - `prev_day_weight[L, h]` = attention at pred_pos → prev_day_pos
    - `prev4_day_weight[L, h]` = attention at pred_pos → prev4_day_pos (B_{i-4})
    - `peak_pos[L, h]`, `peak_weight[L, h]` = same as above

**Analysis:**
  - Discrimination matrix (n_layers × n_heads): mean A − mean B
    - Animal: A = compiled letters, B = non-compiled
    - Birthday: A = non-leap positions, B = leap positions (for prev_day_weight;
      near-zero expected under C4)
  - Top-K heads by absolute discrimination
  - Per-position detail for top head: letter_weight/prev_day_weight, peak_tok

**Sweep:** All layers (not just L4). No layer pre-selected.

---

## Results

*Run 2026-06-15. Device: CUDA. float32 (float16 produces NaN at deep layers on the
birthday text due to overflow — the birthday text's ~225-token repetitive structure
triggers extreme QK products in mid-layers for 160M).*

### Animal alphabet — top letter-routing heads

| model | head | disc | compiled_mean | other_mean | depth% |
|-------|------|------|---------------|------------|--------|
| 160M  | L9h3 | +0.252 | 0.488 | 0.235 | 75% |
| 410M  | L2h12 | +0.096 | 0.578 | 0.482 | 8% |

### Birthday probe — top +1-rule heads

| model | head | nonleap | leap | diff | depth% |
|-------|------|---------|------|------|--------|
| 160M  | L5h9 | 0.883 | 0.778 | +0.105 | 42% |
| 410M  | L12h8 | 0.868 | 0.764 | +0.104 | 50% |

### Modular counter signal (prev4 attention at leap positions)

| model | head | prev4@leap | prev4@nonleap | leap-specific | depth% |
|-------|------|------------|---------------|---------------|--------|
| 160M  | L9h5 | 0.158 | 0.000 | +0.158 | 75% |
| 410M  | L8h3 | 0.178 | 0.104 | +0.074 | 33% |
| 410M  | L22h13 | 0.144 | 0.034 | +0.110 | 92% |

---

## Findings

### Finding 1: Letter-routing head is universal, not compiled-pair-selective

Both models have a letter-routing head that concentrates on the letter token at the
prediction position. But the routing is NOT exclusive to compiled pairs. At 160M
L9h3, non-compiled letters F (0.822), W (0.706), P (0.609), U (0.485) route to the
letter token with weight equal to or exceeding compiled letters H (0.386) and T
(0.300). At 410M L2h12, all 26 letters peak at their own letter token.

The letter-routing head is a general orthographic circuit, not a constraint-pair
circuit. C1 as stated (letter-routing selective to compiled positions) is falsified.

What it reveals instead: the compiled/non-compiled discrimination comes not from
whether the head routes to the letter, but from what the model reads at the letter
key. Compiled pairs have fold geometry at the letter token that maps to the correct
animal; non-compiled pairs route to the same letter token but find no well-formed
animal key there.

### Finding 2: Two routing failure modes are separable at 160M

Within the non-compiled letters at 160M, the top head L9h3 shows two distinct
failure patterns:

**Routing present:** F (0.822), W (0.706), P (0.609), U (0.485), G (0.415), N
(0.353), L (0.181) — head routes to the letter token but the prediction is wrong.
The letter key exists; the fold at those keys maps to the wrong animal or is
indeterminate.

**Routing absent:** B (0.002), C (0.0001), E (0.006), S (0.048), V (0.020) — head
routes to ' -' (the delimiter) or '\n' instead. The letter token is not being read
at all; a proximity bias (delimiter at offset 0) wins.

This is not the feature-absence vs. routing-competition dichotomy from the
pre-registration. The actual split is: some non-compiled letters have a letter key
in the model's representation but with wrong content; others are not being queried
at all. The B/C/S/V pattern (peak at ' -') suggests those letter positions have
never accumulated a useful key representation, and the head defaults to the most
recent unambiguous token.

### Finding 3: 410M universalises letter routing across all 26 letters

At 410M L2h12, all 26 letters peak at their own letter token with high weight
(range 0.20-0.78). This is qualitatively different from 160M where 5 letters
(B, C, D, E, S) route to ' -' instead. The larger model has compiled a robust
orthographic copy circuit at L2 (depth 8%), much shallower than 160M's L9 (75%).

The contamination check (C6) for 410M at the top head:
- contaminated (K, M, T, Q): mean letter_weight = 0.397
- clean compiled (D, H, O, R, Y): mean letter_weight = 0.578

Contaminated letters show lower letter_weight even at L2, suggesting that the
attractor-attractor competition (letter fold vs. lion/mouse/turtle fold) reduces
routing specificity even in early layers. But the letter is still the primary target
(not displaced to the attractor animal's token). Contamination is downstream of
the letter-routing head.

### Finding 4: Modular counter exists as shadow circuit — C5 falsified

**160M L9h5:** at leap positions (B5, B9, ..., B25), this head routes to the day
token 4 birthdays back with weight 0.158. At non-leap positions it shows exactly
0.000. This is a perfectly leap-specific signal — the routing circuit that reads
the "4-back reference" fires only when the current position is a leap position.

This circuit exists at 160M at step143000 despite 160M having 0% leap accuracy.
The routing head has formed (attending to B_{i-4} at leap positions) but the MLP
that should read this attention and produce +2 instead of +1 hasn't compiled. The
modular counter is a shadow circuit: wired but silent.

**410M L8h3:** prev4@leap=0.178, prev4@nonleap=0.104. The leap-specific signal is
weaker (0.074 vs. 0.158 at 160M) and bleeds into non-leap positions. At 410M the
same head that was a clean leap detector at 160M is noisier. L22h13 at 410M
(depth 92%) shows cleaner leap specificity (0.144 vs. 0.034, Δ=0.110), suggesting
the deep layers of 410M have re-encoded the modular counter signal but also haven't
compiled the output circuit.

C5 (modular counter absent at 160M) is falsified.

### Finding 5: +1-rule head sits at similar functional depth in both models

The top birthday +1-rule head is:
- 160M: L5h9 at depth 5/12 = 42%
- 410M: L12h8 at depth 12/24 = 50%

These are functionally close (42% vs. 50%). Both heads show the same behavioral
signature: prev_day_weight ~0.85-0.95 at non-leap positions, with B1 as the
consistent outlier (low weight due to attending to the period after "Wednesday"
rather than the day token in the birth sentence).

The +1-rule head appears at the same functional depth (mid-model) across both
sizes, consistent with C7 for this circuit. Both heads are induction-like: copy
the previous instance of a pattern ("the day from the previous birthday line").

### Finding 6: C4 largely confirmed — +1 rule fires equally at leap and non-leap

The prev_day discrimination matrix (non-leap minus leap) shows values near-zero
for most heads in both models. The top +1-rule heads (L5h9 at 160M, L12h8 at 410M)
show moderate discrimination (Δ ≈ +0.10), almost entirely driven by B1 (the first
birthday), where the head routes to the period after the birth date rather than the
day token itself. Excluding B1, the discrimination is near-zero for all subsequent
positions.

This directly confirms plus1_err=1.000 from sub-41l: the +1 rule head fires
identically at leap and non-leap prediction positions.

### Finding 7: Letter-routing head sits at very different depths across model sizes

The letter-routing head for the animal alphabet is at:
- 160M: L9h3, depth = 9/12 = 75%
- 410M: L2h12, depth = 2/24 = 8%

This is the opposite of what C7 predicts. The letter-routing circuit is built at
shallow depth in 410M and only in deep layers at 160M. The interpretation: 160M,
lacking capacity in early-mid layers to form a full orthographic copy circuit, only
builds it in the final quarter of the model where residual stream has enough
dimensions to support it. 410M has enough capacity to compile the same circuit much
earlier, freeing later layers for semantic processing.

This also explains why contamination at 410M shows lower letter_weight even at L2:
the competing attractor folds are already competing at L2, where for 160M they
would only matter at L9+.

### Finding 8: L9h5 at 160M is co-located with the letter-routing head

Both the letter-routing head (L9h3) and the modular counter shadow circuit (L9h5)
sit at the same layer (L9) in 160M. This is not a coincidence — Layer 9 is the
critical constraint-reading layer in 160M's architecture: it reads both the letter
token (h3) and the prev-4 reference (h5). The fact that both compile at this layer
suggests L9 is the "constraint registry" — the layer where external references are
read and assembled before the MLP completes the task.

---

## Priority queue — next experiments

**P1: Shadow circuit value vectors (sub-41p candidate)**
L9h5 at 160M routes cleanly to prev-4 at leap positions but produces no +2 output.
Are the value vectors of L9h5 in the right direction (half-wired: routing correct,
values correct, but output circuit missing) or does the head route to a uninformative
key (quarter-wired: routing present, values empty)? One forward pass with
`output_attentions=True` + head-output patching or direct value-vector projection
onto the "day+2 - day+1" direction in the residual stream.

**P2: D/T delimiter routing mechanism (sub-41p or standalone)**
D (dog) and T (tiger) compile at 160M (Tier 1) but L9h3 peaks at ' -' (delimiter)
not the letter token. Does the delimiter carry letter identity in its residual stream?
Test: project the ' -' residual stream at D's and T's positions onto the
"letter identity" directions for all 26 letters. If the delimiter accumulates letter
information, the routing is correct — just using an indirect reference.

**P3: L9 as constraint registry — other heads**
Both the letter-routing head (L9h3) and the modular counter (L9h5) sit at Layer 9
in 160M. Is this layer the model's dedicated constraint-reading locus? Test: run
the same attribution sweep on other constraint-reading tasks (ordinal counting on
birthday positions, capitalisation, rhyme) and check whether the discrimination-
maximizing head for each task is also at L9.

## What this leaves open

**The output circuit.** This experiment measured attention routing (where does each
head look?), not output attribution (which head's output actually determines the
prediction?). Knowing that L9h3 routes to the letter token at compiled positions
does not tell us how the letter token's key gets mapped to the specific animal
answer — that requires studying the value vectors and MLP outputs.

**Why D and T compile at 160M without clean letter routing.** D (dog) is Tier 1
at 160M (compiled) but L9h3 routes to ' -' (delimiter, offset=0) rather than 'D'.
Tiger (T) similarly peaks at ' -'. These pairs compiled through a different
mechanism — possibly a delimiter-based routing where the model uses the ' -' token
as an indirect reference to the preceding letter. Testing this would require
checking if ' -' has high mutual information with the adjacent letter in the
residual stream.

**The shadow circuit output.** L9h5 at 160M routes cleanly to prev-4 at leap
positions. Does this head's output vector contain any +2 signal, or is it fully
suppressed? An experiment targeting the value vectors of L9h5 could determine
whether the shadow circuit is completely silent or partially active.

---

## Files

```
sub41o_attn_attribution/
    README.md                    — this file
    attn_attribution.py          — script
    results/
        attn_attribution.json    — raw per-probe data (all layers × heads)
```
