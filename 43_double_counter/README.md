# Experiment 43 — Double Counter

## Questions

1. Can models track a counter A when a second counter B is present but unchanging?
2. Do models perform label-conditioned increment (identify which counter to increment) or
   saliency-based digit reading (predict whichever recent digit is most prominent)?
3. Does prompt format (colon/comma vs condensed space-separated) change the answer?

---

## Method

Two counters A and B. Each step announces which counter to increment, followed by the
new joint state. Prediction target: the value of the incremented counter after the
command, probed by ending the prompt at `A:` (or `A` in condensed format).

**Colon format:**
```
A:1, B:1, inc A, A:2, B:1, inc A, A:3, B:1, inc A, A:   →   4
```

**Condensed format (space-separated):**
```
A 1 B 1 inc A A 2 B 1 inc A A 3 B 1 inc A A   →    4
```

Tokenisation is clean in both formats. `inc A` tokenises as `[' inc', ' A']`;
`A:1` as `['A', ':', '1']`; space-separated `A 1` as `['A', ' 1']`. Condensed
format uses roughly half the tokens (19 vs 35 for the basic 3-step prompt).

**Models:** pythia 70M, 160M, 410M, 1B (all step143000).

---

## Part A — A-only baseline

B is static at 1 throughout; only A increments. This tests whether the presence of a
second, unchanging counter degrades single-counter performance.

Script: `baseline_sweep.py`

### Finding 1: static B is costly noise for all models except 1B

Comparing `A_basic` (B static at 1) vs `A_pure` (no B at all):

| model | A_pure | A_basic | cost |
|-------|--------|---------|------|
| 70M | 0.841 | 0.570 | −0.27 |
| 160M | 0.830 | 0.484 | −0.35 |
| 410M | 0.913 | 0.622 | −0.29 |
| 1B | 0.912 | 0.852 | −0.06 |

A second counter that never changes confuses 70M–410M substantially. 1B absorbs the
noise almost cleanly. This rules out a clean label-conditioned lookup strategy for the
smaller models: if they were reading "find A:N, return N+1", a static B:1 would be
irrelevant.

### Finding 2: the gap series is confounded

The gap test varies how many B-increments are inserted between the last `A:N` state and
the final `inc A` probe. The apparent "V-shape" recovery at gap_B2 and gap_B3 is
an artefact.

B starts at 1 and increments each step. When A=3 (target=4):

| prompt | B_end | target | p_correct (70M) |
|--------|-------|--------|-----------------|
| gap_B0 | 1 | 4 | 0.570 |
| gap_B1 | 2 | 4 | 0.381 |
| gap_B2 | 3 | 4 | 0.677 |
| gap_B3 | 4 | 4 | 0.817 |

gap_B2: B_end+1 = 4 = target. The "inc last B" shortcut gives the right answer.
gap_B3: B_end = 4 = target. Copying the last seen digit gives the right answer.
Only gap_B1 (B_end=2, target=4) is unconfounded. The B sequence 1→2→3→4 is itself
a counting sequence that coincidentally tracks the target.

### Finding 3: 70M is saliency-based; 1B is label-conditioned

Control prompts deconfound B_end from target:

| prompt | B_end | target | 70M top predictions | 1B p_correct |
|--------|-------|--------|---------------------|--------------|
| ctrl_overshoot | 5 | 4 | '3':0.365 / '5':0.365 | 0.367 |
| ctrl_undershoot | 4 | 5 | '4':0.637 | 0.526 |
| ctrl_far_below | 4 | 8 | '7':0.613 | 0.563 |

**70M** does not label-condition. On ctrl_overshoot (B_end=5, A_current=3, target=4) it
splits equally between A_current ("3") and B_end ("5") — neither is correct. On
ctrl_far_below (B_end=4, A_current=7, target=8) it strongly predicts A_current ("7"),
not B_end. When B is far from A, saliency favours A (repeatedly seen as "A:7");
when B is close, the model is confused between the two. It does not compute A+1 by
label.

**1B** correctly identifies the target on two of three controls. It genuinely
performs label-conditioned lookup: find the value currently associated with label A,
return A+1. It still weakly predicts A_current ("3") for ctrl_overshoot — when B
overshoots the target, 1B also struggles.

**160M and 410M** are intermediate. 160M: ctrl_undershoot 0.476. 410M: ctrl_undershoot
0.270. Both do better than 70M, worse than 1B. The scaling axis is saliency → label
conditioning, not counter maintenance. None of these models appear to maintain a
register; the distinction is in how they retrieve a value from context.

---

## Part B — Format comparison: colon vs condensed (A+) vs condensed (inc A)

Three formats tested across the same prompts:

- **colon**: `A:1, B:1, inc A, A:2, B:1, ...`  (35 tokens for 3-step basic)
- **cond_A+**: `A 1 B 1 A+ A 2 B 1 A+ ...`  (19 tokens; operator is `['A', '+']`)
- **cond_incA**: `A 1 B 1 inc A A 2 B 1 inc A ...`  (19 tokens; operator is `[' inc', ' A']`)

Script: inline run, results below.

### Finding 4: condensed format effect is model-size dependent and reverses between basic and controls

**Basic task (A increments 1→4, B static):**

| model | colon | cond_A+ | cond_incA |
|-------|-------|---------|-----------|
| 70M | 0.570 | 0.154 | 0.184 |
| 160M | 0.484 | **0.874** | 0.453 |
| 410M | 0.622 | **0.816** | 0.432 |
| 1B | **0.852** | 0.838 | 0.724 |

**ctrl_undershoot (B_end=4, target=5 — label conditioning required):**

| model | colon | cond_A+ | cond_incA |
|-------|-------|---------|-----------|
| 70M | 0.234 | 0.097 | 0.147 |
| 160M | 0.476 | 0.591 | **0.664** |
| 410M | 0.270 | 0.494 | **0.485** |
| 1B | **0.526** | 0.255 | 0.509 |

**ctrl_far_below (B_end=4, target=8 — strong label conditioning required):**

| model | colon | cond_A+ | cond_incA |
|-------|-------|---------|-----------|
| 70M | 0.225 | 0.270 | 0.246 |
| 160M | 0.272 | 0.374 | **0.404** |
| 410M | 0.199 | **0.374** | 0.244 |
| 1B | **0.563** | 0.212 | 0.220 |

70M: both condensed formats are comparably bad. The format has no training footprint
at 70M; the model cannot extract the counting pattern from either condensed variant.

160M and 410M: `A+` wins on the basic task; `inc A` matches or beats it on controls.
The shorter sequence helps both models on the basic task regardless of operator token.
For label conditioning, the operator semantics matter: `inc A` preserves the separation
between operator and label that `A+` fuses.

1B: colon format is best overall. `A+` substantially degrades label conditioning
(ctrl_undershoot 0.526 → 0.255; ctrl_far_below 0.563 → 0.212). `inc A` largely
recovers ctrl_undershoot (0.509) but not ctrl_far_below (0.220).

### Finding 5: the `inc` token is load-bearing for 1B label conditioning

In the `A+` condensed format, the label `A` appears three ways:
as a standalone counter label (`A 3`), as the first token of the increment operator
(`A+`), and after the state update (`A 4`). The `A` token is ambiguous. In the colon
and `inc A` formats, `inc` is a dedicated operator token that precedes the label and
is never used as a label itself — the disambiguation is syntactically unambiguous.

1B's strong label-conditioned performance in colon format depends on having this
unambiguous operator. Replacing `inc A` with `A+` destroys it. Keeping `inc A` while
removing the colon/comma formatting partially preserves it: ctrl_undershoot recovers
to near-colon level (0.509 vs 0.526), but ctrl_far_below does not (0.220 vs 0.563).

The harder the label-conditioning task (larger gap between B_end and target, larger
absolute digit values), the more 1B relies on the full colon format. The `inc` token
alone is insufficient when the digit magnitudes also create distance in embedding space.

---

## Interpretation

**Counter vs history lookup — the wrong dichotomy.**
None of the models appear to maintain an internal counter register. The relevant
axis is how models retrieve a value from context:

| scale | strategy |
|-------|----------|
| 70M | **saliency-based digit reading** — predicts the most prominent recent digit; confused by any second counter |
| 160M–410M | **partial label conditioning** — some sensitivity to the `inc A` label but degrades with gap; no register |
| 1B | **label-conditioned lookup** — reliably finds the A value and increments it; still saliency-influenced when B overshoots |

**Format reveals the mechanism, not just the performance.**
The format comparison exposed what 1B's label conditioning rests on: the `inc` operator
token as an unambiguous pointer to the target label. Remove it (A+) and the lookup
fails. Keep the sequence short but preserve `inc` and the lookup mostly survives.
The colon/comma formatting is scaffolding — not itself load-bearing — but the operator
token is essential.

---

## Part C — Both counters incrementing

Both A and B are live. Each step announces which counter increments, followed by
the updated joint state. Seven prompts covering alternating patterns, asymmetric
loading, carry boundaries, and a live-gap variant where one counter freezes while
the other runs.

Script: `dual_sweep.py`

| prompt | structure | probe | target |
|--------|-----------|-------|--------|
| alt_A | A,B,A,B,A | A after inc A | 4 |
| alt_B | A,B,A,B,B | B after inc B | 4 |
| AA_B_A | A,A,B,A | A after inc A | 4 |
| A_BB_B | B,B,A,B | B after inc B | 4 |
| alt_carry_A | A,B,A,B,A | A: 7→10 | 10 |
| alt_carry_B | B,A,B,A,B | B: 7→10 | 10 |
| live_gap_B3 | A, then B×3, then A | A frozen at 2 | 3 |

### Finding 6: 1B handles strict alternation almost as well as single-counter

| prompt | 70M | 160M | 410M | 1B |
|--------|-----|------|------|----|
| alt_A | 0.663 | 0.669 | 0.405 | **0.852** |
| alt_B | 0.665 | 0.504 | 0.426 | 0.647 |
| AA_B_A | 0.381 | 0.371 | 0.240 | 0.433 |
| A_BB_B | 0.447 | 0.214 | 0.560 | 0.449 |
| alt_carry_A | 0.570 | 0.314 | 0.457 | 0.885 |
| alt_carry_B | 0.427 | 0.153 | 0.780 | 0.883 |
| live_gap_B3 | 0.186 | 0.234 | 0.332 | 0.304 |

For reference: A_basic (single counter, B static) — 70M: 0.570, 160M: 0.484,
410M: 0.622, 1B: 0.852.

1B on alt_A (0.852) matches its single-counter baseline exactly. When the probe
counter was just incremented and the last tokens are `inc A, A:`, the label-conditioned
lookup mechanism operates as cleanly as in the A-only task. The second live counter
does not degrade 1B in this configuration.

**70M on alt_A and alt_B (0.663 / 0.665) is higher than its A_basic (0.570).** The
strictly alternating structure adds regularity that the saliency circuit can exploit:
in `A:3, B:3, inc A, A:`, both counters display "3" and the target is "4" — the
saliency signal is unambiguous. This is an incidental benefit of symmetric counter
values, not an improvement in label conditioning.

### Finding 7: the non-probed counter's last displayed value is a copy attractor

alt_A and alt_B are structurally symmetric — both probe the just-incremented counter
in a strict alternating sequence with the same target (4). Yet 1B and 160M show a
clear A advantage:

- 1B: alt_A 0.852, alt_B 0.647
- 160M: alt_A 0.669, alt_B 0.504
- 70M: alt_A 0.663, alt_B 0.665 (symmetric — no label conditioning)

The asymmetry is caused by the last displayed state before the probe. alt_B ends:

```
..., B:3, inc B, A:3, B:
```

`A:3` is the most recent full state token for the non-probed counter. The model sees
the displayed value `3` immediately before `B:` and "3" (= A_current) becomes a
strong attractor. 160M top-1 for alt_B is `'3':0.305`. The non-probed counter's
current value, sitting in the last state display, bleeds into the prediction for the
probed counter.

alt_A ends `..., A:3, B:3, inc A, A:` — B:3 also displays "3", but since the target
is A+1=4, the "3" from B:3 is less confusing: the model needs to output 4 regardless
of whether it reads A's or B's last value. The copy attractor hurts alt_B more
because it produces a plausible-looking wrong answer (3 instead of 4).

### Finding 8: 410M carry asymmetry — h8 benefits from probing the most recently updated counter

| | 70M | 160M | 410M | 1B |
|--|-----|------|------|----|
| alt_carry_A (A: 7→10) | 0.570 | 0.314 | 0.457 | 0.885 |
| alt_carry_B (B: 7→10) | 0.427 | 0.153 | **0.780** | 0.883 |

410M handles carry_B dramatically better than carry_A (0.780 vs 0.457). 1B is
nearly symmetric (0.885 / 0.883).

alt_carry_A ends: `A:9, B:3, inc A, A:` — the last digit in context before `A:`
is `3` (from `B:3`). h8, which attends to the most recent digit with recency
weighting (exp 42, Finding 8), may attend to `3` (B's value) instead of `9`
(A's value requiring a carry). The correct carry computation needs A:9, but B:3
is more recent.

alt_carry_B ends: `A:3, B:9, inc B, A:3, B:` — the last digit before `B:` is `9`
(from `B:9`), which is exactly the digit that h8 needs to carry from. h8's recency
bias helps: attending to the most recent digit gives the right answer.

1B's label-conditioned mechanism is not fooled by recency — it retrieves by label
regardless of position, so both directions are equally solvable.

### Finding 9: live_gap_B3 separates label identification from increment computation

The live gap prompt — A frozen at 2 while B increments three times, then `inc A`:

```
A:1, B:1, inc A, A:2, B:1, inc B, A:2, B:2, inc B, A:2, B:3, inc B, A:2, B:4, inc A, A:
```
target: "3"

| model | p_correct | top-1 | interpretation |
|-------|-----------|-------|----------------|
| 70M | 0.186 | `'4'`:0.507 | copies B_end (last digit) |
| 160M | 0.234 | 3-way tie | confused |
| 410M | 0.332 | `'2'`:0.514 | predicts A_current |
| 1B | 0.304 | `'2'`:0.587 | predicts A_current |

70M copies B_end ("4") — consistent with saliency-based reading from Part A.

410M and 1B both converge on "2" (= A's current value), not "3" (= A+1). The model
correctly identifies A's value — it is NOT confused about which counter is A — but
it fails to apply the increment. Label identification and increment computation are
separable mechanisms.

In the A_pure and A_basic baselines, the increment fires reliably because A's value
has been transitioning every step. Here A:2 appears four times passively (as the
joint state is updated for B) before `inc A`. The repeated passive display of A:2
reinforces "A is 2" strongly enough to override the `inc A` signal. The model outputs
the current state rather than the post-increment state.

This connects directly to the passive/active framing of exp 42 Part H: passive
appearances of a state (reading A:2 without updating it) can suppress the active
transition when the passive count is high. In the single-counter read/inc experiment,
the same suppression appeared as confidence dilution. Here it appears as outright
failure to increment — the "+1" operation is not applied even when the label is
correctly identified.

---

## Part D — Circuit identity: same circuit multiplexed or separate circuits?

For prompts where double counting works, the question is whether A and B are handled
by the same circuit (multiplexed by label) or by dedicated separate circuits.

The diagnostic prompts are the carry cases, where A and B carry different digit values
(A=9, B=3 for carry_A; A=3, B=9 for carry_B). Attention on A-value vs B-value token
positions directly reveals which counter the dominant head is reading.

Script: `circuit_probe.py` — per-head VO attribution at the producing layer; attention
weights of the dominant head; A/(A+B) attention ratio computed over all digit-value
positions in context.

### Finding 10: h8 at 410M is the same multiplexed circuit for all four prompts

| prompt | dominant head | A/(A+B) attn | rank |
|--------|--------------|-------------|------|
| alt_A_sym (A=B=3) | h8 | 0.710 | 0 ✓ |
| alt_B_sym (A=B=3) | h8 | 0.152 | 0 ✓ |
| alt_carry_A (A=9, B=3) | h8 | 0.672 | 3 |
| alt_carry_B (A=3, B=9) | h8 | 0.175 | 0 ✓ |

h8 is the dominant head in every case and it genuinely switches: ~70% attention to
A-value positions when the last command was `inc A`; ~17% when the last command was
`inc B`. There are no separate heads for A and B at 410M. The same circuit is
multiplexed by reading the label in context.

**The 410M carry asymmetry is not a wrong-label problem — it is residual recency noise.**
For alt_carry_A, A/(A+B)=0.672: h8 is attending to A:9 (correct). But B's last digit
(3) sits at the most recent digit position in the sequence — `B:3, inc A, A:` — and
draws 0.311 residual attention despite the correct label. That 31% of h8's attention
reads "3" and contributes a "+1→4" direction that competes with the carry "9→10"
direction. For alt_carry_B, A's last value (3) appears at position 57 and only draws
0.171 residual attention, so the B:9 carry signal is cleaner.

h8's residual recency bias (documented in exp 42, Finding 8) is not neutralised by
label conditioning — it is reduced but not eliminated in the two-counter setting.

### Finding 11: 1B uses a multiplexed h0 with a carry-specialist h2 for A

| prompt | dominant head | A/(A+B) attn | rank |
|--------|--------------|-------------|------|
| alt_A_sym | h0 | **0.985** | 1 ✓ |
| alt_B_sym | h0 | **0.070** | 1 ✓ |
| alt_carry_A | h2 | **0.972** | 0 ✓ |
| alt_carry_B | h0 | 0.266 | 0 ✓ |

h0 at 1B is a near-perfect multiplexer: 0.985 A-attention when probing A, 0.070 when
probing B. The label conditioning is substantially cleaner than h8 at 410M.

For alt_carry_A, h2 displaces h0 to rank=0 as the primary head. h2 attends to
A-value positions with A/(A+B)=0.972 — essentially pure A-attention, including the
A:8, A:8, A:9, A:9 history. h0 remains second-best (rank=1) and also attends to A.
Two heads cooperate for A-carry.

For alt_carry_B, h0 handles it alone (rank=0) with A/(A+B)=0.266. The elevated A
attention (vs 0.070 in the symmetric case) reflects the recency of `A:3` in the last
state display — the same residual effect as in 410M, but weaker.

**This explains why 1B is carry-symmetric (~0.885 both) while 410M is asymmetric
(0.780 vs 0.457).** 1B recruits h2 as a clean A-carry specialist that suppresses the
recency noise entirely. 410M's single h8 circuit handles both directions but with
more noise on the harder (A-carry) path.

---

## Interpretation

**No internal state — the history window is the state.**

None of the mechanisms found here maintain a counter register. The multiplexed head
(h8 at 410M, h0 at 1B) attends to explicit digit-value tokens written in the prompt
and computes +1 from there. The "state" is not stored inside the model — it is stored
in the context as a sequence of explicit state announcements (`A:3`, `B:2`, etc.).

This is not a limitation — it is the architecture. Transformers have no persistent
state outside the context window. What looks like counting is reliable retrieval from
an explicit state trace, conditioned on a label operator.

The consequence appears directly in live_gap_B3 (Finding 9): 1B reads A=2 correctly
but outputs 2 instead of 3. The `inc A` signal fires against a context reinforcing
"A is 2" across four consecutive passive displays. The increment computation is not
"find A, add 1" — it depends on the transition event (`inc A`) firing in a context
where the counter has been recently active. A counter frozen for multiple steps loses
the transition signal even when the label lookup remains correct.

**Circuit replacement across scales (the S-curve):**

| scale | strategy |
|-------|----------|
| 70M | **saliency-based digit reading** — predicts the most prominent recent digit; confused by any second counter |
| 160M–410M | **partial label conditioning** — some sensitivity to the `inc A` label but degrades with gap; no register |
| 1B | **label-conditioned lookup** — reliably finds the A value and increments it; still saliency-influenced when B overshoots |

**Format reveals the mechanism, not just the performance.**
The format comparison exposed what 1B's label conditioning rests on: the `inc` operator
token as an unambiguous pointer to the target label. Remove it (A+) and the lookup
fails. Keep the sequence short but preserve `inc` and the lookup mostly survives.
The colon/comma formatting is scaffolding — not itself load-bearing — but the operator
token is essential.

**Label identification and increment computation are separable.**
live_gap_B3 shows that 1B can identify which counter is A and read its current value,
but still fail to output A+1 when A has been frozen for multiple passive steps. The
increment operation depends on the counter having been in an active (recently-
transitioning) state. A counter passively displayed many times in a row is harder to
increment than one that has been actively transitioning.

**h8's residual recency bias creates a directional carry asymmetry at 410M.**
h8 is multiplexed by label but not perfectly: the most recently positioned digit
draws residual attention regardless of label. In a two-counter carry, this hurts when
the carry counter was not most recently updated. 1B resolves this by recruiting a
carry-specialist head (h2) with near-zero residual attention on the non-target counter.

---

## Files

```
43_double_counter/
    README.md            — this file
    baseline_sweep.py    — Part A: p_correct across gap variants and controls, all models
    dual_sweep.py        — Part C: both counters incrementing, 7 prompt types
    circuit_probe.py     — Part D: per-head VO attribution + attention patterns (410M, 1B)
    results/
        baseline_sweep.json
        dual_sweep.json
```
