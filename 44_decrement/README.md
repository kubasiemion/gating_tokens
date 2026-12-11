# Experiment 44 — Decrement

## Questions

1. Do Pythia models decrement as well as they increment?
2. Does the NL format ("State is N. Decrementing to N-1.") outperform the colon/implicit format?
3. Where is the borrow boundary (10→9, 20→19) relative to mid-range decrement?
4. What happens at zero — and below it?
5. Is the decrement circuit the same head as the increment circuit, multiplexed by verb?
6. When does the decrement circuit form relative to the increment circuit?

## Plan

### Stage A — Model size × format sweep (this file, stage_a_sweep.py)

Four model sizes (70m, 160m, 410m, 1b) × two formats (NL, colon) × prompt variants:

**NL format** (natural language; format from exp 33):
```
State is 27. Decrementing to 26. State is 26. Decrementing to 25. State is 25. Decrementing to   →  24
```

**Colon/implicit format** (pure decreasing sequence; no direction verb):
```
C:27, C:26, C:25, C:24, C:23, C:   →   22
```

Prompt variants:
- **mid**: no boundary crossing; answer is a plain two-digit decrement
- **cross20**: probe requires 20→19 (tens-digit borrow)
- **cross10**: probe requires 10→9 (two-digit → one-digit; hard borrow)
- **to_zero**: probe target is 0
- **thru_zero**: state is 0; target is −1 (first token `' -'`)

NL increment baseline included for direct comparison.

**Informs:** which models/formats work; whether the decade border is harder or easier; whether zero is a wall.

### Stage B — Circuit localization (stage_b_circuit.py)

Per-head VO attribution and attention pattern analysis at the producing layer, for models and prompts where Stage A shows reliable decrement. Same method as exp 43 Part D.

Key hypothesis: the increment circuit (h8 at 410m, h0 at 1b — see exp 43) is the same head, multiplexed by the "Decrementing" vs "Incrementing" token in context. Alternative: a separate head specialised for decrement.

Diagnostic prompts: asymmetric cases where increment and decrement give different outputs (e.g., state is 10, increment → 11; decrement → 9). If the same head is used, its attention should flip based on the verb.

**Informs:** whether the circuit is shared or separate; residual recency / saliency noise.

### Stage C — Checkpoint sweep (stage_c_checkpoint.py)

Run the best-performing prompt (likely NL mid-range) across Pythia checkpoints (step0, step1, step4, step16, step64, step256, step1000, step4000, step16000, step32000, step64000, step100000, step143000) for 160m, 410m, 1b.

Hypothesis: decrement forms later than increment in training. Increment counting is ubiquitous in pretraining (lists, numbered steps, etc.); decrement is less common.

**Informs:** the training dynamics and relative formation order of increment vs decrement circuits.

---

## Files

```
44_decrement/
    README.md             — this file
    stage_a_sweep.py      — Stage A: four-model × two-format sweep
    stage_b_circuit.py    — Stage B: per-head circuit localization
    stage_c_checkpoint.py — Stage C: checkpoint sweep (float32)
    results/
        stage_a.json
        stage_c.json
```

---

## Findings

### Part A — Stage A sweep results

Script: `stage_a_sweep.py`

#### Finding 1: 70m has no decrement circuit; 160m–1b do, with NL format advantage narrowing at scale

p_correct summary (NL format):

| prompt | target | 70m | 160m | 410m | 1b |
|--------|--------|-----|------|------|----|
| nl_inc_baseline | 7 | 0.54 | 0.79 | 0.99 | 0.96 |
| nl_dec_mid | 24 | 0.01 | 0.50 | 0.97 | 0.90 |
| nl_dec_probe20 | 19 | 0.04 | 0.49 | 0.97 | 0.94 |
| nl_dec_probe10 | 9 | 0.02 | 0.62 | 0.96 | 0.95 |
| nl_dec_to_zero | 0 | 0.08 | 0.86 | 0.95 | 0.87 |
| nl_dec_thru_zero | '-' | 0.003 | 0.10 | 0.30 | 0.47 |

70m: all decrement prompts near chance (0.01–0.08). No producing layer found (prod_L=None
for most). The "Decrementing to" verb is not sufficient to activate a subtraction circuit
at this size.

160m–1b: decrement works. The gap between increment and decrement is moderate at 160m
(0.79 vs 0.50 for mid-range NL) and negligible at 410m (0.99 vs 0.97). 1b is similarly
tight (0.96 inc vs 0.90 dec mid-range).

The loose conjecture — decrement is weaker — holds only weakly and mainly at 160m. By
410m, the model decrement is near-parity with increment.

#### Finding 2: NL format advantage is real at 160m, closes by 1b

| prompt | 160m NL | 160m colon | 1b NL | 1b colon |
|--------|---------|------------|-------|----------|
| mid-range | 0.50 | 0.30 | 0.90 | 0.92 |
| probe10 (→9) | 0.62 | 0.60 | 0.95 | 0.88 |
| to_zero (→0) | 0.86 | 0.14 | 0.87 | 0.62 |

At 160m, the "Decrementing to" verb is load-bearing: colon format (which has no direction
signal — just a decreasing number sequence) is substantially weaker. At 1b, colon catches
up on mid-range and probe10, though NL retains an advantage near zero (0.87 vs 0.62). By
1b the model can infer direction from the number sequence alone; the verb is less critical.

#### Finding 3: decade border is NOT harder — the cross20 context helps

The user's hunch was that starting at the decade border makes decrement harder. The data
is the opposite at 160m:

| prompt | 160m | 410m | 1b |
|--------|------|------|----|
| nl_dec_mid (27→24) | 0.50 | 0.97 | 0.90 |
| nl_dec_cross20 (21→18, 20→19 shown in context) | **0.93** | 0.99 | 0.98 |
| nl_dec_probe20 (answer IS 20→19) | 0.49 | 0.97 | 0.94 |

nl_dec_cross20 is the strongest decrement prompt at 160m (0.93), far above mid-range (0.50).
In this prompt, the 20→19 boundary has already been shown in context — "State is 20.
Decrementing to 19." — and the probe asks for 19→18. The borrow event in context
appears to prime the decrement circuit rather than burden it.

nl_dec_probe20 (the answer itself crosses the boundary, 20→19) is at 0.49 — same as
mid-range. The difficulty is not the decade boundary per se; it is the absence of
a demonstrated borrow in the preceding context.

At 410m and 1b both are near-perfect, so the distinction only matters at 160m.

#### Finding 4: zero is not a wall but a steep slope; negative territory is uncertain

| model | to_zero (→0) | thru_zero (→'-') |
|-------|-------------|-----------------|
| 70m | 0.08 | 0.003 |
| 160m | 0.86 | 0.10 |
| 410m | 0.95 | 0.30 |
| 1b | 0.87 | 0.47 |

Approaching zero is handled well by 410m and 1b (0.95, 0.87). The model knows
"decrement from 1 gives 0." But crossing zero into negative territory is much harder:
1b produces ' -' (the first token of -1) only 47% of the time, with 33% for ' 0' (stuck
at zero) and 6% for ' 1' (bounce back up). 410m is split roughly 30% ' -', 42% ' 0'.

Negative territory is not categorically blocked — the correct first token does appear —
but the model is uncertain between "keep decrementing" and "stay at zero." The zero floor
is a strong attractor.

#### Finding 5: decrement forms deeper in the network than increment (410m)

prod_L (first layer where target enters top-3):

| prompt | 70m | 160m | 410m | 1b |
|--------|-----|------|------|----|
| nl_inc_baseline | 4 | 8 | 10 | 7 |
| nl_dec_mid | None | 8 | **18** | 11 |
| nl_dec_probe10 | None | 10 | **16** | 10 |
| nl_dec_to_zero | 3 | 8 | **16** | 6 |
| colon_dec_mid | None | 10 | **18** | 7 |

At 410m, decrement produces the answer at layer 16–18 (of 24), vs increment at layer 10.
The decrement computation requires 6–8 additional layers at 410m — a substantial depth gap.

At 1b (16 layers) the gap is smaller: decrement at 7–13, increment at 7. Some decrement
prompts resolve as early as increment; others need more depth.

This suggests the decrement circuit is not a trivial extension of the increment circuit —
it likely involves additional computation or routing steps, at least at 410m.

---

### Part B — Circuit localization

Script: `stage_b_circuit.py`

Method: per-head VO attribution at the producing layer (from Stage A), plus attention
pattern of the dominant head. Two probe layers per prompt: the INCREMENT producing layer
(L10 at 410m, L7 at 1b) and the DECREMENT producing layer. This exposes what the known
increment head is doing for decrement, and what new heads activate at the deeper layer.

**Note:** 410m L16/L18 produces NaN attention weights due to float16 overflow in eager
attention at those depths. Head ranks (VO attribution, computed in float32) are valid;
attention patterns at those layers are not. Results below focus on 1b which is clean.

#### Finding 6: h0 at 1b is active for decrement at the INCREMENT producing layer, but insufficient

At 1b, h0 is the increment head (exp 43: h0 at rank=1 for inc, A/(A+B)≈0.985). For
decrement at L7 (inc's producing layer):

| prompt | h0 rank @ L7 | h0 PT attn | h0 SV attn | notes |
|--------|-------------|------------|------------|-------|
| nl_inc_baseline | 1 | 0.807 | 0.099 | increment works cleanly |
| nl_dec_mid | 31 | 0.859 | 0.025 | same head, higher rank = weaker |
| nl_dec_probe10 | 9 | 0.889 | 0.033 | |

h0's attention pattern is nearly identical for inc and dec: it reads the PREVIOUS TARGET
positions (PT — numbers after "Incrementing/Decrementing to" in the middle of the
sequence). At L7, h0 is attending to the right positions but not yet computing ±1
correctly for decrement — its VO contribution gives rank=31 instead of rank≤3.

The verb token (' Decre' vs ' Incre') draws essentially zero attention from h0 (VB≈0.002
for both). h0 does not read the direction from the verb; it only reads the number.
Direction disambiguation must happen elsewhere.

#### Finding 7: at 1b, decrement uses an additional state-value specialist (h4) at L10

For nl_dec_probe10 at L10 (the decrement producing layer), h4 is dominant:

| head | rank | SV attn | PT attn | VB attn | note |
|------|------|---------|---------|---------|------|
| h4 | 0 | **0.940** | 0.059 | 0.000 | reads current state (pos22: 0.917) |
| h0 | 4 | — | — | — | still present but secondary |

h4 attends almost exclusively to pos22 (the most recent "State is N" value, 0.917).
This is the exact mirror of h2 in exp 43 (the A-carry specialist, A/(A+B)=0.972): a
specialist head that reads one specific position with high precision.

At L7, h0 reads previous targets (PT); at L10, h4 reads the current state value (SV).
Both positions encode the same number in this prompt (pos18 = ' to 10', pos22 = ' is 10'),
but from different syntactic roles. The two-stage process: h0 retrieves the pre-decrement
value from the "previous target" slot; h4 retrieves it from the "current state" slot.
Together they bring the answer to rank=0.

#### Finding 8: dec_to_zero at 1b is resolved by a verb-attending head at L6

For nl_dec_to_zero at L6 (the producing layer), h3 is dominant:

| head | rank | SV attn | PT attn | VB attn | note |
|------|------|---------|---------|---------|------|
| h3 | 1 | 0.001 | 0.000 | **0.951** | reads verb tokens pos25-26 (0.948) |

h3 attends almost entirely to the final verb subtoken ('ment'/'ing', pos25-26 = 0.867+0.081).
It reads the direction verb, not the number. This is the opposite of h0's behaviour.

This resolves earlier (L6 vs L11) because "State is 1. Decrementing to" → "0" may be
learned as a direct association in training data (countdowns ending at zero). The model
fires on the verb pattern "Decrementing to [small number sequence ending at 1]" and
outputs '0' without computing arithmetic. The verb-attending head provides a shortcut
that the number-attending heads (h0, h4) would reach later by arithmetic.

#### Finding 9: 410m deep layers — self-attending readout head + distributed integration (float32)

Re-running 410m Stage B in float32 resolves the NaN:

**nl_dec_mid @ L18:**
- h9:rank=7 (dominant), h0/h1/h2:rank=10
- h9 attends pos27 = 0.988 (the pred_pos, ' to', itself)
- SV≈0, PT≈0, VB≈0 — h9 reads nothing from the sequence

**nl_dec_probe10 @ L16:**
- h0/h1/h2/h3:rank=3 (four-way tie)
- h0 attends pos0 ('State') = 0.562, then SV=0.195, PT=0.136 (spread)

**nl_dec_to_zero @ L16:**
- h0/h1/h2/h3:rank=3 (four-way tie)
- h0: SV=0.282, PT=0.226, VB=0.201 — fully distributed, no dominant position

The dominant head at 410m's decrement producing layer (h9 for dec_mid) attends
almost entirely to position 27 (its own position, the pred_pos). This is a
**self-attending readout head**: by L16–18, earlier layers have already assembled
the correct answer in the residual stream at pred_pos; h9 reads that accumulated
representation and projects it toward the output token. No number retrieval at
that depth — only finalisation.

At shallower depth (L10), h8 is still doing number retrieval (PT=0.517, SV=0.288)
but at rank=769 — insufficient. Between L10 and L18, a distributed set of heads
(h0–h3) integrates the direction signal with the retrieved value. h8 is NOT in the
top-4 at L16/L18; the increment circuit hands off to a different set of heads.

By contrast, 1b's h3 at L11 also self-attends (pos27=0.817 in float16 run), same
readout pattern at a shallower depth.

#### Summary: how the decrement circuit differs from increment

| property | increment (exp 43) | decrement |
|----------|--------------------|-----------|
| primary head (410m) | h8 (single dominant) | h8 at shallow + ≥4 heads at deep |
| primary head (1b) | h0 (single dominant) | h0 + h4 at L10 |
| reading position | prev_target (PT) | PT (h0) and SV (h4) |
| verb attention | ~0 (direction not read by head) | ~0 for h0/h4; 0.95 for to_zero h3 |
| producing layer (410m) | L10 | L16–18 (+6–8 layers) |
| producing layer (1b) | L7 | L6–11 (variable) |

The decrement circuit is not a simple sign-flip of the increment circuit. h0 (1b) is
shared, but additional heads are recruited. For the special case of decrement-to-zero,
a separate verb-reading head (h3) provides an early shortcut.

---

### Part C — Checkpoint sweep

Script: `stage_c_checkpoint.py` (float32). 160m: 13 checkpoints. 410m: 20 checkpoints.
1b: only step143000 available, skipped.

#### Finding 10: increment leads decrement by ~4× training steps at 410m

| step | 410m inc | 410m dec_mid | 410m dec_zero |
|------|----------|-------------|--------------|
| 1000 | 0.100 | 0.022 | 0.013 |
| 4000 | **0.835** | 0.039 | 0.153 |
| 8000 | 0.820 | 0.124 | 0.340 |
| 16000 | 0.936 | **0.751** | 0.598 |
| 32000 | 0.947 | 0.844 | 0.756 |
| 143000 | 0.985 | 0.975 | 0.954 |

Increment is functional (p>0.8) by step4000; decrement at mid-range doesn't reach that
level until step16000 — 4× later. The lag is not a gradual gap but a sharp transition:
dec_mid goes from 0.04 at step4000 to 0.75 at step16000 in one doubling of steps.

The jump looks like a phase transition: a new circuit clicks in between step8000 and
step16000 at 410m, rather than the capability growing smoothly.

#### Finding 11: dec_to_zero forms before dec_mid at 160m; they track together at 410m

| step | 160m inc | 160m dec_mid | 160m dec_zero |
|------|----------|-------------|--------------|
| 4000 | 0.687 | 0.034 | 0.068 |
| 8000 | 0.916 | 0.065 | 0.187 |
| 16000 | 0.940 | 0.169 | 0.362 |
| 32000 | 0.932 | **0.060** | **0.535** |
| 143000 | 0.818 | 0.528 | 0.875 |

At 160m, dec_to_zero consistently leads dec_mid throughout training. At step32000,
dec_mid *regresses* (0.169→0.060) while dec_to_zero *continues rising* (0.362→0.535).
The two prompts are diverging: whatever circuit handles "1→0" is strengthening while
the general arithmetic circuit is disrupted.

This is consistent with Finding 8: dec_to_zero uses a verb-reading shortcut (h3, VB≈0.95)
that fires on "Decrementing to [1]" as a learned pattern, while dec_mid requires genuine
arithmetic (h0 + h4). The zero shortcut is learned earlier because countdowns ending at
zero appear more frequently in training data.

At 410m, both prompts track together (step4000: dec_mid=0.04, dec_zero=0.15; step16000:
dec_mid=0.75, dec_zero=0.60). The 410m model apparently learns the arithmetic decrement
robustly enough that the zero-shortcut advantage disappears.

#### Finding 12: 160m shows a training instability — dec_mid regresses at step32000

The dec_mid regression (0.169→0.060) at 160m step32000 is notable. At the same step,
inc also dips slightly (0.940→0.932) and dec_to_zero rises sharply (0.362→0.535). The
pattern suggests a representation shift: the model is reorganising the way it handles
the NL counting format, temporarily trading general arithmetic for specialised patterns.

By step143000, both recover: inc=0.818, dec_mid=0.528, dec_to_zero=0.875. The final
state is functional but inc has regressed from its step16000 peak (0.940). This implies
the 160m model is not converged — the inc/dec circuits are still competing for
representation at the final checkpoint.

At 410m, a smaller dip occurs at step64000: dec_mid drops from 0.844 (step32000) to
0.792 before recovering to 0.975 at step143000. Same qualitative pattern, smaller
amplitude.

#### Summary: formation order and dynamics

| stage | 410m | 160m |
|-------|------|------|
| increment emerges (p>0.1) | ~step1000 | ~step1000 |
| increment peaks (p>0.8) | step4000 | step8000 |
| decrement emerges (p>0.1) | ~step8000 | ~step16000 |
| decrement peaks (p>0.8) | step32000 | step143000 (not yet) |
| lag (inc → dec peak) | ~3–4× steps | >>4× steps |

The increment circuit forms first and provides the substrate: the number-retrieval
mechanism (h8/h0) is already reading the right positions before decrement learns to use
it. Decrement formation requires either the same circuit to acquire a sign-flip (likely
via the distributed deep-layer heads), or a separate circuit to be learned from scratch.
The verb-reading shortcut for zero is learned earlier than general arithmetic, suggesting
it exploits a different statistical regularity (countdown patterns) than true arithmetic
decrement.

---

### Part D — Theoretical context

Paper: Nguyen & Reddy (2024), *Differential Learning Kinetics Govern the Transition from
Memorization to Generalization During In-Context Learning* (arXiv:2412.00104).
File: `emergent_ontology/papers/nguyen_reddy_2024_memorization_generalization_kinetics.md`

N&R study a one-layer transformer trained on a synthetic ICL task and show that the
transition from memorization (in-weights learning, IWL) to in-context generalization (ICL)
is governed by the **relative learning rates of largely independent sub-circuits**, not
by capacity. The core mechanism: once one circuit explains enough of the loss, gradient
pressure on competing circuits decreases via an "explained away" dynamic (eq. 7 in the
paper: `dw/dt = c1/N (eβ - c2w)`, where c1 = MLP error rate — c1→0 as the MLP
memorizes, slowing ICL acquisition). N&R also predict sharp, abrupt acquisition (long
plateau then sudden jump) due to exponential dependence of tICL on initial parameters β0.

#### Finding 13: three N&R predictions map onto Stage C data

**1. Abrupt phase transition.** N&R derive that acquisition time tICL is exponentially
sensitive to initial parameters (tICL ≈ N√(2π) e^{-β0}), producing a sharp jump rather
than gradual improvement. Stage C Finding 10 shows exactly this: dec_mid at 410m goes
p=0.04 (step4000) → p=0.75 (step16000) in one step-doubling. This is the model sitting
near the transition threshold — a slightly more favorable initialization would have tipped
it at step8000; this one tips at step16000.

**2. Competition via "loss explained away."** N&R's key dynamic: when sub-circuit A
explains a portion of the loss, the gradient signal driving sub-circuit B is reduced in
proportion (c1 decreases). The analogy in Stage C: the verb-reading shortcut (h3,
VB≈0.95, Finding 8) is the "fast IWL circuit" — it memorizes "Decrementing to [1] → 0"
as a pattern. The general arithmetic decrement (h0+h4) is the "slow ICL-equivalent
circuit." At 160m step32000, dec_to_zero rises (0.362→0.535) while dec_mid falls
(0.169→0.060): the shortcut is explaining the small-number decrement loss, removing
gradient signal from the arithmetic circuit. This is the N&R "explained away" competition
in circuit form.

By step143000 dec_mid partially recovers (0.528), because the shortcut does not explain
the mid-range loss (dec_mid at 27→24 is not covered by a "Decrementing to [1]" pattern),
so arithmetic accumulates gradient signal where the shortcut has no coverage.

**3. Long-tailed kinetics and the inc→dec lag.** N&R predict that tICL has a
long-tailed distribution driven by random initialization of β0. In our setting the
analog is pretraining data frequency: increment sequences (numbered lists, steps,
counts) are more frequent in text than decrement sequences. Higher data frequency → 
higher effective gradient signal → lower effective β0 threshold → increment tips first.
The 4× step lag at 410m (inc peaks step4000, dec peaks step16000) is consistent with
this: the increment circuit reaches tICL first simply because it sees more signal per
step, not because decrement is harder in principle.

#### Finding 14: the 160m final-checkpoint instability as N&R transience

N&R Section 3.7 explains ICL transience: after a generalization circuit (ICL) forms,
slow ongoing memorization + L2 regularization on the attention head erodes it. The
Pythia training schedule uses weight decay throughout. At 160m final checkpoint (step143000):
inc=0.818 vs its peak 0.940; dec_mid=0.528 vs monotonic expectation. The arithmetic
circuits are being eroded even as training continues, because (a) the shortcut circuits
explain growing fractions of the relevant loss, and (b) weight decay applies globally.

N&R's quantitative prediction: IWL loss and ICL loss satisfy LIWL ≈ −½ log(LICL) after
ICL acquisition, converging as the arithmetic circuit is regularized away. We do not have
per-circuit loss decomposition to test this quantitatively, but the qualitative trajectory
— general arithmetic regresses while specialized shortcuts hold — matches the transience
mechanism.

This also explains why 410m is more stable: at larger size, each sub-circuit is
proportionally more redundant; weight decay has less impact on any single circuit's
functional contribution. The 160m model sits near the regime where individual circuits
are load-bearing, making it more susceptible to the transience instability.
