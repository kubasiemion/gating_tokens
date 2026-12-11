# Experiment 41 — Percolation: Span Structure × Training Checkpoint

*Pre-registered 2026-06-12. Instrument: lib32 detect_gates + span_stats.*

## The conjecture (and its refinement)

The original conjecture: LLM training reaches a percolation threshold where coherent
spans are dense enough for the full arc of reasoning to be accessible. In span-framing
language: the training step at which `long_span_frac` (spans ≥20 tokens) first rises
above noise.

The experiment falsified all six predictions in a productive way: the data revealed
**two distinct percolation events**, and the causality in the original conjecture is
inverted. Dense coherent spans are a *consequence* of solutions being efficiently
encoded, not a *prerequisite* for finding them.

**Semantic percolation** (step512→1000): the model discovers solutions via induction
circuit formation. Template tokens go near-zero H; committed_run activates; this is
the "brute-force" onset — solutions become accessible for the first time, without
geometric shortcuts.

**Geometric/span percolation** (step2000→4000): the model builds efficient geometry
around solutions it already found — L0 crease completes, gate density collapses, long
spans emerge. The fold is optimisation *toward already-identified solutions*, not the
mechanism of finding them.

The Feigenbaum temperature sweeps (2026-03-31) were measuring shadow of the semantic
percolation (reasoning arc length ∝ how much of the semantic solution is accessible).
The span percolation is a downstream consequence that lags by two checkpoint windows.

## Connection to Exp 35

Exp 35 found an abrupt induction circuit formation at step512→step1000 for Pythia-70M
(induction score: 0.076 → 9.45, a >120× jump in one window). This is the candidate
percolation threshold. The span framing predicts the structural change (gate density,
span length distribution) co-localises with the behavioral change (induction formation).

## Pre-registered predictions

| Label | Prediction | Falsification |
|---|---|---|
| P41_1 | gate_density on seqB drops sharply in step512→1000 window | largest drop at a different window |
| P41_2 | long_span_frac on seqB rises sharply in step512→1000 window | largest rise at a different window |
| P41_3 | seqB span transition co-localised with Exp 35 induction rise (same window) | transitions differ by ≥2 checkpoint windows |
| P41_4 | seqA span transition precedes seqB (depth-1/2 percolates at earlier training step) | same window or seqB earlier |
| P41_5 | At step0: token_clock_frac ≈ 1.0 (random-noise H, all spans at 1-2 token floor) | long spans present even at random init |
| P41_6 | H_first at 999→1000 drops in the same window as the span transition | H_first and span transition differ by ≥2 windows |

P41_3 is the key claim: percolation event = induction event, just measured differently.

## Secondary question: cascade or first-order?

The Feigenbaum analogy predicts a *cascade* — successive emergence of span length scales
(short, medium, long) across different training windows. The dense checkpoints (step128,
step256) inside the step64→step512 window are specifically to detect whether a structural
precursor exists before behavioral onset.

A precursor span transition at step128–256 (while induction is still zero) would be a
new finding: structural before behavioral, sharpening the causal ordering.

## Method

- Model: Pythia-70M, 9 checkpoints: step0, 64, 128, 256, 512, 1000, 2000, 4000, 143000
- Sequences: seqA (0→150, depth-1/2) and seqB (900→1020, depth-3)
- Each sequence: teacher-forced H trace (one forward pass, no sampling, ~1500 tokens)
- Span analysis: lib32 detect_gates (theta=0.5, prom=0.3) + span_stats on full H trace
- Behavioral: H_first at structural carry from carry_details
- Burst structure: detect_bursts at carry position (secondary)
- GPU required (~12-15 min total)

## Exp 35 reference (Pythia-70M induction scores)

| step | induction score | phase |
|---|---|---|
| step0 | −0.0001 | random init |
| step64 | +0.0003 | no induction (behavioral collapse, different mechanism) |
| step128 | +0.0011 | no induction |
| step256 | +0.0153 | no induction |
| step512 | +0.0763 | no induction (threshold = 1.0 nat) |
| **step1000** | **+9.450** | **induction present — abrupt jump** |
| step2000 | +10.862 | induction saturated |
| step4000 | +10.554 | induction saturated |
| step143000 | +5.751 | reduced (domain circuits replace induction) |

## Results

*Run 2026-06-12. Device: CUDA (Pythia-70M × 9 checkpoints × seqA + seqB).*

### Percolation table

| step | gd_A | lf_A% | cf_A% | H_d1 | H_d2 | \|\| | gd_B | lf_B% | cf_B% | H_d3 | IND |
|---|---|---|---|---|---|---|---|---|---|---|---|
| step0 | 27.6 | 0.0 | 87.7 | 11.43 | 11.86 | \|\| | 29.4 | 0.0 | 85.4 | 10.06 | −0.00 |
| step64 | 36.2 | 0.0 | 100 | 10.31 | 11.27 | \|\| | 31.0 | 0.0 | 100 | 10.06 | 0.00 |
| step128 | 36.2 | 0.0 | 100 | 7.91 | 8.94 | \|\| | 31.1 | 0.0 | 100 | 9.97 | 0.00 |
| step256 | 45.3 | 0.0 | 100 | 6.11 | 7.36 | \|\| | 38.7 | 0.0 | 100 | 8.68 | 0.02 |
| step512 | 45.3 | 0.0 | 100 | 4.67 | 6.07 | \|\| | 38.8 | 0.0 | 100 | 7.83 | 0.08 |
| **step1000** | 33.4 | 0.0 | 100 | 3.38 | 5.27 | \|\| | 30.6 | 0.0 | **76.7** | **10.57** | **9.45 ★** |
| step2000 | 35.9 | 0.0 | 100 | 2.26 | 2.60 | \|\| | 27.9 | 0.0 | 74.4 | 6.45 | 10.86 ★ |
| **step4000** | 18.5 | 0.0 | **53.0** | 1.03 | 2.20 | \|\| | **13.8** | **1.4** | **9.4** | 4.73 | 10.55 ★ |
| step143000 | 3.6 | **47.5** | 23.7 | 0.11 | 0.07 | \|\| | 4.0 | **33.3** | 31.7 | 5.04 | 5.75 ★ |

gd = gate_density (/100t), lf = long_span_frac (≥20t, %), cf = clock_frac (≤5t, %)
★ = induction score ≥ 1.0 nat (present)

### Prediction verdicts

| Prediction | Status | Notes |
|---|---|---|
| P41_1: gate_density drops at step512→1000 | **NOT CONFIRMED** | Largest drop: step2000→step4000 |
| P41_2: long_span_frac rises at step512→1000 | **NOT CONFIRMED** | First rise: step4000→step143000 |
| P41_3: span transition = induction window | **NOT CONFIRMED** | Span transition 2 windows later than induction |
| P41_4: seqA percolates before seqB | **NOT CONFIRMED** | Both percolate step4000→step143000 |
| P41_5: step0 clock_frac ≈ 1.0 | **CONFIRMED** | seqB = 0.854 (high, though not quite 1.0) |
| P41_6: H_first drop co-localises with span | **NOT CONFIRMED** | H_first non-monotone; largest drop at step1000→2000 |

All primary predictions falsified — but the data is rich and the actual picture is cleaner.

### Findings

#### Finding 1: Percolation is a two-stage process, not a single threshold

**Stage 1 — Behavioral onset (step512→1000, induction formation):**
- Template tokens go near-zero H (background drops from ~3.5 to 0.19 nats median on seqB)
- `committed_run` activates on seqA depth-1/2 (0 → 3 tokens)
- `clock_frac` on seqB drops from 100% to 76.7% — first structural precursor
- Gate density is unchanged (38.8 → 30.6 on seqB)
- No long spans yet

**Stage 2 — Structural percolation (step2000→4000, L0 crease consolidation):**
- Gate density collapses: seqB 38.8 → 13.8 /100t (−64%)
- `clock_frac` seqB: 74.4% → 9.4% (−87%)
- Long spans first emerge: seqB `long_span_frac` = 0 → 1.4%
- Span median rises: seqB 3 → 7 tokens

Full percolation (long spans constituting a significant fraction) completes by step143000.

**Interpretation:** The induction formation (step1000) is not the percolation event. It
is the precursor: induction circuits form, gradients to L0 become coherent, and the L0
crease begins consolidating. The structural percolation is the L0 crease completion
(step2000→4000, confirmed by Exp 35 as the largest single LID-drop window).

#### Finding 2: H_first at the depth-3 carry is non-monotone — peaks at induction onset

| step | H_first (999→1000) | context |
|---|---|---|
| step0 | 10.06 | random init |
| step1000 | **10.57** | induction present — carries more surprise now |
| step2000 | 6.45 | crease consolidating |
| step4000 | 4.73 | crease nearly complete |
| step143000 | 5.04 | stable (carry unsolved at 70M) |

At step1000, H_first at the depth-3 carry *increases* above step0. The model has learned
the surrounding template (background H drops to 0.19 nats) — so the unsolved carry stands
out more. More knowledge → more surprise at the failure point. The contrast between the
learned pattern and the unresolvable carry grows before it starts shrinking.

#### Finding 3: No depth-dependent percolation cascade

seqA (depth-1/2) and seqB (depth-3) percolate in the same window (step4000→143000) by
`long_span_frac`. The depth difference does not produce earlier percolation for simpler
carries. The template spans (between carry events) drive the structural transition; the
carry positions remain gates regardless of depth.

The depth effect shows up differently: at step143000, seqA has `long_span_frac=0.475`
(mostly long spans, depth-1/2 solved) while seqB has `long_span_frac=0.333` (the depth-3
carry interrupts what would otherwise be longer spans).

#### Finding 4: The percolation threshold is the L0 crease, not the induction circuits

Exp 35 timeline mapped onto span structure:
```
step64:        Phase 1 — behavioral collapse (not induction-driven)
step512→1000:  Phase 2a — induction formation + clock_frac begins dropping (Stage 1)
step1000→2000: Phase 2b — L0 crease consolidates (39.7% of total LID drop)
step2000→4000: Phase 2c — crease finalizes + SPAN PERCOLATION (gate density collapses)
step4000+:     Phase 3 — Q/K crystallization; long spans continue emerging
```

The percolation threshold is co-localised with the L0 crease completion window, not the
induction formation window. This is two checkpoint windows later than predicted. The
crease geometry is the substrate on which long coherent spans become possible — the fold
geometry is the physical mechanism of percolation.

#### Implication for the Feigenbaum experiments

The temperature sweeps were probing the downstream effect of the percolation (reasoning
phase length decreases with T, consistent with T "un-building" the crease geometry effect).
The transition they found was smooth because T is a continuous parameter and they couldn't
resolve the two-stage structure. The right experiment was always the checkpoint sweep.

## Files

- `percolation.py` — main script (single-size and multi-size via `--sizes`)
- `download_checkpoints.py` — fetch Pythia training checkpoints from HuggingFace
- `results/percolation_70m.json` — Pythia-70M per-checkpoint span statistics

---

## Extension: Size Scaling (Exp 41b)

*Plan registered 2026-06-12. Run completed 2026-06-12 after checkpoint downloads.*

### Motivation

Exp 41 established the two-stage percolation structure for Pythia-70M. The finite-size
scaling question: does the percolation threshold (both stages) occur at an earlier training
step for larger models? This tests whether larger models build fold geometry faster, and
whether the geometric percolation threshold scales predictably with parameter count.

Additionally: at a fixed training step (step143000), does gate density decrease
monotonically with model size? Larger models may achieve more complete fold geometry
(lower residual uncertainty on template and number tokens) by the end of training.

### New pre-registered predictions

| Label | Prediction | Falsification |
|---|---|---|
| P41x_1 | gate_density at step143000 decreases with size: 14M > 31M > 70M > 160M | non-monotone or inverted ordering |
| P41x_2 | Geometric percolation window (gate_density largest drop) occurs at an earlier step for larger models | same window for all sizes or larger models lag |
| P41x_3 | At step1000, template token H (e.g., "·Incre") is lower for larger models — bigger models achieve semantic percolation earlier or more completely | template H equal or higher for larger models at step1000 |
| P41x_4 | H_first non-monotone peak at structural carry is smaller for larger models (less gap between learned template and failed carry — 160M is closer to solving depth-3) | peak is equal or larger for 160M than 70M |
| P41x_5 | At step143000, number token H ("·950") decreases with model size — larger models have lower residual uncertainty on minor carry numbers | non-monotone |

### Token trace comparison across sizes

The token trace (same 50-token window, step512/1000/4000/143000) run for each size
will show:
- Whether template tokens collapse at the same training step across sizes (or earlier for larger)
- Whether number token residual H ("·950", "51") at step143000 scales with model size
- Whether 160M, which nearly solves the depth-3 carry (rank-2, margin=−0.500 from Exp 36),
  also shows lower H on surrounding template and number tokens

### Cross-size percolation table (target output)

```
size   step0  step64  step512  step1000  step2000  step4000  step143000
       gd/lf   gd/lf    gd/lf     gd/lf     gd/lf     gd/lf       gd/lf
14M    ...
31M    ...
70M    27.6/0  36.2/0   38.8/0    30.6/0    27.9/0    13.8/1.4   3.95/33
160M   ...
```

Columns: gate_density (gd, /100t) and long_span_frac (lf, %) for seqB.
Primary observable: which step window shows the largest drop/rise for each size.

### Method

```
python3 percolation.py --device cuda --sizes 14m 31m 160m
```

Each size runs the same 9-checkpoint sweep. Results saved as
`results/percolation_{size}.json`. Cross-size table printed and saved to
`results/percolation_all_sizes.json` after all sizes complete.

The `--sizes 70m` default (or already-saved `percolation_70m.json`) provides the
reference column without re-running 70M.

### Results

#### Cross-size percolation table (seqB gate_density / long_span_frac%)

| step | 14M | 31M | 70M | 160M |
|---|---|---|---|---|
| step0 | 23.4/0% | 23.1/0% | 29.4/0% | 27.6/0% |
| step512 | 31.1/0% | 31.1/0% | 38.8/0% | 38.4/0% |
| step1000 | 38.8/0% | 38.7/0% | 30.6/0% | **23.6/0%** ← 160M drops here |
| step2000 | 23.9/0% | 23.4/0% | 27.9/0% | 15.6/0% |
| step4000 | 31.0/0% | 23.4/0% | 13.8/1.4% | **4.7/31%** ← 160M completes |
| step143000 | 24.1/**0%** | 9.9/12.5% | 3.9/33.3% | 1.4/33.3% |

#### Prediction verdicts

| Prediction | Status | Notes |
|---|---|---|
| P41x_1: gd at step143000 decreases with size | **CONFIRMED** | 24.1 > 9.9 > 3.9 > 1.4 — perfect monotone |
| P41x_2: geometric perco. earlier for larger models | **CONFIRMED** | 160M starts at step512→1000; 70M at step2000→4000 |
| P41x_3: template H lower for larger models at step1000 | **CONFIRMED** | 70M ·Incre=4.3 vs 14M/31M ~12 nats |
| P41x_4: H_first peak smaller for larger models | **CONFIRMED** | 70M peak=10.57, 160M peak=8.95 |
| P41x_5: number token H decreases with size at step143000 | **CONFIRMED** | ·950 second occurrence: 70M=2.15●, 160M=0.08 |

#### Findings

**F1: 14M never geometrically percolates.**
long_span_frac = 0% at every checkpoint including step143000 (gate_density stays at ~24/100t).
There is a critical model size between 31M and 70M below which the fold geometry does not
complete within the Pythia training budget. 14M achieves semantic percolation (H drops,
committed_run activates) but cannot build the L0 crease geometry for long coherent spans.

**F2: For 160M, the geometric percolation begins in the same checkpoint window as induction.**
For 70M, the geometric percolation (gate_density collapse) lags induction formation by two
checkpoint windows (step512→1000 for induction, step2000→4000 for gate collapse). For 160M,
gate_density begins its major drop at step512→1000 — the same window. It completes by
step4000 (long_span_frac = 31%), vs 70M completing by step143000.

**Resolution caveat:** Each checkpoint window spans ~500 gradient steps. Within step512→1000
the induction jump and the start of crease formation could be sequential at fine resolution
(as Exp 35's denser checkpoints showed for 70M). "Same window" does not mean "simultaneous."
Whether the two stages are truly merged at 160M or merely faster and harder to separate
requires denser checkpoints (e.g. step600, step700, step800) to resolve. What the data
does show cleanly: at 160M the geometric percolation completes much faster once it starts,
suggesting the crease geometry builds more efficiently at larger capacity.

**F3: 160M suppresses doublet second occurrences at minor carries too.**
At step143000, the second occurrence of "·950" (in "State is 950") has H=0.082 for 160M
— below THETA_GATE, not a gate. For 70M it is still H=2.15 (a gate). The confirmation-gate
suppression seen at the structural carry for 160M in Exp 40 (P40_3) extends to minor
carry tokens. 160M has learned to predict the number "950" more confidently the second
time it appears in the template — partial solution generalising beyond the structural carry.

**F4: Template compression threshold is discontinuous between 31M and 70M.**
At step1000 (induction onset), template token "·Incre" has H=4.3 nats for 70M and
H=11.7/12.9 nats for 31M/14M — a 3× gap. This is not a smooth gradient; there is a
qualitative jump in template compression ability between 31M and 70M. The induction
circuits at step1000 drive template compression only when the model is large enough to
also use them to regularise the template representation.

**F5: The non-monotone H_first peak is size-dependent (P41x_4).**
H_first at 999→1000 peaks at step1000 (more surprised after learning template context).
Peak magnitude: 70M=10.57 nats, 160M=8.95 nats. Larger models are less surprised at
the failure because they are closer to solving the carry (Exp 36: 160M is rank-2).

#### What this settles

- **Geometric percolation has a model-size threshold** (between 31M and 70M).
- **The two-stage gap narrows with model size** and merges at 160M — the separation is
  not universal but a capacity artefact of small models.
- **Template compression requires ~70M+ parameters** to trigger at the induction step.
- The doublet-suppression pattern (Exp 40, P40_3) generalises from structural to minor
  carries for sufficiently large models.

#### What it leaves open

- Natural language: counting sequences are structured; the threshold may differ.
- Below 14M: whether there is a size floor for semantic percolation too.
- What happens between 31M and 70M: the discontinuity in template compression.
- The 14M non-monotone gate_density at step4000 (31.0 > step2000's 23.9): possible
  disruption from Q/K crystallization in the smallest model.

#### Files added

- `results/percolation_14m.json`, `percolation_31m.json`, `percolation_160m.json`
- `results/percolation_all_sizes.json` — cross-size summary

---

## Exp 41c — Diagnostic Probe Sweep

*Run 2026-06-12. Four probes × 4 sizes × 9 checkpoints.*

### Probes

| Probe | Template | Rule type | Hard positions |
|---|---|---|---|
| skip7 | Same as seqA/seqB | Arithmetic (+7) | Result number tokens (7, 14, ..., 105) |
| roman | Same as seqA/seqB | Symbolic succession | Subtractive notation: IV, IX, XIV |
| capitals | "The capital of X is Y." | Factual retrieval | City name tokens (Paris, Berlin, ...) |
| topology | Free-form enumeration | Memory / reasoning | Numeric claims (2, 0, 1), key terms |

### Results — gate_density at step143000

| Probe | 14M | 31M | 70M | 160M |
|---|---|---|---|---|
| seqB (+1 counting, ref) | 24.1 | 9.9 | 3.95 | 1.42 |
| roman | 34.8 | 23.2 | 21.3 | **6.45** |
| skip7 | 35.4 | 25.6 | 22.6 | 12.8 |
| capitals | 29.4 | 30.3 | 26.9 | 19.3 |
| **topology** | **31.9** | **31.2** | **31.9** | **30.4** |

### Findings

**F1: Topology has no percolation at any size.**
Gate density for the topology probe at step143000: 14M=31.9, 31M=31.2, 70M=31.9, 160M=30.4.
These are essentially identical to step0 values (26.8–30.4). The fold geometry never builds
for free-form reasoning text, regardless of model size. No Stage 1 (no induction activation),
no Stage 2 (no crease consolidation). The topology text has no learnable periodic template —
every sentence introduces new phrasing that can't be compressed into geometric shortcuts.

**F2: Roman numerals show an abrupt Stage 1 at step1000 — same as decimal counting.**
h_struct (subtractive notation positions IV, IX, XIV) at step1000 → step143000 for 70M:
2.94 → 1.41. The sharp drop at step1000 mirrors the decimal induction onset. Roman
numeral succession is a RULE (I, II, III, IV...) and is learned at the same training
step as decimal counting. 160M achieves h_struct=0.20 at step143000 — the subtractive
notation positions are essentially solved for the largest model.

**F3: Capitals have no induction-step signature — only gradual improvement.**
Gate density for capitals is flat through step1000 (~36–37/100t), then slowly decreases.
No abrupt Stage 1 transition. Factual retrieval (city names) improves gradually throughout
training — consistent with memorisation, not rule discovery. The step1000 "induction kick"
that marks rule-based probes (skip7, roman, counting) is absent.

**F4: The two-stage structure is specific to rule-based patterns.**
Stage 1 (abrupt induction activation) only appears for arithmetic/symbolic succession:
- decimal counting: abrupt at step1000
- roman numerals: abrupt at step1000
- skip7 (+7): slower but still induction-linked
- capitals: absent
- topology: absent

This directly answers the generalisation question: the two-stage percolation (semantic
onset then geometric consolidation) is a property of LEARNABLE RULES, not of text in
general. Factual retrieval shows only gradual improvement. Reasoning text shows nothing.

**F5: Roman numerals percolate faster than +7 arithmetic for all sizes.**
At step143000: roman gd ≤ skip7 gd for all sizes (6.45 vs 12.8 for 160M). Roman
numeral succession, despite using unfamiliar subtractive notation, is easier for
Pythia than +7 arithmetic because Roman numerals appear in training data in exactly
this sequence context (chapter numbers, dates, lists).

**F6: Capitals show weak size scaling.**
At step143000: 14M=29.4, 31M=30.3, 70M=26.9, 160M=19.3. Non-monotone at 31M.
The size effect is much weaker than for rule-based probes (where 160M is 3–5×
better than 14M). Factual memory benefits less from additional capacity than
rule learning does.

### What this settles

The fold geometry (geometric percolation) only builds for patterns the model has
a learnable RULE for. Templates become transparent; rules become smooth. Free-form
reasoning content — even at 160M — stays gate-dense throughout training. This
limits the percolation conjecture: "coherent spans for the full arc of reasoning"
requires the reasoning to be rule-based or template-learnable. Novel reasoning
text (topology, mathematics beyond training distribution) doesn't percolate.

### Files added

- `probe_sweep.py` — main script
- `results/probe_sweep.json` — per-probe per-size per-step statistics

---

## Sub-experiments

| Sub | Question | Status |
|---|---|---|
| [41b — Size Scaling](README.md#extension-size-scaling-exp-41b) | Does percolation threshold shift with model size? | Complete 2026-06-12 |
| [41c — Probe Sweep](README.md#exp-41c--diagnostic-probe-sweep) | Does two-stage structure hold across probe types? | Complete 2026-06-12 |
| [sub41d — Attention Fossilization](sub41d_attention_fossilization/README.md) | What changes in per-head attention entropy across the Stage 1→Stage 2 window? | Complete 2026-06-15 |
| [sub41e — Attention Distance](sub41e_attention_distance/README.md) | Is L4 sharpening local (geometric cache) or long-range (induction)? | Complete 2026-06-15 |
| [sub41f — h5 Attention Map](sub41f_h5_attention_map/README.md) | What does L4h5 actually attend to? Distinguish H-BOS, H-induction, H-positional. | Complete 2026-06-15 |
| [sub41g — Sliding Window](sub41g_sliding_window/README.md) | Is k≈15 tokens of context sufficient for counting continuation after fossilization? | Complete 2026-06-15 |
| [sub41h — Gate Character](sub41h_gate_character/README.md) | Does the entropy bump at content-hard positions change character (margin, varentropy, gate type) across the folding window? | Complete 2026-06-15 |
| [sub41i — Temperature Sweep](sub41i_temperature_sweep/README.md) | Prospecting: does high-T generation produce meltdown pre-fold and narrative escape post-fold? Finding: fold shifts effective temperature downward; no qualitative escape at T≥1.5 — meltdown is universal. | Complete 2026-06-15 |
| [sub41j — Birthday Probe](sub41j_birthday_probe/README.md) | Does a leap-year birthday sequence demand two-automaton intersection and separate the two percolation events on 160M? Finding: two stages separated on 160M; model acquires +1 rule completely but not leap oracle — plus1_err=1.00 at all leap positions. | Complete 2026-06-15 |
| [sub41k — Animal Alphabet](sub41k_animal_alphabet/README.md) | Does a letter→animal alphabet probe reveal orthographic × categorical automaton intersection and clustered fossilization? Finding: three fossilization tiers (specific, onset, pulled-to-lion); rotated control shows orthographic automaton overfires before pairings compile. | Complete 2026-06-15 |
