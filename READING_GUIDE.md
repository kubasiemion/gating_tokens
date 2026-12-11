# How to Read the Old Experiments

*As viewed on 12/06/2026. The framing is still evolving — check git log for later revisions.*

---

## The arc in one paragraph

The program began empirically: do logprob traces from GPT-4o cluster by prompt type?
They did. Three rounds of framing revision later, the same data now reads as:
**span-length distributions of ε-automaton coherence regions**, where span boundaries
(gate events) are automaton resync events forced by the shift-space structure of
language. The clustering was real throughout; the framing evolved around it.

---

## The five framings, in order

| Phase | Unit of analysis | Vocabulary | Still valid? |
|---|---|---|---|
| 1. Classifier | Response-level regime | wired_tight / deep_vacuum / bullshit / reasoning | Labels still useful as shorthand; the hard taxonomy is not the truth |
| 2. Orbital | Phase portrait trajectory | gh(t), carrier, park/drift | The carrier is a smoothing artifact of the gate point process. Park/drift events = long vs short spans. Still useful phenomenologically. |
| 3. Gate event | Individual H spike | T1/T2, gate density, approach/commit | Gates are real; they are span BOUNDARIES not the primary objects |
| 4. Shift/automaton | Constraint crossing | ε-automata, consistency fibres, fold geometry | Current framework; the geometry work (Exp 32+) is in this frame |
| 5. Span | Inter-gate interval | Span length distribution, coherence region | Current frame; the gate event measures are boundary measurements of spans |

**Do not throw away the old framings.** Phase 2 vocabulary (committed_fraction,
n_crossings, deepest_gh) still captures span structure at the coarse gh scale.
Phase 3 vocabulary (gate density, type_w_frac) captures boundary event statistics.
They are projections of the same underlying span structure at different resolutions.

---

## What each experiment actually measured

### Exps 01–09 (carrier, shadow, tail, h_start, centroid, orbital, preamble)

**What the framing said:** phase portrait geometry, orbital regimes, carrier frequency.

**What the data actually contains:**
- Exp 01: carrier frequency ~3 loops/100t is the autocorrelation period of the gate
  point process under Gaussian smoothing. The frequency is real; "orbital" is metaphor.
  **Cross-model invariant = property of the shift, not the model. This is a core result.**
- Exp 05: tail mass drops ~8 tokens before U→C crossings. Prospective cleansing signal.
  Not confirmed at gate-token scale (Exp 24) — possibly below top-5 floor.
- Exp 07: Flash sits 0.10–0.25 *below* GPT-4o in mean_H at every state. Compression
  from distillation = shorter spans, less uncommitted time. Flash's exclusion of
  deep_vacuum = conservative tuning without a deficit signal.
- Exp 08: **No cliff** in population distribution. Spans are distributed across the
  response population; the distribution is continuous because crossing positions vary.
- Exp 09: Preamble descends to committed (first span begins). Coda ascends
  (last span ends, model stops mid-span). Both now read as span entry/exit events.

### Exp 10 (crossings)

**The most reusable dataset.** Contains per-crossing `pre_duration` and `post_duration`
= span lengths at the coarse θ=0.50 scale. These have never been analyzed as the
primary unit.

**Key numbers:**
- 32.6% monostable = one long span (or no spans at all)
- Reasoning: 1.11 crossings/response, committed_frac=0.924 = long spans, few boundaries
- Bullshit: 2.13 crossings/response, committed_frac=0.260 = short spans, many boundaries
- C→U exits reach further (+0.213) than U→C re-entries (−0.164) = span entry/exit asymmetry

**The span re-reading:** n_crossings is a span-count. The `pre_duration` and
`post_duration` per crossing are the span lengths. These exist in the raw data from
`run.py` — they were recorded but never aggregated as a distribution.

### Exp 11 (prompt stability)

Trajectory signatures (C·CU·UC) are **span grammar sequences**. The canonical
prefix for the Euler proof = two span boundaries at fixed fractional positions =
quantized span structure, already observed in 2026. Tight derivation = long first
committed span. Open theoretical question = fragmented short spans.

### Exps 23, 24, 25 (spike asymmetry, tail lead, gate approach)

**Methodological baseline.** All three ran AAFT surrogate nulls and found mostly null
results against the surrogate. This is not noise — it is a real finding:

- **Exp 23:** H spike at gate is symmetric; no pre/post autocorrelation difference
  detectable above surrogate. **Interpretation:** gates are clean abrupt boundaries.
  The span interior (pre-gate quiet) looks like what autocorrelation predicts because
  spans ARE coherent. The null is consistent with span structure.

- **Exp 25:** The pre-gate 8-token window is QUIETER than the outer window (|dH|
  decreases). **Interpretation:** that window IS the span interior. The gate fires
  from quiet. The span picture makes this a positive finding, not a failed conjecture.
  The "ratcheting approach" conjecture was wrong; the "gate fires from quiet span"
  is what was found.

- **Exp 24:** Top-5 tail proxy floors at near-zero in committed execution. Any
  pre-gate tail suppression is undetectable because the floor masks it. **This null
  does NOT mean the signal isn't there** — it means the instrument can't see it.
  Full logit access (Pythia, RTX) would be needed to test this cleanly.

**The critical methodological caveat for all API-based experiments:**
The top-5 logprobs collapse the full competitors portfolio into H_top5 + tail_mass.
This cannot distinguish:
- Many weak competitors across vocabulary (high varentropy — multiple automata active)
- One strong competitor at rank 6 (binary uncertainty)
These are qualitatively different under the span/automaton framing.
**With Pythia (full logits), use (H, varentropy) not just H.**

### Exp 32 (strata and gates — the geometry program)

The large multi-sub-experiment program that tested whether the fold geometry is real.

**Core finding:** The Compression Conjecture — gates are lower-dimensional locally,
not higher. Gates are fold saddles: locally compressed, globally connective.

**Critical sub-results:**
- Sub-T: compression signature emerges in two phase-locked waves (interior Phase 2 =
  L0 crease formation; SW Phase 3 = Q/K crystallization). The fold is BUILT by training.
- Sub-V: gate_density, type_w_frac, approach_width all decrease 14M→160M on identical
  text. Larger models process the same language with sharper, cheaper gate crossings.
- Sub-U: Q1 (switchboard/neutral tokens) over-represented at gates equally across T1/T2.
  T1 ≠ "neutral syntactic approach" specifically — Q1 over-representation is a gate
  property, not a T1 property.

**What this means in the span framing:** the fold geometry is the geometric substrate
that makes span-boundary crossings cheap. The "compression at gates" = span boundaries
are geometrically cheaper (lower local dimension) than span interiors. Training builds
this cheapness in phase-locked steps.

### Exps 33–36 (decimal carry, induction cliff, dense overlay, carry tree)

These directly test the ε-automaton story with controlled ground truth.

**Key findings:**
- Exp 33/36: Three populations: **solved carries** (automaton learned, fold built =
  clock), **capacity-limited carries** (automaton partial, margin near-zero = marginal),
  **absent automaton** (hex — not learned, H near-maximal, no capacity gradient).
- Exp 34/35: Induction circuits form and L0 crease begins simultaneously
  (step512→step1000). Causal ordering confirmed: upper-layer circuits first, L0 follows.
- Exp 36 margin/dwell: 160M depth-3 margin = −0.500, rank-2. One size step from solving.
  Pre-carry coherence span shifts earlier at 160M (longer span for partially-built automaton).

**In the span framing:** a solved carry = a span boundary the model has learned to cross
cheaply. A capacity-limited carry = the model can't maintain the coherence span needed
to fire the crossing correctly. The coherence span IS the span preceding the gate — how
far back the constraint must be maintained for the gate to fire correctly.

---

## What is NOT in the data (important gaps)

1. **Full competitors portfolio:** all API-based experiments (using classify_compare_log.jsonl,
   classify_orbital_*.jsonl) only have top-5 logprobs. The varentropy signal — which
   distinguishes single-automaton uncertainty from multi-automaton competition — requires
   full logit access. Pythia experiments have this; API experiments don't.

2. **Raw crossing durations from Exp 10:** `run.py` records per-crossing `pre_duration`
   and `post_duration` but the aggregated distribution over those durations was never
   computed. This is the span-length distribution at the coarse scale, sitting unread
   in the results.

3. **Sub-M gate harvest inter-event intervals:** 6112 gate events from lib31 detection
   (32_strata_gates/subM_gate_zone_contingency.py). The inter-gate interval distribution
   (micro-span distribution) has never been computed. The mode at ~3 tokens (token clock
   floor) was observed informally in 2026-06-12 analysis on classify_compare_log but
   not with the richer lib31 harvest.

4. **Span-conditioned geometry:** the LID measurements in Exp 32 are per gate vs.
   non-gate position. The richer measurement is per span-interior vs. span-boundary,
   where span length is the conditioning variable. Long spans may have different
   geometry than short spans.

---

## The instruments and their resolution

| Instrument | What it measures | Resolution | Limitation |
|---|---|---|---|
| H_top5 (API) | Token-level decision uncertainty | Per token | Cannot see competitor structure beyond rank 5 |
| tail_mass (API) | Probability outside top-5 | Per token | Floors at 0 in committed execution |
| gh(t) = smooth(H_s, σ=T_c/2) | Slow drift of span structure | ~33 tokens | Smoothing artifact from gate density; not a separate signal |
| Lib31 gates | Span boundary events | Per token | Only detects H > 0.5 nats threshold crossings |
| LID (TwoNN) | Local dimensionality of residual stream | Per position | Requires k≥10 vectors; single-position estimates noisy |
| Logit margin | Proximity to correct token at carry position | Per carry | Available with full logits only |
| top2_margin (API or full) | Equality of top-2 competition | Per token | In top-5 data; Exp 37: median 0.000 at gates vs 2.0 at non-gates |
| Varentropy (top-5 proxy) | Inequality of surprise distribution | Per token | Computed from top-5 in lib32; full version requires Pythia |
| H_full (full logits) | True Shannon entropy over full vocab | Per token | Pythia only; ~3 nats more than H_top5 at gate positions (Exp 37) |
| eff_K (full logits) | Effective competitor count = exp(H_full) | Per token | Gates: 189, non-gates: 69 — 2.7× difference (Exp 37) |

---

## How to start a new session

1. Read `WARMUP.md` for the experimental vocabulary and key numbers.
2. Read `Fable1060.md` for the Fable audit — the formal challenge to the
   methodology and the specific predictions Fable made.
3. Read `experiments/32_strata_gates/README.md` for the geometry program
   (Sub-A through Sub-V + Compression Conjecture).
4. Read `experiments/36_carry_tree/README.md` for the ε-automaton evidence
   (decimal/hex, size sweep, margin/dwell).
5. Read `Fable-spans.md` for the span framing proposal.
6. Read `experiments/37_varentropy/README.md` for the (H, varentropy) plane findings
   — gate events are equal competition among many; top-5 was missing ~3 nats at gates.
7. Read `experiments/38_span_lengths/README.md` for span-length distributions
   — committed 241 vs 64 tokens, micro tail diverges at gap≥6.
8. Check memory: `~/.claude/projects/.../memory/MEMORY.md` for the
   architectural theory (separation principle, P1+P2, LLM as admissibility oracle).

**Do not re-derive the framework from scratch.** The shift-space / ε-automaton /
fold-geometry picture was confirmed empirically across 38 experiments. The span
framing is a new layer on top of confirmed results, not a replacement.

---

## Key results from Exps 37–38 (added 12/06/2026)

### Exp 37 — (H, varentropy) plane at gate positions (Pythia-70M, full logits)

**The top-5 was missing ~3 nats at gate positions throughout the whole program.**
H_full at gates = 4.39 nats; H_top5 = 1.39 nats; gap = 3.00 nats (vs 1.79 at non-gates).
All prior API-based analysis underestimated gate distinctiveness by this margin.

**top2_margin is the cleanest gate discriminator** (now primary in lib32):
- Gate positions: median top2_margin = 0.000 (dead tie at top two candidates)
- Non-gate positions: median = 2.0 nats (clear winner)
- eff_K: 189 at gates vs 69 at non-gates (2.7× more effective competitors)

**Gate events = equal competition among many** (not asymmetric):
Varentropy at gates is LOWER than non-gates at the same H level — symmetric
multi-automaton competition (equal deadlock), not one dominant automaton vs challenger.
Gates are where the model genuinely cannot decide between many nearly-equal alternatives.

### Exp 38 — Span-length distributions at two scales

**Committed span median: 241 tokens (reasoning) vs 64 tokens (bullshit) — 3.8×.**

The regimes are structurally inverted:
- Reasoning: long committed spans (median 241), short uncommitted transits (median 35)
- Bullshit: long uncommitted dwelling (median 88), short committed visits (median 64)

**Micro scale tail:**
Both medians = 4.0 (token clock floor is universal). The tail differs sharply:
- Reasoning: 5.0% of micro spans ≥20 tokens
- Bullshit: 0.3% of micro spans ≥20 tokens

Gap distributions diverge at gap≥6 — above the token clock ceiling, coherence
must be maintained by genuine constraint accumulation. Reasoning achieves this;
bullshit does not.

---

## Key results from Exp 39 (added 2026-06-12)

### Exp 39 — Span-length distribution shape (power-law vs exponential)

**DP criticality not confirmed.** Both reasoning and bullshit committed coarse spans
are best fit by exponential (KS winner); power-law is strongly disfavoured (LL −29
reasoning, −19 bullshit). The directed percolation prediction (reasoning → PL,
bullshit → EXP) does not hold.

**Log-normal is the actual best descriptor.** Log-normal beats exponential by KS on
all-coarse spans and is competitive on committed spans. Implies a multiplicative process
(span length = product of independent factors), not scale-free.

**α ordering confirmed (P39_4):** When a power-law is forced-fit, α_reasoning=1.381 <
α_bullshit=1.673 — reasoning has the heavier tail even without clean PL structure.
This is consistent with reasoning being *closer* to criticality than bullshit, without
being at the critical point.

**Micro spans are log-normal** (x_min=6, above token clock). KS winner for both.
The LL ratio favours power-law for *both* in the tail (heavy tail exists), but bulk shape
is log-normal. Reasoning tail is substantially heavier than bullshit (p95=19t vs 8t).

**What this rules out:** scale-free coarse span structure from DP criticality.
**What it leaves open:** the log-normal description itself may be diagnostic of a
specific process; the α ordering is in the DP direction; n=45 reasoning committed
is too thin to resolve the very-long-span tail (need 5× more data).

**Corrections and additions (post-run review):**

- **α ordering (P39_4) is noise.** n=45 committed reasoning spans, only n=14 above
  the optimal x_min=486. The α estimate at that tail is unreliable. Do not weight this
  result.

- **Log-normal is a concrete multiplicative model, not just a fit.** If span length
  L = product of K sub-constraints each with geometric duration, and K varies per span,
  then log(L) accumulates K independent log-terms → Gaussian by CLT → log-normal L.
  This implies span lengths are set by *constraint accumulation depth*, not a constant
  hazard rate. The log-normal fit is diagnostic of this structure.

- **Exp 39 does NOT test the Fable DP prediction.** Fable1160.md item 17 is a
  training-dynamics percolation test (basin graph + giant component), not a
  span-length distribution test. Exp 39 tested inference-level distribution shape.
  The training DP story is completely untouched by this result.

---

## Key results from Exp 40 (added 2026-06-12)

### Exp 40 — Burst order × carry depth × model size

**Burst structure is template-driven doublets, not digit-propagation cascades.**
For 999→1000, each confusing number appears twice in the template at gap=5 tokens
(".\nState is"): once in "Incrementing to N+1" and once in "State is N+1". Both
evaluations fire high-H when the carry automaton is absent, producing a doublet.
The analysis window captures several neighboring doublets → order 6–10 for
14M/31M/70M; all gaps ≤ CLOCK_WINDOW=6 (96%).

**160M suppresses the second gate:** H at T+5 drops to 0.138 (below THETA_GATE=0.5).
The partial carry automaton (rank-2 margin=−0.500 from Exp 36) is more confident on
second look. First evaluation remains uncertain; confirmation gate suppressed.

**Solved carries (depth-1/2) show the same doublet structure at sub-threshold H:**
- 9→10: T+0=0.114, T+5=0.334 (second eval 3× higher — confirmation harder than prediction)
- 99→100: T+0=0.065, T+5=0.154 (same pattern, lower amplitude)
Both below THETA_GATE — no gates detected, consistent with fully-learned automata.

**What's missing:** burst rate by regime (reasoning vs bullshit). The span framing
predicts that bursts compress the committed region to near-zero and reset the span
counter — burst-dense responses should have shorter committed spans. This is the
natural Exp 41 question: do reasoning responses have lower burst rate than bullshit?

---

## Key results from Exp 41 (added 2026-06-12)

### Exp 41 — Percolation: span structure × training checkpoint (Pythia-70M)

**The original conjecture had the causality inverted.** Dense coherent spans are a
consequence of solutions being efficiently encoded, not a prerequisite for finding them.
The experiment revealed two distinct percolation events:

**Semantic percolation (step512→1000, induction formation):**
Solutions become accessible — induction circuits form, template tokens go near-zero H,
`committed_run` activates on depth-1/2 carries, `clock_frac` on seqB drops 100%→76.7%.
This is the "brute-force" onset: patterns are found without geometric shortcuts.
The Feigenbaum temperature sweeps were measuring the shadow of this event.

**Geometric/span percolation (step2000→4000, L0 crease completion):**
Efficient geometry is built *around solutions already found* — gate density collapses
(seqB: 38.8→13.8/100t), `clock_frac` drops to 9.4%, long spans first appear.
The fold is optimisation toward already-identified solutions, not the finding mechanism.
Co-localised with the L0 LID cliff completion from Exp 35.

**Key result: semantic precedes geometric by two checkpoint windows.**
Only patterns that semantically percolated can geometrically percolate. Depth-3 at 70M
never semantically percolates (H_first stays ~5 at step143000), so it contributes no
long spans. Depth-1/2 semantically percolates at step1000, geometrically at step4000.

**H_first at 999→1000 non-monotone**: peaks at step1000 (10.06→10.57) before declining.
As the template percolates, the unsolved carry stands out harder — more knowledge of the
neighbourhood, more visible the gap. Direct fingerprint of partial semantic percolation.

**No depth cascade in geometric percolation**: seqA and seqB both percolate step4000→
143000. The depth difference appears in the final state (long_span_frac 0.475 vs 0.333),
not the transition timing. Depth governs WHETHER semantic percolation occurs; both
sequences' geometric percolation is gated by the same L0 crease event.

**Size-scaling extension (Exp 41b, 4 sizes, run 2026-06-12):**

Gate density at step143000 is monotonically decreasing: 14M=24.1 > 31M=9.9 > 70M=3.9 > 160M=1.4.

**14M never geometrically percolates** (long_span_frac=0 at all steps). There is a
critical model size between 31M and 70M for fold geometry completion.

**160M's geometric percolation begins in the same checkpoint window as induction**
(step512→1000) and completes by step4000. But checkpoint resolution is ~500 steps —
"same window" ≠ "simultaneous." Dense checkpoints (step600, step700...) would be needed
to test whether the stages truly merge or merely shorten. What's clear: crease geometry
builds much faster at 160M once it starts.

**Template compression is discontinuous**: at step1000, ·Incre H drops to 4.3 nats
for 70M but stays at ~12 nats for 14M/31M. A qualitative jump between 31M and 70M.

**Doublet suppression generalises to minor carries at 160M**: the second occurrence
of "·950" (in "State is 950") has H=0.082 at step143000 for 160M (below threshold),
vs 2.15 for 70M. The confirmation-gate suppression pattern (Exp 40 P40_3) extends
beyond structural carries for large-enough models.

**Diagnostic probe sweep (Exp 41c, 4 probes × 4 sizes × 9 checkpoints):**

Topology gate density is flat at ~31/100t across ALL sizes and ALL training steps.
The fold geometry never builds for free-form reasoning text. No percolation, no size
effect. The two-stage structure is specific to LEARNABLE RULES (arithmetic, symbolic
succession). Roman numerals show the same abrupt Step1 at step1000 as decimal counting —
succession is a rule. Capitals show only gradual improvement (no induction activation) —
factual retrieval is memorisation, not rule discovery. Difficulty ladder at step143000
(gate density): seqB(3.95) < roman(6.45) < skip7(12.8) < capitals(19.3) < topology(30.4)
for 160M. The percolation conjecture has a domain boundary: novel reasoning text doesn't
percolate regardless of model size.

---

## The live open questions (as of 2026-06-12)

1. **Burst rate by regime (Exp 41)** — apply lib32 `detect_bursts()` to the
   classify_compare_log.jsonl responses used in Exps 37–38. Measure burst rate
   (bursts per 100 tokens), mean burst order, clock-spaced fraction by regime
   (reasoning vs bullshit). Prediction: reasoning = lower burst rate, longer
   inter-burst spans; bullshit = higher burst rate, spans compressed to clock floor.

2. **Span-conditioned geometry** — the LID measurements in Exp 32 are per gate vs.
   non-gate. The richer measurement is per span-interior vs. span-boundary conditioned
   on span length. Long spans may have different geometry than short spans. Requires
   Pythia forward passes with span labelling from lib32.

3. **Sub-M gate harvest with lib32 margin filter** — re-run the 6112-event harvest
   with `margin_filter=0.5` (deadlocked gates only). Does the zone × gate contingency
   sharpen? Does the compression signature at gates strengthen when filtered to
   genuine deadlocks?

4. **Log-normal multiplicative model** — the coarse span distribution is log-normal.
   Concrete model: L = product of K sub-constraints, K ~ geometric, each geometric
   duration. Test: does log(span_length) correlate with measurable constraint depth
   (e.g., nesting depth, clause count) in the prompt?

5. **Mediated kill-test** (from Fable1060) — Q/K projection through L1/L2 to L0.
   The load-bearing causal test for the fit-then-compress story. Still unrun.

6. **Larger Pythia models for carry depth-3** — 410M+ would test whether 999→1000
   becomes rank-1 near-greedily. The 160M margin of −0.500 predicts it does.

7. **Larger span dataset** — n=45 reasoning committed coarse spans is below the
   n>100 threshold for reliable power-law detection. A 5× larger sample would
   resolve whether the very-long-span tail (>486t) is power-law or exponential.
   The α ordering result (P39_4) should be treated as noise until this is done.
