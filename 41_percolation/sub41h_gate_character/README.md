# Sub-41h — Gate Character: Margin and Varentropy Across the Folding Window

*Pre-registered 2026-06-15. Motivated by the entropy bump at content-hard positions
in the meeting probe (sub41 smoke test) and the lib32 margin/varentropy instruments
(D7, D8) which were designed precisely to distinguish this case.*

---

## The conjecture

The H trace at a gate token carries two distinct readings that H alone cannot
separate:

- **Symmetric deadlock**: several completions are nearly equally likely — multiple
  automata pushing with equal weight. H is high because no automaton has won.
  Lib32 signature: margin ≈ 0 (top-2 nearly tied), low varentropy (equal competition
  → uniform distribution over competitors).

- **Asymmetric residual**: one completion is strongly favoured but the model is not
  fully certain. H is moderate because the distribution is peaked but not collapsed.
  Lib32 signature: margin > 0 (clear front-runner), higher varentropy (asymmetric
  distribution).

The meeting probe (smoke-tested in 41, "Event N was on [Day].") shows an entropy
bump at day tokens in 160M: H_day rises from 2.18 (step1000) to 2.80 (step4000)
before falling to 1.20 (step143000). The bump peak (step4000) is the moment the
template is learned but the day rule is not yet folded. The post-fold state (step143000)
is the moment the day rule has been acquired.

**Conjecture:** the gate at the day token is qualitatively different before and
after folding, not just quantitatively smaller.

- At the bump peak (step4000): day tokens are *deadlocked* gates — the model has
  no grip on which day follows, all candidates are roughly equally surprising.
  margin ≈ 0, varentropy low, gate type T1 (model stays contested after the day
  token).

- After folding (step143000): day tokens shift to *contested* or *decided* — the
  model has a preferred day; residual H reflects calibration uncertainty, not equal
  competition. margin > 0, varentropy higher, gate type T2 (model commits after
  the day token and H drops).

The fold does not merely reduce H at the gate. It changes the *structure* of
uncertainty from symmetric to peaked. This is the gate-level signature of the
fibre intersection becoming cheap: before the fold, all automaton states are
equally compatible with the current context; after the fold, geometry makes one
state locally dominant.

---

## Design

### Models and checkpoints

- **Pythia-160M** (primary): step1000, step4000, step143000.
  160M shows the entropy bump (H_day rises step1000→step4000, drops at step143000).
- **Pythia-70M** (size control): step1000, step4000, step143000.
  70M never learns the day rule (H_day stays ≈2.2–2.4 at all checkpoints).
  Gate character should stay deadlocked throughout — no shift expected.

### Text

- **Meeting probe** (primary): "Event N was on [Day]." for N=1..100 (706 tokens).
  Day names are single tokens, 7-token line period, day cycle +2 mod 7.
  Hard positions: day tokens every 7 tokens.
- **Topology** (control): same free-form text as Exp 41c. Never folds at any size.
  Gate character at topology hard positions should stay deadlocked throughout.

### Instrument

Forward pass with full logit output. For each position, extract top-5 log-probs
and pass to `lib32.raw_signals()` to obtain per-token `margin` and `varentropy`.
Run `lib32.detect_gates()` to identify gate positions. At each gate, record:

- `H_peak`: H value at the gate
- `margin`: top-1 minus top-2 log-prob gap
- `margin_class`: 'deadlocked' | 'contested' | 'decided' (lib32 D11)
- `varentropy`: Var(surprise) over top-5 (lib32 D8)
- `gate_type`: T1 (post-gate H stays high) | T2 (post-gate H commits)
- `committed_run`: consecutive tokens after gate with H < THETA_LOW

**Day-token gates** (primary): gate events at token positions matching a day name.
**Non-day gates** (within-run control): all other gate events in the same sequence.

### Primary metrics

For each (model, checkpoint, text):

```
deadlock_frac_day    : fraction of day-token gates with margin_class = 'deadlocked'
margin_mean_day      : mean top2_margin at day-token gates
varentropy_mean_day  : mean varentropy at day-token gates
T2_frac_day          : fraction of day-token gates with gate_type = T2
committed_run_mean   : mean committed_run at day-token gates
```

Delta (step4000 → step143000) for 160M is the primary comparison.

### Content-specificity control

As in sub41d, the discriminating quantity is the *shift* in gate character that is
specific to the meeting probe and absent on topology. If margin increases equally on
both texts, the shift is general training improvement, not fold-specific.

Content-specificity ratio: Δmargin(meeting) / Δmargin(topology), step4000→step143000.
Prediction: > 1.5 for 160M, ≈ 1.0 for 70M.

---

## Pre-registered predictions

| Label | Prediction | Falsification condition |
|---|---|---|
| H1 | 160M meeting, step4000: deadlock_frac_day > 0.6 (day gates are deadlocked at bump peak) | deadlock_frac_day < 0.4 |
| H2 | 160M meeting, step143000: deadlock_frac_day < 0.4 (day gates shift away from deadlock after fold) | deadlock_frac_day > 0.6 |
| H3 | 160M meeting: margin_mean_day increases from step4000 to step143000 | margin stays flat or decreases |
| H4 | 160M meeting: T2_frac_day increases from step4000 to step143000 (model commits after day token) | T2_frac stays flat or decreases |
| H5 | 70M meeting: deadlock_frac_day stays > 0.5 at ALL checkpoints (no rule learning, no character shift) | 70M shows comparable shift to 160M |
| H6 | Content-specificity ratio Δmargin(meeting)/Δmargin(topology) > 1.5 for 160M, ≈ 1.0 for 70M | ratios inverted or equal |

H1–H3 are the core. H4 (gate type) and H5 (size control) are secondary.
H6 mirrors the sub41d content-specificity finding.

---

## What this does NOT cover

**Which day names shift.** Mean margin over all 100 day tokens aggregates across
the full 7-day cycle. Individual days may shift at different rates — e.g. the
model might learn Monday→Wednesday before Sat→Monday. Per-day margin analysis
is a natural follow-on.

**Whether the shift is due to the Markov chain or two-automaton intersection.**
A model that learned "previous day → next day" (1-step Markov) would show identical
margin/varentropy signatures to a model that learned the N→day_cycle[(N-1)%7] rule.
This sub-experiment cannot distinguish them. Resolving this requires a probe where
the Markov continuation is broken (e.g. inserting a gap in event numbers, or a
reset). See the "competing continuation" note in the main smoke test discussion.

**Absolute margin values.** We predict direction of change, not absolute values.
What constitutes a "large" margin depends on the vocabulary size and the number of
competing day names (7). A theoretical deadlock over 7 equally-weighted tokens
would have margin = log(7/6) ≈ 0.154 nats at the top-2 boundary — this is within
the lib32 'deadlocked' band (< 0.5). This is the expected pre-fold floor.

**Causal attribution.** Gate character shifting from deadlocked to decided
co-localises with fold acquisition; it does not prove the fold caused the shift.

---

## Files

```
sub41h_gate_character/
    README.md          — this file
    gate_character.py  — script
    results/
        gate_character.json   — per-checkpoint per-model gate character statistics
```

---

## Results

*Run 2026-06-15. Device: CUDA. Models: Pythia-70M, Pythia-160M. Checkpoints:
step1000, step4000, step143000. Texts: meeting probe (100 events, 706 tokens),
topology (138 tokens).*

### Day-token gate character — meeting probe

| model | step | H_peak | deadlock | contested | margin | varentropy | T1 | T2 | crun |
|---|---|---|---|---|---|---|---|---|---|
| 70M | step1000 | 2.225 | **0.95** | 0.04 | 0.267 | 0.146 | 0.98 | 0.00 | 1.5 |
| 70M | step4000 | 2.252 | **0.91** | 0.09 | 0.328 | 0.084 | 0.98 | 0.00 | 3.0 |
| 70M | step143000 | 2.433 | **0.64** | 0.34 | 0.390 | 0.310 | 0.71 | 0.00 | 5.3 |
| 160M | step1000 | 2.157 | 0.63 | 0.37 | 0.468 | 0.094 | 0.98 | 0.00 | 2.9 |
| 160M | step4000 | 2.781 | 0.64 | 0.35 | 0.415 | 0.215 | 0.98 | 0.00 | 3.7 |
| 160M | step143000 | **1.362** | **0.13** | 0.81 | **0.928** | **0.657** | **0.06** | **0.18** | 5.7 |

n_day = 100 at all steps for 70M; 99 for 160M (one gate not detected at step1000).
Topology text contains no day tokens: n_day = 0 at all steps for both models.

### Prediction verdicts

| Label | Status | Notes |
|---|---|---|
| H1: 160M step4000 deadlock_frac_day > 0.6 | **CONFIRMED** | 0.636 |
| H2: 160M step143000 deadlock_frac_day < 0.4 | **CONFIRMED** | 0.133 |
| H3: 160M margin_mean_day increases step4000→step143000 | **CONFIRMED** | 0.415 → 0.928 |
| H4: 160M T2_frac_day increases step4000→step143000 | **CONFIRMED** | 0.000 → 0.181 |
| H5: 70M deadlock_frac_day > 0.5 at all steps | **CONFIRMED** | 0.95 / 0.91 / 0.64 |
| H6: content-specificity ratio > 1.5 for 160M | **DESIGN FLAW** | topology has no day tokens; ratio is undefined |

### Findings

#### Finding 1: 160M gate character undergoes a qualitative bifurcation at step143000

The step1000→step4000 window moves gate character almost not at all: deadlock stays
at 0.63–0.64, T1 stays at 0.98, T2 stays at 0.00. The entropy bump (H rising from
2.16 to 2.78) is not accompanied by any change in competition structure. The model
knows more about the template and therefore "notices" the day token more, but the
uncertainty remains symmetric — all day candidates still compete on equal footing.

The step4000→step143000 window is the bifurcation. Deadlock collapses from 0.64 to
0.13. Margin more than doubles (0.415 → 0.928). Varentropy triples (0.215 → 0.657).
T1 drops from 0.98 to 0.06. T2 appears (0.18). The gate goes from "model has no
grip on which day, stays confused after the day token" to "model has a strong
preference, commits after the day token." Residual H (1.362 nats) is now calibration
uncertainty under an asymmetric distribution, not equal competition.

#### Finding 2: The entropy bump and the character shift are temporally dissociated for 160M

H_peak rises (2.16 → 2.78) in the step1000→step4000 window — the bump — while
gate character is stationary. H_peak falls (2.78 → 1.36) in the step4000→step143000
window — the drop — while gate character shifts dramatically. The two signals are
in different checkpoint windows. The bump (H rise) tracks template learning; the
character shift tracks rule acquisition. They are distinct events.

This is the strongest result: if the fold only reduced H uniformly, the gates would
look like smaller versions of their pre-fold selves. Instead the distribution changes
shape — from flat-across-7 to peaked-on-1. That shape change is what H alone cannot
detect, and it is what margin and varentropy were designed to measure.

#### Finding 3: T1 collapse is the sharpest single indicator

T1 fraction for 160M: 0.980 / 0.980 / 0.060. At step143000 only 6% of day-token
gates remain T1 (model stays high-H after the day token). At step4000 it was 98%.
This means after the fold, the model almost always commits after the day name —
the period, newline, and next "Event" token are all nearly certain (committed_run
= 5.7). Before the fold, the model answered the day token and immediately returned
to high uncertainty about what follows.

#### Finding 4: 70M shifts more than expected at step143000 (H5 soft)

H5 is confirmed (deadlock stays above 0.5), but 70M at step143000 has deadlock=0.64
— a meaningful drop from 0.91 at step4000. 70M never learns the day rule (H_day
stays 2.2–2.4 nats throughout, consistent with near-uniform over 7 days) yet its
gate character partially shifts. The most likely explanation: general training
improvement at step143000 (70M has seen more data) makes the top-2 day competition
slightly less symmetric even without solving the rule. The committed_run at
step143000 (5.3) matches 160M's (5.7) — both models learn the template compression
after the day token (period, newline, "Event") equally well. What 70M lacks is the
margin/T2 shift: margin only reaches 0.390 at step143000 (vs 160M's 0.928) and T2
stays 0.00. The character shift is quantitatively smaller and qualitatively absent
in T2.

#### Finding 5: H6 design flaw — topology is the wrong control

The topology text contains no day names; n_day = 0 throughout, making the
content-specificity ratio for the day-gate margin undefined. A correct content
control for this sub-experiment needs a text that (a) contains the same tokens
(day names) as hard positions but (b) lacks the rule that makes them predictable
(e.g. a shuffled day sequence, or a sequence with random days). The meeting probe's
non-day gates are a partial substitute (they show margin and varentropy changing
differently from day gates across checkpoints) but were not pre-registered as the
control. This is a lesson for future probes: the control text must share the hard
token vocabulary with the primary text.

### Interpretation

The fold changes the shape of uncertainty at gate positions, not only its height.
Before folding (step4000 for 160M), the day-token gate is a symmetric deadlock:
several day candidates compete with equal weight (deadlock_frac=0.64, varentropy
low, T1=0.98). After folding (step143000), the same gate is an asymmetric peak:
one day name is strongly favoured, the competition structure collapses, and the
model commits immediately after predicting the day (T2=0.18, T1=0.06, crun=5.7).

In lib32 terms: the gate transitions from 'deadlocked' to 'contested'. The
'decided' class (margin > 2.0) is rare even at step143000 (0.06 for 160M),
consistent with H_peak=1.36 — the model is confident but not near-certain. Full
certainty would require solving the Markov chain perfectly, which the H_day=1.20
nats from the smoke test (log(7)≈1.95, uniform; the model is below that but not
at 0) suggests is partially but not completely achieved.

The committed_run convergence between 70M and 160M at step143000 (5.3 vs 5.7) is
a reminder that template compression (the period, newline, and next "Event") is
learned by both models and is not the fold signature. The fold signature is the
margin and T1/T2 shift, which diverges sharply between the two models.

### What this leaves open

**The competing continuation.** The margin/varentropy shift tells us the model
develops a strong preference for one day — but not whether that preference is
derived from the event number N (two-automaton intersection) or from the previous
day token (1-step Markov). A probe where the Markov chain is broken — e.g. event
numbers that skip, or a mid-sequence reset — would directly test this.

**Per-day margin analysis.** The mean aggregates 100 gate events across 7 different
day identities. Individual days may acquire asymmetry at different rates. The
Sat→Mon transition (week boundary) and the Mon→Wed transition (sequence start) are
structurally distinct and may show different timelines.

**Finer checkpoint resolution within the step4000→step143000 window.** The
character shift lands entirely in this single window (~139,000 gradient steps).
Whether it is gradual or abrupt within the window cannot be determined from
available checkpoints. The equivalent of Exp 35's dense induction checkpoint sweep
applied here would localise the shift.

**A valid content control.** Running the probe against a shuffled-day or
random-day sequence of the same length and template would allow H6 to be computed
correctly and would test whether the margin shift is specific to a learnable day
rule or a general property of any token in that syntactic slot.
