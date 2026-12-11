# Sub-41i — Temperature Sweep: Meltdown vs Narrative Escape Across the Fold

*Prospecting run 2026-06-15. NOT a pre-registered experiment.*

*This sub-experiment is explicitly exploratory. No predictions are pre-registered
before looking at the data. Findings are observations that may motivate follow-on
hypotheses, not confirmations of prior predictions. All numerical results should
be read as "worth investigating further", not as evidence for or against a claim.*

---

## The intuition

High temperature flattens the logit distribution, increasing the probability of
wrong-token generation. What happens after a wrong token depends on the model's
internal structure.

**Pre-fold (dynamic constraint tracking):** constraint intersections are maintained
by active computation — induction-style lookup at each gate. A wrong token disrupts
the lookup context. The model has no geometric attractor to pull it back; the
trajectory diverges into noise. Expected signature: uniform high H, clock_frac → 1,
no committed spans. *Meltdown.*

**Post-fold (fold geometry):** constraint intersections are compiled into local
embedding structure. Template tokens are anchored in a low-dimensional stratum and
hard to dislodge. A wrong content token may land in an adjacent constraint solution
(a valid-but-wrong continuation of the same rule) rather than in noise. Expected
signature: template spans survive (low H between gates), gate H rises, model
generates a shifted or garbled-but-structured continuation. *Narrative escape.*

The fold should be visible as a qualitative change in what high temperature *does*:
below the fold, meltdown; above it, escape.

---

## Why prospect rather than pre-register

Three reasons to fish rather than commit predictions upfront:

1. **Unknown baselines.** We do not know the pre-fold gate density at T>1 for
   these models on free generation. It may already be near-ceiling (29/100t at T=1
   for 70M step1000), leaving little headroom for "meltdown" to be visible.

2. **Sample variance.** Free generation at high T has high variance per run.
   We do not know how many samples are needed for the signal to emerge, or whether
   the RTX 3060 budget supports enough samples to be meaningful.

3. **The Feigenbaum prior.** The README records that earlier temperature sweeps
   found a smooth transition rather than a sharp one, because T is continuous and
   they could not resolve the two-stage structure. We may find the same thing.
   Prospecting lets us see what shape the signal actually has before committing
   to a threshold or a test.

---

## Design

### Models and checkpoints

- **Pythia-70M:** step1000 (pre-fold), step4000 (post-fold), step143000 (fully trained)
- **Pythia-160M:** step4000 (pre-fold for meeting probe), step143000 (post-fold)

### Texts and prompts

**Counting probe (seqB):** prompt = first 10 lines of seqB (counting 900→910),
generate 150 tokens. Provides the model with a clear template and a few examples
of the counting rule before freeing it to continue.

**Meeting probe:** prompt = header + first 10 events ("Event 1 was on Monday." ...
"Event 10 was on Friday."), generate 150 tokens.

Prompt is fixed across temperatures. Only the generation is temperature-controlled.

### Temperature range

T ∈ {1.0, 1.5, 2.0, 2.5}

T=1.0 is the baseline (standard sampling). T=2.5 is aggressive flattening — likely
enough to trigger meltdown in any pre-fold model.

### Samples

N=5 samples per (model, checkpoint, text, temperature) cell.
Total: 2 models × 3 checkpoints × 2 texts × 4 temperatures × 5 samples = 240 forward
passes. Each is a short generation (~150 tokens); feasible on RTX 3060 in a few minutes.

### Measurement

For each generated continuation:

1. Teacher-force the full sequence (prompt + generated tokens) through the model
   at T=1 to get the H trace.
2. Extract the H trace over the *generated* portion only (exclude prompt tokens).
3. Run lib32 `detect_gates` on this H trace to get gate structure.
4. Report: `gate_density`, `clock_frac` (spans ≤5t), `long_span_frac` (spans ≥20t),
   mean H over generated tokens.

For the meeting probe only:
5. Parse the generated day names from each continuation.
6. Check whether they form a valid shifted cycle (day_cycle[(start+k) % 7] for some
   offset) or are random. This distinguishes structured escape from incoherent noise.

### What to look for (not predictions)

- Does gate_density at high T differ between pre-fold and post-fold checkpoints?
- Is there a T threshold below which post-fold models maintain long_span_frac > 0
  while pre-fold models do not?
- Does the meeting probe show structured day errors (cycle-shifted) or random errors
  at post-fold high T? And does this pattern differ at pre-fold T?
- Does variance across samples (std of gate_density over N=5) differ between
  pre-fold and post-fold? Fold geometry should reduce variance as well as mean.

---

## Files

```
sub41i_temperature_sweep/
    README.md              — this file
    temperature_sweep.py   — script
    results/
        temperature_sweep.json   — per-(model, step, text, T, sample) gate statistics
```

---

## Results

*Run 2026-06-15. Device: CUDA. Models: Pythia-70M, Pythia-160M. Checkpoints:
step1000, step4000, step143000. N=5 samples per cell.*

### Counting probe — gate_density and clock_frac

| model | step | T=1.0 gd | T=1.5 gd | T=2.0 gd | T=2.5 gd |
|---|---|---|---|---|---|
| 70M | step1000 | 27.6 ± 5.3 | 30.8 ± 1.0 | 30.6 ± 1.9 | 29.5 ± 2.0 |
| 70M | step4000 | **12.5 ± 3.7** | 30.0 ± 1.8 | 32.3 ± 1.9 | 30.1 ± 1.0 |
| 70M | step143000 | **8.7 ± 1.9** | 28.8 ± 5.3 | 32.3 ± 0.9 | 30.0 ± 0.6 |
| 160M | step1000 | 23.2 ± 7.8 | 31.1 ± 2.8 | 31.4 ± 2.6 | 30.5 ± 2.5 |
| 160M | step4000 | **6.4 ± 2.2** | 26.4 ± 5.5 | 31.6 ± 2.7 | 30.3 ± 2.0 |
| 160M | step143000 | 10.0 ± 3.4 | 28.7 ± 3.4 | 30.9 ± 1.8 | 30.1 ± 2.8 |

clock_frac (fraction of spans ≤ 5 tokens):

| model | step | T=1.0 cf | T=1.5 cf |
|---|---|---|---|
| 70M | step1000 | 0.837 | 0.948 |
| 70M | step4000 | **0.246** | 0.890 |
| 70M | step143000 | **0.207** | 0.844 |
| 160M | step1000 | 0.853 | 0.950 |
| 160M | step4000 | **0.173** | 0.800 |
| 160M | step143000 | 0.336 | 0.899 |

### Meeting probe — gate_density and day accuracy

| model | step | T=1.0 gd | T=1.5 gd | T=1.0 day_acc | T=1.5 day_acc |
|---|---|---|---|---|---|
| 70M | step1000 | 25.5 ± 5.2 | 28.9 ± 5.5 | 0.47 | nan |
| 70M | step4000 | 23.6 ± 4.3 | 31.4 ± 1.0 | 0.41 | 0.40 |
| 70M | step143000 | 18.2 ± 3.2 | 29.3 ± 1.8 | 0.36 | **0.83** |
| 160M | step1000 | 27.6 ± 0.9 | 29.5 ± 3.0 | 0.34 | nan |
| 160M | step4000 | 18.4 ± 9.0 | 23.9 ± 6.5 | 0.41 | 0.40 |
| 160M | step143000 | 25.1 ± 3.2 | 30.7 ± 1.9 | 0.41 | **1.00** |

At T=2.0 and T=2.5: day_acc is nan for nearly all cells. Template collapse (see Finding 3).

### Findings

#### Finding 1: The fold lowers effective temperature, not the meltdown threshold

At T=1.0, the fold is sharply visible in counting: step1000 models are near-meltdown
(gd≈23-27, cf≈0.85) while post-fold models have deeply committed structure (160M
step4000: gd=6.4, cf=0.173; 70M step143000: gd=8.7, cf=0.207). The step1000 model
behaves as if it were already at high temperature. The fold reduces the model's
effective temperature for a given nominal temperature — post-fold models run colder
under the same sampling conditions.

But the robustness is not unlimited. At T=1.5, all checkpoints converge to gd≈29-31
and cf≈0.85-0.97. The fold advantage is completely erased. T=1.5 is enough to saturate
the gate density regardless of fold state. There is no asymptotic difference between
pre-fold and post-fold behavior at high temperature — only a shift in the threshold
at which meltdown begins.

This is not the qualitative meltdown/escape split that motivated the experiment.
Both pre- and post-fold models melt down at T≥1.5; they differ only in how much
structure they had at T=1.0 to begin with.

#### Finding 2: The meltdown is uniform — no narrative escape in the gate trace

The original conjecture predicted that post-fold models would show a "narrative escape"
signature at high temperature: template spans preserved (long_span_frac > 0) while
content gates rise. The data does not support this. At T≥1.5, long spans collapse for
all models and all checkpoints. clock_frac converges to 0.85-0.97 universally — nearly
every span is short (≤5 tokens). If escape is happening at all, it is not visible in
the gate density or span distribution.

One candidate explanation: the fold geometry provides a strong attractor in the
embedding space at T=1, but temperature acts multiplicatively on the logits, flattening
the geometry-induced peaks along with everything else. The fold doesn't build walls —
it builds a slope, which temperature can wash away.

#### Finding 3: Meeting probe template collapses at T≥1.5 — nan is the signal

At T=2.0 and T=2.5, day_acc is nan for nearly all cells. This means the regex
`Event N was on [Day].` matched nothing in the 150-token generation. The model did
not generate the structural template at all. This is a more severe breakdown than
wrong day names: it is total template abandonment.

For counting, the analogous collapse is that the model generates non-counting text
(numbers, punctuation, or other patterns), explaining why gd saturates at ~30 across
all cells — the H trace sees uniform high surprise, not structured gates.

The meeting probe is more fragile than counting under temperature perturbation. Counting
has a shorter within-line template ("State is N. Incrementing to N+1." — 10 tokens,
highly repetitive). The meeting probe has a 7-token line template with a variable
content token (the day name). The meeting template collapses at lower T.

#### Finding 4: Weak escape signal at T=1.5 in day accuracy

When the meeting template IS maintained at T=1.5 (not nan), the trained models show
better day accuracy than the untrained ones:
- 70M step143000 at T=1.5: day_acc=0.83 (structured_frac=0.40)
- 160M step143000 at T=1.5: day_acc=1.00 in one sample (structured_frac=0.40)
- vs. step1000/step4000 models at T=1.5: day_acc=0.40 or nan

This is the weakest possible version of the escape signal: in the samples where the
model happens to stay on-template, the trained model also tends to stay on-rule.
But the conditionality (on template survival) makes this hard to interpret as evidence
for fold geometry specifically. N=5 is too small to distinguish "fold provides escape"
from "trained model has lower effective temperature at T=1.5."

#### Finding 5: 160M meeting at step143000 has HIGHER gd than step4000 at T=1.0

Unexpectedly, 160M meeting step143000 (gd=25.1, cf=0.857) shows higher gate density
than step4000 (gd=18.4, cf=0.522) at T=1.0. This reverses the counting trend (where
gd decreases monotonically with training). One likely explanation: the fully-trained
160M model generates correct day sequences (rule is learned), which means the day
tokens are no longer surprise peaks — but the remaining uncertainty is spread across
OTHER tokens in the line that the earlier checkpoint kept compressed. Alternatively,
the competing continuation (1-step Markov vs N-indexed rule) creates inter-sample
variance that inflates mean gd. The high sample std at step4000 (±9.0) supports the
variance explanation: some samples find the rule, others don't.

### Interpretation

The meltdown/escape hypothesis is not confirmed. The primary finding is structural:
the fold shifts the model's effective operating temperature downward, making post-fold
models behave as if they're at a colder temperature than they nominally are. But the
meltdown threshold itself is similar for all checkpoints — T≈1.5 saturates the gate
density universally.

If escape exists, it is at most a quantitative effect (slightly better day accuracy
in the rare samples that maintain the template) rather than the qualitative structural
difference hypothesised. Testing this properly would require more samples (N≥20) and
a tighter temperature sweep in the T=1.0–1.5 range, where the fold advantage is
non-zero but high-temperature saturation hasn't yet set in.

### What this leaves open

**Temperature resolution in the T=1.0–1.5 window.** The transition from structured
to meltdown state happens in this range. A sweep at T=1.0, 1.1, 1.2, 1.3, 1.4, 1.5
would localise the meltdown threshold per checkpoint. If post-fold models melt down
at T=1.4 while pre-fold models melt down at T=1.0, that is the escape signal.

**More samples.** N=5 gives high variance on the day_acc signal. The structured_frac
values (0.40 = 2/5 samples structured) are too noisy to conclude much. N=20 would
help, especially in the T=1.1–1.3 range.

**What the model generates when the template fails.** The nan cells contain 150
tokens of non-template text. Inspecting this text would distinguish between (a) random
token streams (meltdown), (b) switch to a different template (the model shifts
registers), or (c) free text that continues the theme without the rigid format
(narrative with implicit structure). The gate trace cannot distinguish these.
