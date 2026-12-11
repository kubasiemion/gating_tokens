# carrier_freq/sentence_phase — Phase locking of carrier cycle to sentence boundaries

*Started 2026-04-16 · classifier/experiments/carrier_freq/sentence_phase/*

---

## Question

The carrier frequency is ~3.0 loops per 100 tokens, ~33 tokens per cycle —
approximately the length of one or two sentences. Is the cycle phase-locked to
sentence structure? And does that relationship change across committed and
uncommitted states?

**Predictions:**
1. H troughs coincide with sentence boundaries (full stops)
2. Longer sentences produce larger entropy excursions (bigger orbits)
3. Phase locking is strongest in uncommitted states; weakest in committed ones

---

## Method

EN responses from the crosslingual corpus (49 responses, ~450 tokens each).
Token strings recovered via `tiktoken` (verified 1:1 alignment with logprob array).
Sentence boundaries identified by full-stop tokens (`.`, `?`, `!`), common
abbreviation false positives filtered.

H signal smoothed with σ=4. Carrier troughs found as local minima of H_s
(prominence > 0.05). Each full stop assigned a phase in [0,1] relative to the
surrounding trough pair (0 = just after trough, 1 = just before next trough).

State classification via `TrajectoryClassifier` + `CombinedPrototypeClassifier`.
Each sentence assigned the majority state of its tokens.

---

## Results

### Q1 — Do full stops coincide with H troughs?

| state | H at stop | H at other | p (stop < other) |
|---|---|---|---|
| **all** | 0.433 | 0.417 | 0.988 (not lower) |
| wired_tight | 0.263 | 0.211 | 1.000 (higher!) |
| wired_prose | 0.412 | 0.416 | 0.264 (flat) |
| shallow_vacuum | 0.562 | 0.610 | **0.0004** (lower) |
| deep_vacuum | 0.697 | 0.738 | **0.050** (lower) |

**The result inverts by state.** In uncommitted states, full stops are genuine
resolution moments — entropy is lower at the period than in the surrounding text.
In wired_tight, full stops are *above* the local mean — committed reasoning
navigates logic, not grammar; punctuation is an uncertain interruption, not a
landing.

### Q1b — Where in the carrier cycle do full stops land?

Phase clustering in the [0.75–1.0] window (just before trough), excess over
the uniform expectation of 0.25:

| state | frac [0.75–1.0] | excess | n stops |
|---|---|---|---|
| wired_tight | 0.304 | +22% | 181 |
| wired_prose | 0.334 | +34% | 302 |
| shallow_vacuum | 0.373 | +49% | 166 |
| deep_vacuum | 0.429 | +72% | 56 |

**Phase locking increases monotonically with uncommittedness.** In deep_vacuum,
43% of full stops land in the final quarter of the carrier cycle — nearly 2×
uniform. In wired_tight the signal is present but weak. The sentence is the
primary organizing unit of uncommitted generation; in committed reasoning, the
carrier cycle is driven by logical structure and sentences fall wherever they fall.

Full stops precede the trough, not coincide with it. The period is the top of
the descent; the trough is the onset of the next sentence's commitment.

![phase histogram](sentence_phase_hist.png)

### Q2 — Do longer sentences have larger orbits?

| state | r(length, H_range) | p | mean length | mean H_range |
|---|---|---|---|---|
| all | 0.442 | 1.2e-33 | 29.1 tok | 0.333 |
| wired_tight | **0.506** | 1.1e-12 | **36.4 tok** | 0.300 |
| wired_prose | **0.620** | 2.6e-31 | 26.4 tok | 0.324 |
| shallow_vacuum | 0.350 | 4.9e-6 | 26.3 tok | 0.365 |
| deep_vacuum | **0.645** | 4.6e-8 | 28.4 tok | 0.388 |

The amplitude-length correlation holds in every state. But two things are
notable:

1. **wired_tight has the longest sentences** (36 tok mean) with the *smallest*
   orbit (H_range=0.300). Committed reasoning sustains long complex sentences
   without entropy expanding — the model holds the constraint window open for
   a long derivation without losing coherence. Length and amplitude decouple:
   you can have long sentences with tight orbits if the commitment is strong.

2. **Orbit size baseline increases with uncommittedness** — deep_vacuum sentences
   produce H_range=0.388 on average vs 0.300 in wired_tight, at similar lengths.
   The baseline amplitude is set by the state; the slope of length→amplitude
   is the within-state relationship.

![sentence length vs orbit](sentence_length_orbit.png)

### Q3 — Trough depths by state

| state | H at trough | H mean | depth below mean |
|---|---|---|---|
| wired_tight | 0.119 | 0.211 | 0.092 |
| wired_prose | 0.284 | 0.416 | 0.133 |
| shallow_vacuum | 0.449 | 0.610 | 0.161 |
| deep_vacuum | 0.560 | 0.738 | 0.178 |

Trough depth increases with uncommittedness. Commitment events are more dramatic
when they emerge from a more chaotic background — the H drop into a wired_tight
trough inside a deep_vacuum section is larger than a trough within an already
committed sequence.

---

## Interpretation

**The sentence is the orbit — but only in free generation.**

In uncommitted states (shallow and deep vacuum), the carrier cycle is
sentence-organized: full stops are genuine resolution moments (H below local
mean), and they phase-lock to the carrier trough with ~50–70% excess. The model
cycles through commitment-units that correspond to sentences. The sentence
boundary is where entropy resolves and the next commitment begins.

In wired_tight, this relationship breaks. Full stops are uncertain (H above
mean); phase locking is weak. The carrier cycle is still present — the troughs
are real and deep — but they are driven by logical constraint resolution, not
sentence endings. A mathematical derivation may complete its entropy cycle
mid-sentence; the period lands wherever the grammar requires, not where the
logic resolves.

**The cycle is:**
> commit → unfold → resolve → commit

In free generation, *resolve* and *sentence end* are nearly the same event.
In committed reasoning, they are decoupled.

**The hidden meaning of a sentence (revised):** a sentence in uncommitted text
*is* a constraint commitment cycle — the model enters it not knowing how it will
end, builds entropy through the middle, and resolves at the period. In committed
text, the sentence is a grammatical container for a logical unit that has its own
resolution rhythm, independent of punctuation.

**The amplitude finding:** long sentences produce wide orbits everywhere, but
the baseline orbit size is set by the state. wired_tight can sustain long
sentences with tight orbits — commitment suppresses amplitude even when the
derivation chain is long. This separates sentence length (a grammatical property)
from orbit amplitude (a constraint property): they correlate within state but
their intercepts differ across states by the commitment level.

---

## Files

```
README.md                    this file
run.py                       compute phase alignment and sentence-length correlations,
                             split by committed/uncommitted state
plot.py                      generate figures (full corpus only)
sentence_phase_hist.png      full stop phase distribution within carrier cycle
sentence_length_orbit.png    sentence length vs H range (orbit amplitude)
```
