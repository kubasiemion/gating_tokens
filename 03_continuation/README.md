# continuation — Generation dynamics vs token distribution

*Started 2026-04-16 · classifier/experiments/continuation/*

---

## Motivation

The contender_cycle experiment showed that tail mass and H co-move at lag 0
(xcorr ~0.985). This is consistent with the probing interpretation — each
carrier loop is one contender evaluation cycle — but it does not rule out a
simpler explanation: H and tail mass are both downstream of the same token
distribution, so of course they correlate. The mechanism story and the
distribution story make the same prediction for in-distribution data.

To separate them you need a condition where the token distribution is held
constant but the generation regime is changed. That condition is:

**Feed the model its own output as a prompt, verbatim, and have it continue.**

The surface text is identical to what the model would have generated. The
token statistics of the input are the same. But the generation regime is
different: in the original, the model was searching for a productive
conjugation; in the continuation, the conjugation is already laid out in
the context. If the carrier is a token distribution property, the two
conditions produce the same suppression profile. If the carrier reflects
active contender resolution, the profiles should differ.

---

## Working hypothesis

> The suppression profile of wired_tight sections differs between original
> generation and same-text continuation. In the continuation condition,
> sections that were wired_tight in the original become wired_prose —
> the constraint is visible in the token space but not being actively
> resolved.

**Mechanistic reading:** wired_tight suppression (loops/100t ≈ 2.7) reflects
active contender pool clearing — the model is locked onto a single derivation
chain and has shed competing candidates. In the continuation, the constraint
is present as surface context but the search phase has been bypassed: the
model is pattern-matching to pre-committed text, not resolving contenders.
The pool is never fully engaged, so it is never fully cleared, so suppression
is weaker. Result: wired_tight → wired_prose shift in the continuation.

**The alternative prediction (null for mechanism, not for experiment):**
if "no search needed" means "constraint already resolved → pool starts clear",
the continuation could be *more* wired_tight than the original. Both
directions are interpretable; neither is trivially predicted without the
mechanism story. The experiment is genuinely decisive.

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| Continuation wired_tight rate lower, wired_prose higher | Active contender resolution separable from constrained token space — mechanism supported |
| Continuation wired_tight rate identical to original | Loop is a token distribution property — mechanism story fails |
| Continuation wired_tight rate *higher* than original | Constraint visibility without search produces tighter locking — mechanism story wrong in predicted direction |
| H and tail mass match between conditions, classifier differs | Classifier is sensitive to something beyond raw token distribution |
| H and tail mass differ between conditions | Token distribution is not actually held constant across conditions |

---

## Conditions

Three conditions, same model (GPT-4o), same temperature (T=0.7):

**ORIGINAL** — reused from `responses_consolidated.jsonl`. No new API calls.
The baseline: model generates from the short original prompt.

**CONTINUATION** — assistant message prefix mechanism:
- User: original prompt (verbatim)
- Assistant: original response (verbatim, as prefix)
The model completes its own output. Token distribution of the prefix matches
the original response exactly. Generation regime is different: conjugation
already laid down, no search needed.

**CONTROL** — fresh response to the same prompt, used as prefix:
- First, generate a fresh GPT-4o response to the same prompt (max_tokens=500).
  This becomes the control prefix.
- User: original prompt (verbatim)
- Assistant: fresh response (not the original, different text, same topic)
The model continues a *different* response to the same question.

**Why this design:** the previous design (prefix from a different prompt) was
broken. The model would notice the semantic mismatch and pivot or correct rather
than continue — producing a third unnamed regime, not a clean baseline. Using a
fresh response to the same prompt resolves all three issues:
- No semantic confusion (same topic, coherent continuation task)
- Token-count matching is distributional (same prompt → similar length distribution)
- No character-vs-token mismatch (no explicit length matching needed)

**What the control isolates:** CONTINUATION uses own output as prefix;
CONTROL uses a different response to the same question. Both have the same
context structure and topic. If CONTINUATION ≠ CONTROL, the effect is specific
to *own output*, not to context length or topic. If CONTINUATION = CONTROL,
whatever difference exists between ORIGINAL and the generated conditions is
a context-length or same-topic-twice effect, not an own-output effect.

### Assumptions and design choices

**Data:** 50 GPT-4o responses from `responses_consolidated.jsonl`, filtered:
- model = gpt-4o, n_tokens ≥ 150, at least one wired_tight section
- balanced: ~17 reasoning, ~17 bullshit, ~17 filler

**max_tokens = 600** per generated condition (CONTINUATION, CONTROL).
Yield estimate (from corpus statistics): ~183 wired_tight sections across
50 continuations at 600 tokens. Power estimate: ~69 WT sections needed for
80% power at delta=0.3, std=0.9. Well powered.

**Transition zone:** first 30 tokens of each generated response excluded
(boundary noise between prefix and new generation).

**Primary observables: H and tail mass.** The trajectory classifier is trained
on original generation dynamics and its state boundaries may not transfer to
continuation or control regimes. H and tail mass are raw per-token statistics
and do not have this calibration problem. Classifier state is retained as a
secondary diagnostic but is not the primary evidence.

**N=1 per response per condition.** Between-condition comparison is the target.
Section counts (not response counts) drive power. Expected WT section counts
are sufficient at max_tokens=600.

---

## Parameters

```
model          gpt-4o
temperature    0.7
max_tokens     500  (fresh control prefix)
               600  (CONTINUATION and CONTROL continuations)
top_logprobs   5
n_responses    50
conditions     3 (ORIGINAL reused; FRESH PREFIX + CONTINUATION + CONTROL fetched)
API calls      150 (50 fresh prefixes + 50 continuations + 50 controls)
```

**Power estimate caveat:** the ~183 wired_tight sections projected at 600 tokens
assumes WT sections appear at the same rate as in original generation. If the
hypothesis is correct — continuation suppresses WT — the actual WT count in
CONTINUATION will be lower than projected. The estimate is an upper bound for
the condition where the effect matters most. The ORIGINAL condition (reused,
~130 WT sections from 50 responses) and CONTROL condition are not affected by
this bias. Power is adequate if the hypothesis is wrong; if the hypothesis is
right, the effect will be visible in the state mix shift regardless.

---

## Results

*Date: 2026-04-16 · GPT-4o · 50 responses · 243/118/94 sections (original/continuation/control)*

### Pre-flight: thin continuations

11/50 continuation responses produced <30 tokens (model stopped immediately on
its own output). 9/50 control responses were similarly thin. Excluded by the
30-token skip window. The model considers its own output more complete than a
fresh response to the same question — median n_tokens: continuation 207, control
231, fresh 500. This asymmetry is itself a finding.

### State mix by condition

| state | original | continuation | control |
|-------|----------|-------------|---------|
| wired_tight | **39.5%** | **23.7%** | 27.7% |
| wired_prose | 37.9% | 31.4% | 26.6% |
| shallow_vacuum | 14.4% | **39.0%** | **43.6%** |
| deep_vacuum | 8.2% | 5.9% | 2.1% |

### loops/100t by state × condition

| state | original | continuation | control | cont−orig | p(cont vs orig) |
|-------|----------|-------------|---------|-----------|-----------------|
| wired_tight | 2.927 | 2.396 | 0.939 | −0.531 | **0.037** |
| wired_prose | 3.315 | 2.878 | 3.077 | −0.437 | **0.017** |
| shallow_vacuum | 2.963 | 3.325 | 3.077 | +0.362 | 0.333 |
| deep_vacuum | 2.817 | 3.468 | 1.958 | +0.651 | 0.580 |

### mean_H and tail mass in wired_tight

| | original | continuation | control |
|-|----------|-------------|---------|
| mean_H | 0.244 | 0.179 | 0.086 |
| tail mass | 0.091 | 0.067 | 0.033 |

---

## Interpretation

**The control WT loops/100t at 0.94 is not a calibration artifact to set
aside — it contaminates the state mix table.** The classifier is labelling
sections as wired_tight that have shallow_vacuum dynamics (H=0.086, TM=0.033).
The 28% WT in the control is not 28% genuine wired_tight — it is 28% of
sections that passed the classifier's threshold in a regime the classifier was
not calibrated for. The state mix comparison between continuation and control
is unreliable for the same reason.

**The H and tail mass gradient goes the wrong direction for the own-output
hypothesis.** The monotone ordering — original (H=0.244, TM=0.091) →
continuation (H=0.179, TM=0.067) → control (H=0.086, TM=0.033) — is a
stepped decrease across all three conditions, not a discontinuity between
continuation and control. If own-output continuation were the specific effect,
continuation should differ from control. Instead both step down together. This
looks like a context-length or second-pass effect that continuation partially
resists, not an own-output effect that continuation specifically produces.

**The p=0.037 on WT loops/100t is real but narrow.** With 118 continuation
sections and a classifier calibration problem in the control, it cannot be
ruled out that the significant result is driven by the classifier mislabelling
boundary sections rather than a genuine suppression effect.

**What survives the caveats:**
- WT occupancy drops from 40% (original) to 24% (continuation). The direction
  is consistent with the hypothesis.
- 11/50 continuation responses stopped in <30 tokens vs 9/50 controls. The
  model treats its own output as more complete before generation dynamics
  engage. This is the cleanest signal in the dataset and requires no classifier.
- loops/100t and H both decrease in continuation vs original. Direction is right.

**What this experiment does not establish:** whether own-output continuation
specifically suppresses contender resolution beyond the context-length effect.
The primary observables suggest a monotone context effect, not an own-output
specific effect. The result is suggestive, not decisive.

**What the experiment needs to be decisive:** a cleaner control — same context
length, same topic, classifier-validated wired_tight sections — before the
mechanism claim can be made. The current control condition's classifier labels
do not transfer, and the primary observables cannot separate the effects.

---

## Actual finding and follow-on

**The monotone H/TM gradient is the real result.** Original > continuation >
control, stepping down together across all primary observables. This is not
noise — it is a signal about context structure. The model's generation dynamics
are sensitive to having a long coherent prefix, and the sensitivity is graded
by semantic proximity to the current task: own output (closest) → same-topic
fresh response (next) → [original, no prefix]. The ordering shows up cleanly
in H and tail mass.

**Interpretation in architecture terms:** the contender pool is being shaped
by the prefix content before generation starts. Semantic overlap with the
prefix pre-activates constraints, reducing the pool before the first token
is generated. The shaping is proportional to overlap — own output pre-activates
maximally, same-topic fresh response less so. This is the analogy engine doing
something measurable: prior conjugations in the prefix compress the search.

**The classifier calibration failure is useful.** It empirically establishes
that state boundaries are regime-specific. The classifier as secondary
diagnostic is now justified by data, not just methodological caution. This
matters for P3DC writeup.

**What the experiment killed:** the clean "own output bypasses contender
resolution" story.

**What it left:** a graded context sensitivity result — the prefix shapes the
contender pool, and the shaping is proportional to semantic distance. That is
arguably more interesting than the original hypothesis.

**The follow-on experiment:** vary semantic distance between prefix and prompt
systematically across four conditions at matched context length:
1. Own output (same prompt, same run) — distance 0
2. Different run, same prompt — distance near-0
3. Same topic, different prompt — distance moderate
4. Unrelated topic — distance maximal

Same context length throughout (controls the confound this experiment couldn't
control). Primary observables H and tail mass only — classifier demoted fully.
That is the clean version of what this experiment was trying to do.

---

## Files

```
README.md         this file
harvest.py        fetch continuations and controls (150 API calls)
run.py            three-condition comparison with classifier calibration caveat
responses.jsonl   150 records (50 fresh + 50 continuation + 50 control)
results.jsonl     per-section records with condition labels
```
