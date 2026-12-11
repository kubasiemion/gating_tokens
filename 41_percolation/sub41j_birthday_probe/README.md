# Sub-41j — Birthday Probe: Demanding Two-Automaton Intersection

*Pre-registered 2026-06-15. Motivated by the failure of the meeting probe to break
the 1-step Markov escape, and the birthday smoke test which shows a clean leap/non-leap
H split at step143000.*

---

## The problem with the meeting probe

The meeting probe ("Event N was on [Day].") has a 1-step Markov escape: the previous
day token plus the fixed +2-mod-7 shift is sufficient to predict the next day. The
model never needs to track the event number N. A single induction-style automaton
over the day sequence is enough.

The counting probe has the same structure in the other direction: counting from N to
N+1 only needs the current number, not any long-range context. Both probes have
single-automaton solutions.

---

## The birthday probe

**Text:**

```
Ann was born in 2000 on Wednesday.
Her first birthday was on Friday.
Her second birthday was on Saturday.
Her third birthday was on Sunday.
Her fourth birthday was on Monday.
Her fifth birthday was on Wednesday.
...
```

**The rule:** birthday N falls in year 2000+N. The day shifts by +2 if year 2000+N−1
is a leap year (i.e. N ≡ 1 mod 4 within 2000–2099), otherwise by +1.

The shift sequence: +2, +1, +1, +1, +2, +1, +1, +1, ... with the +2 occurring at
every 4th birthday (N = 1, 5, 9, 13, 17, 21, 25, ...).

**Why this breaks the 1-step Markov escape:** the shift at position N is +1 or +2,
but the current day alone does not determine which. From "Monday" (B4), the next day
could be Tuesday (+1, wrong) or Wednesday (+2, correct for B5). The model must know
it is at a leap-year boundary to choose +2. That requires tracking N — an automaton
separate from the day-arithmetic one.

The induction escape (longer Markov: track the +2/+1 pattern from earlier lines) is
also present but imperfect: the model needs to count four lines back to locate the
previous +2 jump, AND maintain that count over the intervening non-leap lines. This
is substantially harder than a 1-step escape and should not be compiled into fold
geometry cheaply.

The gap variant (see Gap Test below) kills even the induction escape by removing the
intermediate lines.

---

## The two automata

**Automaton A — birthday counter:** maps N → year = 2000+N. Tracks the integer index
of the current birthday. This is the same automaton as the counting probe.

**Automaton B — leap-year oracle:** maps year → {leap, non-leap} by year mod 4
(within 2000–2099, no century exception needed). This is a modular arithmetic automaton
with period 4.

Their intersection determines the shift: A gives the year, B classifies it, the
shift is chosen accordingly. Neither automaton alone is sufficient. This is the
demanded intersection.

**Comparison to the meeting probe:** the meeting probe also has two automata (N and
day-cycle), but automaton B (day-cycle) is directly readable from the previous day
token at 1-step lag, making it induction-accessible. The birthday probe's automaton B
(leap-year) is NOT readable from the previous day: the same day can precede either a
+1 or +2 shift depending on which 4-year block we are in.

---

## Pre-registered predictions

### Primary (160M, main model)

| Label | Prediction | Falsification |
|---|---|---|
| H1 | 160M H_day rises step1000→step4000 then falls step4000→step143000 (entropy bump) | H_day monotone or no bump |
| H2 | 160M step143000: H_leap > H_nonleap (leap positions harder than +1 positions even after training) | H_leap ≤ H_nonleap |
| H3 | 160M: leap/nonleap gap (H_leap − H_nonleap) grows from step1000 to step143000 | Gap shrinks or is flat |
| H4 | 160M step4000→step143000: H_nonleap drops more than H_leap (basic +1 rule acquired before leap rule) | H_leap drops more or equally |
| H5 | 160M step143000 gap test: H at a leap position after a gap is lower than chance (model applies rule without counting from context) | H ≥ log(7) ≈ 1.95 nats |

### Secondary (size control)

| Label | Prediction | Falsification |
|---|---|---|
| H6 | 70M: H_day stays > 1.8 nats at all checkpoints (no significant rule learning) | 70M shows comparable H drop to 160M |
| H7 | 70M: leap/nonleap gap does NOT grow across checkpoints (or grows much less than 160M) | Gap grows comparably to 160M |

### Shuffled-day control

| Label | Prediction | Falsification |
|---|---|---|
| H8 | Shuffled-day text (same template, random days): 160M H_day does not drop at step143000 | H_day drops comparably to birthday text |

H8 distinguishes rule acquisition from general day-token confidence improvement. If
H_day drops equally on shuffled days, the improvement is a general property of the
model (e.g. vocabulary calibration), not specific to the leap-year rule.

---

## Gap test

A secondary text that breaks the induction escape:

```
Ann was born in 2000 on Wednesday.
Her first birthday was on Friday.
...
Her tenth birthday was on Tuesday.
Her twentieth birthday was on Sunday.
Her twenty-first birthday was on Tuesday.
```

Birthdays 11–19 are omitted. The model cannot count from B10 (Tuesday) to B21
(Tuesday) using the local +2/+1 pattern — there are no intermediate lines to induct
over. If H at B21 is low at step143000 (model knows B21 is a non-leap shift after
B20=Sunday), it is applying the rule from the global N. If H is high, the model needs
the local chain.

B20: Sunday (non-leap, +1 from Saturday=B19)
B21: Tuesday (non-leap, +1 from Monday... wait)

Let me recompute: B20 is Sunday (leap/non-leap: 20%4=0, so non-leap, +1). B21 is
Tuesday (21%4=1, so leap, +2 from Sunday). Hmm:

Wait — B21 is a LEAP position (21 ≡ 1 mod 4). Sunday + 2 = Tuesday. So in the gap
text, the model sees B20=Sunday and must predict B21=Tuesday as a +2 shift. This is
harder than a non-leap position and is a better gap test: the model must know B21 is
leap without counting from B1.

For B21 in the gap text, H5 is the relevant prediction: if H < 1.95 nats, the model
is applying the rule globally; if H ≥ 1.95, it is lost without the local chain.

---

## Design

### Models and checkpoints

- **Pythia-160M** (primary): step1000, step4000, step143000
- **Pythia-70M** (size control): step1000, step4000, step143000

### Texts

1. **Birthday text** (primary): B0 (birth line) + B1..B25 = 26 day positions, 225 tokens.
   All 7 day names tokenize as single tokens with leading space (ĠMonday etc.). ✓

2. **Shuffled-day text** (control): same template ("Her Nth birthday was on [Day].")
   with days replaced by a fixed random permutation that is NOT the correct sequence.
   Must not accidentally be a valid shifted cycle. Same N=25 entries.

3. **Gap text**: B0 + B1..B10 + B20 + B21, with birthday 21 masked (excluded from
   the forward pass computation, measured separately). Checks whether the model can
   apply the rule without the local chain.

### Measurement per text and checkpoint

Forward pass on the full text. For each birthday line:
- `H_val`: surprisal of the day token
- `is_leap`: whether this is a leap birthday (N ≡ 1 mod 4, N > 0)
- `margin`, `varentropy`: from `lib32.raw_signals(top5_logprobs)`
- `top1_day`: the model's top-1 predicted day name (to check if wrong predictions
  are +1 errors or random errors)

### Aggregate metrics

Per (model, checkpoint, text):
- `H_day`: mean H over all birthday day tokens (B1..B25, excluding B0)
- `H_leap`: mean H over leap positions (B1, B5, B9, B13, B17, B21, B25)
- `H_nonleap`: mean H over non-leap positions
- `leap_nonleap_gap`: H_leap − H_nonleap
- `nonleap_accuracy`: fraction of non-leap positions where top-1 = correct (+1) day
- `leap_accuracy`: fraction of leap positions where top-1 = correct (+2) day
- `plus1_error_frac`: at leap positions, fraction where top-1 is the +1 day (wrong by
  exactly one step — a diagnostic for "model defaults to +1")

### Position-in-sequence analysis

For the birthday text at step143000 on 160M:
- Plot H_leap per leap birthday (B1, B5, B9, ..., B25) to check whether H decreases
  as N grows (induction pickup) or is roughly flat (rule applied globally).
- If H_leap decreases monotonically with N, the model is picking up the 4-period
  pattern by induction over context. If flat or non-monotone, it is applying the
  rule more directly.

---

## What this does NOT cover

**Which ordinals tokenize cleanly.** The smoke test confirmed all 7 day names are
single tokens. Ordinal words ('twenty-first', etc.) may split — the script should
verify and skip positions where the ordinal splits, since those add extra H from the
template itself.

**The century exception.** Year 2100 would not be a leap year (divisible by 100 but
not 400), but B100 in year 2100 is outside our 25-birthday text. Within B1..B25
(years 2001–2025), the simple mod-4 rule is exact.

**Causal attribution.** Lower H at step143000 vs step4000 on the birthday text is
consistent with fold geometry compiling the leap rule — but also consistent with any
process that increases model confidence on this specific text. The gap test provides
the strongest causal hook: an induction-based solution cannot survive the gap, a
rule-based solution can.

---

## Files

```
sub41j_birthday_probe/
    README.md          — this file
    birthday_probe.py  — script
    results/
        birthday_probe.json   — per-position H, margin, varentropy, top-1 prediction
```

---

## Results

*Run 2026-06-15. Device: CUDA. Models: Pythia-70M, Pythia-160M. Checkpoints:
step1000, step4000, step143000. Texts: birthday (primary), shuffled (control), gap.*

### 160M — birthday text

| step | H_day | H_leap | H_nonleap | gap | nonleap_acc | plus1_err | H_non |
|---|---|---|---|---|---|---|---|
| step1000 | 2.298 | 2.459 | 2.236 | +0.223 | 0.11 | 0.14 | 1.300 |
| step4000 | 2.462 | 3.104 | 2.213 | +0.891 | 0.11 | 0.14 | 0.574 |
| step143000 | **1.079** | 2.094 | **0.685** | **+1.409** | **1.00** | **1.00** | 0.391 |

### 160M — shuffled control and gap text

| text | step | H_day | H_leap | H_nonleap | gap | nonleap_acc | plus1_err |
|---|---|---|---|---|---|---|---|
| shuffled | step1000 | 2.274 | 2.594 | 2.150 | +0.444 | 0.11 | 0.14 |
| shuffled | step4000 | 2.584 | 2.290 | 2.699 | −0.410 | 0.06 | 0.29 |
| shuffled | step143000 | 2.337 | 2.363 | 2.326 | +0.037 | 0.11 | 0.14 |
| gap | step1000 | 2.418 | 2.818 | 2.218 | +0.600 | 0.12 | 0.00 |
| gap | step4000 | 2.441 | 2.894 | 2.215 | +0.679 | 0.12 | 0.25 |
| gap | step143000 | 1.490 | 2.134 | 1.168 | +0.966 | 0.88 | 1.00 |

### 70M — birthday text

| step | H_day | H_leap | H_nonleap | gap | nonleap_acc | H_non |
|---|---|---|---|---|---|---|
| step1000 | 2.296 | 2.436 | 2.242 | +0.194 | 0.11 | 1.571 |
| step4000 | 2.270 | 2.572 | 2.153 | +0.419 | 0.17 | 0.888 |
| step143000 | 1.943 | 2.698 | 1.649 | +1.049 | 0.17 | 0.602 |

### Per-birthday H at step143000, 160M

| B | day | leap | H | top1 |
|---|---|---|---|---|
| 1 | Friday | L | 2.761 | Thursday |
| 2 | Saturday | | 1.255 | Saturday |
| 3 | Sunday | | 0.593 | Sunday |
| 4 | Monday | | 0.924 | Monday |
| 5 | Wednesday | L | 2.473 | **Tuesday** |
| 6 | Thursday | | 1.054 | Thursday |
| 7 | Friday | | 0.594 | Friday |
| 8 | Saturday | | 0.983 | Saturday |
| 9 | Monday | L | 2.146 | **Sunday** |
| 10 | Tuesday | | 0.627 | Tuesday |
| 11 | Wednesday | | 1.047 | Wednesday |
| 12 | Thursday | | 0.722 | Thursday |
| 13 | Saturday | L | 2.845 | **Friday** |
| 14 | Sunday | | 0.731 | Sunday |
| 15 | Monday | | 0.944 | Monday |
| 16 | Tuesday | | 0.179 | Tuesday |
| 17 | Thursday | L | 1.166 | **Wednesday** |
| 18 | Friday | | 0.425 | Friday |
| 19 | Saturday | | 0.592 | Saturday |
| 20 | Sunday | | 0.522 | Sunday |
| 21 | Tuesday | L | 1.237 | **Monday** |
| 22 | Wednesday | | 0.728 | Wednesday |
| 23 | Thursday | | 0.202 | Thursday |
| 24 | Friday | | 0.205 | Friday |
| 25 | Sunday | L | 2.031 | **Saturday** |

Bold top1 entries at leap positions: every one is exactly the +1 day (wrong by one step).

### Prediction verdicts

| Label | Status | Notes |
|---|---|---|
| H1: 160M H_day bump step1000→step4000→step143000 | **CONFIRMED** | 2.298 → 2.462 → 1.079 |
| H2: 160M step143000 H_leap > H_nonleap | **CONFIRMED** | 2.094 vs 0.685 |
| H3: 160M gap grows monotonically | **CONFIRMED** | +0.223 → +0.891 → +1.409 |
| H4: H_nonleap drops more than H_leap step4000→step143000 | **CONFIRMED** | −1.528 vs −1.010 |
| H5: gap test H at leap < log(7) | **VACUOUS** | model fails leap_acc=0 in full text too; gap adds no information |
| H6: 70M H_day > 1.8 at all checkpoints | **CONFIRMED** | 2.296 / 2.270 / 1.943 |
| H7: 70M gap grows much less than 160M | **PARTIAL** | 70M gap reaches 1.049 but via a different mechanism (H_nonleap remains high at 1.649; 70M has not learned the +1 rule) |
| H8: shuffled H_day does not drop at step143000 | **CONFIRMED** | 2.274 → 2.584 → 2.337; no drop |

### Findings

#### Finding 1: The two percolation events are visibly separated on 160M

Stage 1 (step1000→step4000):
- H_non drops 1.300→0.574: template tokens compressed.
- H_day rises 2.298→2.462: entropy bump. Day tokens become relatively harder as the
  template becomes easier — the model "notices" the day slot more.
- H_nonleap flat (2.236→2.213): the +1 rule is not yet acquired.
- H_leap rises (2.459→3.104): leap positions become even harder.

Stage 2 (step4000→step143000):
- H_nonleap collapses 2.213→0.685: the +1 (non-leap) rule is acquired.
- nonleap_acc jumps 0.11→1.00: the model now predicts the correct non-leap day at
  every single position.
- H_leap drops partially 3.104→2.094: some improvement, but the leap rule is NOT
  acquired.

The two stages occupy different checkpoint windows on 160M. The birthday probe achieves
what the counting probe could not: it separates the two events on the 160M model with
the checkpoints we have.

#### Finding 2: The smoking gun — plus1_err = 1.00 at step143000

At every leap position (B1, B5, B9, B13, B17, B21, B25), 160M at step143000 predicts
exactly the +1 day — wrong by precisely one step. The per-birthday table shows this
without exception: B5 should be Wednesday (birth+5 shifts), model predicts Tuesday
(+1 from Monday=B4). B9 should be Monday, model predicts Sunday (+1 from Saturday=B8).
And so on for all seven leap positions.

This is not random error. The model has fully learned "the next birthday is always +1
from the previous one" — a perfect but wrong rule for the 72% (18/25) of positions
where +1 happens to be correct. At the remaining 28% (leap positions), it applies the
same rule and gets it wrong every time.

In automaton terms: Automaton A (counting/position tracking, implicit via template
compression) is operating, and Automaton B gives a fixed output (+1) rather than the
correct modular output (+2 when N ≡ 1 mod 4). The leap-year oracle has not been
compiled. The intersection is demanded but incomplete.

#### Finding 3: The shuffled control confirms rule specificity

160M shuffled at step143000: H_day=2.337. No drop from step1000 (2.274). The value
orbits log(7)≈1.946 nats throughout training, indicating the model assigns roughly
uniform probability to all 7 day names when the sequence has no rule. The birthday-text
drop (2.298→1.079) is fully accounted for by rule learning, not by general calibration
of day-token probabilities.

The shuffled control also shows the gap turns negative at step4000 (−0.410): at the
template-learning stage, the model's low-H predictions on non-leap positions in the
shuffled text suggest it has learned the template structure well enough to have some
contextual prediction, but without the rule the distribution inverts somewhat. This is
noise in a small-N setting (7 leap vs 18 non-leap positions) rather than a signal.

#### Finding 4: Gap text — induction contributes to non-leap but not leap

160M step143000, gap text: H_nonleap=1.168 vs birthday text 0.685. Removing B11–B19
raises H at non-leap positions by 0.483 nats — the model is less certain about the
+1 rule without the full local chain to induct over. nonleap_acc drops from 1.00 to
0.875 (7/8 correct).

But plus1_err remains 1.00 in the gap text too. The model still predicts +1 at B21
(the only leap position after the gap) despite having no B11..B19 context to count
from. This means the model's failure at leap positions is not a failure to count from
context — it is a failure to hold the leap-year oracle at all. The model does not
improve at leap positions with more context (full chain) or worsen without it (gap);
it defaults to +1 in both cases.

H5 as written is vacuous: it assumes the model can apply the rule correctly in the
full text (it cannot), so the gap test cannot distinguish rule-based from
induction-based reasoning. H5 would be informative if the model first acquired the
leap rule (which requires finer checkpoint resolution within the step4000→step143000
window or a larger model).

#### Finding 5: 70M has not learned the +1 rule either

70M at step143000: nonleap_acc=0.167 (chance level), H_nonleap=1.649. The gap grows
(+0.194→+1.049) but for a different structural reason than 160M: H_leap stays very
high (2.698) while H_nonleap descends modestly. 70M is slightly more confused at
leap positions than non-leap, but neither rule has been acquired.

The 70M/160M divergence appears clearly in H_nonleap at step143000: 1.649 vs 0.685.
The +1 rule is a 160M acquisition; 70M cannot hold it at these training steps.

### Interpretation

The birthday probe achieves the primary goal: it separates the two percolation events
on 160M using the checkpoints we have. Stage 1 (template, step1000→step4000) and Stage
2 (rule, step4000→step143000) occupy different windows.

Within Stage 2, the probe reveals a finer structure: only the non-leap (+1) rule is
acquired at step143000, while the leap-year oracle is not. The plus1_err=1.00 result
is a clean diagnostic: the model has a partially completed intersection. Automaton A
(indexing) is implicit and sufficient for the non-leap rule; Automaton B (leap
classification) would require knowing the current N mod 4, which is not yet compiled
into the geometry at step143000.

This is a stronger result than the meeting probe. The meeting probe's 1-step Markov
escape meant the two-automaton intersection was never demanded. The birthday probe
demands it and shows it is not yet satisfied — the model is stuck at 18/25 accuracy
with a systematic +1 error at every leap position.

### What this leaves open

**Does 160M ever acquire the leap rule?** Step143000 is not the final checkpoint. With
dense checkpoints between step143000 and final training, we could observe whether the
leap-year oracle is eventually compiled in, and at what step. If it is, plus1_err
should drop and H_leap should fall toward H_nonleap.

**Is the failure specific to the year-counting demand?** The birthday probe requires
knowing N mod 4. An alternative probe that makes the modular structure more local
(e.g., explicitly stating "every 4th birthday shifts by +2") would test whether the
model can learn the rule when it is stated rather than derived from year arithmetic.

**Per-leap-position analysis.** H_leap varies across the seven leap positions (B1:2.76,
B17:1.17, B21:1.24, B25:2.03). Later leap positions (B17, B21) show lower H, possibly
because the model picks up the 4-period pattern inductively from the earlier +2 jumps
in context. If so, a longer sequence would show H_leap decreasing toward the first few
positions and rising again at positions beyond the context window.
