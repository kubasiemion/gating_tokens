# Gate-token theory of LLM surface entropy

*Developed 2026-05-13 from token-walk inspection and Test 3' results.*

---

## 1. The tick / gate taxonomy

At any position in a generated sequence, tokens fall into one of two classes:

**Tick-tokens** — structurally determined by the format template. H≈0, TM≈0.
No real decision is being made at the surface. "State is [", "]. Incrementing to ["
are clock pulses: the template forces them.

**Gate-tokens** — positions where the internal state must resolve to a surface choice.
H spikes (semantic and/or stylistic alternatives are live). The number token in a
counting groove, the rule choice in the ledger, the next inference step in NAND-3.

The ratio of gates to ticks is a property of the prompt's cognitive load profile.
Counting: nearly all ticks, one gate every ~20 tokens → H_mean ≈ 0.006.
NAND-3: many gates densely packed in the reasoning phase → H_mean much higher.

---

## 2. H_raw is a sparse point process, not a continuous signal

The ribbon (H_raw, H_s, gh) looks like a smooth oscillating signal. It is not.

The underlying object is a **sparse point process**: a sequence of gate-token spikes
on a near-zero tick-token background. The Gaussian smoother (σ_H=4, σ_GH=16.65)
performs kernel density estimation on this spike train, producing a smooth curve.
The smooth "orbital loops" are a rendering artifact of the KDE, not evidence that
the underlying computation is smooth or cyclic.

What is real: the **carrier frequency** — confirmed by Test 3' on unsmoothed H_raw
via FFT permutation test (22/31 entries significant, p<0.05). The period of the
gate-density modulation is a genuine property of the response structure.

The σ slider makes this honest: low σ → spike train; high σ → smooth loop.
Neither is more true. One is the point process, the other is the density estimate.

---

## 3. The carrier is gate-density modulation

The carrier oscillation is not a mysterious process superimposed on generation.
It is the **autocorrelation structure of gate-token density**.

Responses have phases: dense reasoning segments (many gates per tick, semantic forks
close together) alternating with consolidation or transition segments (mostly ticks,
few gates). That alternation, at a characteristic timescale set by the prompt's
argumentative structure, is the carrier.

This unifies two previously separate observations:

- `committed_fraction` measures whether the model sustains a high-gate-density regime
  over time (wired = dense gate clustering; drifting = ticks dominate).
- The carrier measures the **rhythm** of that density — orthogonal to cf level,
  which is why Test 3' found significant carriers at all cf tiers.

The counting groove is significant (z=2.67) but mechanistically different: gates are
strictly periodic (one per template cycle, ~20 tokens), producing a spectral comb,
not a broad semantic carrier.

Why Gemini is less spectrally coherent: likely generates less phase-separated
responses — gates more uniformly distributed rather than clustered into distinct
reasoning bursts. Power smears across FFT bins.

---

## 4. Semantic ambiguity dampens stylistic variance

At any gate-token, the top-5 competitor distribution is always a **mixture** of:
(a) semantically distinct continuations — different moves
(b) stylistic variants of the same semantic act — different surface forms of one move

These are not separable in the logprob readout.

**The dampening**: when genuine semantic branching is present, probability mass
concentrates on the few semantically live alternatives, leaving less budget for
stylistic competition. When the semantic path is trivially obvious (easy/bullshit
mode), freed probability diffuses into stylistic competition.

Predictions:
- Hard gate: steep competitor distribution — one dominant semantic choice + cliff
- Easy mode gate: flat competitor distribution — several roughly equal stylistic synonyms
- H in easy mode is *stylistic H* (spread across "four"/"4"/" 4"/"04")
- H in hard mode is *semantic H* ("increases" vs "decreases")
  Same H value; completely different information content.
- TM in easy mode: low — all stylistic variants visible in top-5, nothing meaningful in tail
- TM at a hard gate: potentially high — semantic alternatives may not fit in top-5

The competitor bar chart shape in the position inspector is a direct observable:
wired responses should show steeper cliffs; bullshit responses, gentler slopes.

---

## 5. TM patches are active resolution intervals, not local uncertainty

**TM at a tick-token** — if TM is elevated between gates, the model is partially
resolving the next gate while still emitting tick-tokens. The surface is forced by
the template; the internal computation is already evaluating the upcoming semantic
choice and that evaluation bleeds into the tail distribution.

TM patches are therefore **look-ahead resolution intervals**, not uncertainty about
the tick itself. The patch is the decision process; the gate-token is its surface
announcement.

---

## 6. Preemptive tail cleansing: template look-ahead

Observation (from token-walk inspection): TM drops ~8 tokens *before* a gate-token.
The tail is being cleansed in advance of the semantically loaded position.

**Mechanism**: when generating tick-token at position *t*, the attention stack sees
the partial template already in context and can extrapolate its periodicity. The next
gate is at *t+k* with near-certainty (k ≈ 8 for the counting template — approximately
the tick-token span between successive gates). The gate position is implicit in the
current context via pattern-matching, not mystical look-ahead.

During those k tick-tokens the model resolves its semantic commitment. This resolution
shows as progressive tail contraction: probability moves from the hidden tail into
the top-5 (or concentrates on a single token). By the time the gate-token is reached,
the decision is already made; the surface token is the announcement.

**Corollary**: the cleansing window length is prompt-specific — proportional to the
template's tick-token span between gates. Shorter spans → shorter window. Overlapping
windows (dense gates) → sustained TM elevation without discrete patches.
Testable directly in the notebook by comparing prompts with different tick/gate ratios.

**Full picture** (no unexplained steps):

```
template structure
  → predictable gate positions (via context pattern-matching)
    → look-ahead resolution during tick-token generation
      → preemptive tail cleansing (TM patch = resolution interval)
        → gate-token emitted as surface announcement of a pre-made decision
```

---

## 7. Summary: what each observable measures

| Observable | What it actually measures |
|---|---|
| H_raw spike | Gate-token: semantic and/or stylistic competition at surface |
| H_s / gh smooth curve | KDE of gate-density (Gaussian artifact, not underlying dynamics) |
| Carrier frequency | Rhythmic modulation of gate-density (argumentative phase structure) |
| TM patch | Look-ahead resolution interval preceding a gate-token |
| TM at tick-token | Degree of preemptive commitment to upcoming gate |
| `committed_fraction` | Fraction of time in sustained high-gate-density regime |
| Competitor distribution shape | Hard gate (steep) vs. stylistic fork (flat) |
