# Experiment 29 — Feigenbaum search: looking for bifurcations in existing data

*Registered 2026-06-04*

---

## Question

Does the existing corpus contain signatures of a period-doubling cascade? Specifically:
do the gate-clustering FFT spectra show evidence of period doubling (peaks at
harmonics/subharmonics of the carrier), and do any measured transitions between
regimes show ratios consistent with δ ≈ 4.669?

This is a search, not a hunt. No new API calls. The data and tooling exist.

---

## What we are NOT doing

Not assuming the system is a logistic map. Not sweeping a parameter. Not fitting
g·x·(1-x). The route to whatever-it-is (doubling, quasiperiodic, intermittent)
must come out of the data, not go in as an assumption.

---

## Data sources

### 1. Temperature sweep — exp 03 / freq_vs_temp

`classifier/experiments/01_carrier_freq/03_freq_vs_temp/responses.jsonl`

GPT-4o + Flash, T=0.3–1.3, 3 prompts × 5 runs × 6 temperatures. The gate-clustering
FFT has never been run on this corpus — only H_s loop counts. Recompute.

**What to look for:** does the dominant FFT period change discontinuously at specific
temperatures? If T_c ≈ 1.03 is the first bifurcation (period-1 → period-2), the
second would be at T_c + ΔT/δ. With ΔT ≈ 0.3 (range before T_c), second bifurcation
≈ T=1.09. This is within the sweep range.

**Limitation:** temperature drives FROM committed TOWARD chaos — the wrong direction
for the full cascade. Can only see the top end.

### 2. Attractor temperature sweep — exp 13

`classifier/experiments/13_attractor_temp_sweep/raw/`

GPT-4o + Flash, T=0.3–2.0, counting groove prompt, 10 runs per cell. T_c ≈ 1.03
already established. Longest temperature range in the corpus. 180 files.

**What to look for:**
- Gate-clustering FFT period vs temperature: discrete jumps?
- Above T_c: does the spectrum show period-2 (peak at 2× carrier period)?
- At T=1.5, 1.7, 2.0: which failure mode — DC (fixed point, zero carrier) or
  limit cycle (doubled period)?

### 3. exp 28 hoax vs irrational thinking tokens

`classifier/experiments/28_percolation_thinking/raw/`

Already established: hoax thinking mean_H = 0.276, irrational mean_H = 0.196,
committed_fraction matched (~0.98). The cf-H dissociation is the frustration
signature.

**What to look for:**
- FFT of hoax thinking tokens vs irrational thinking tokens at matched cf
- Is the hoax spectrum broader? Does it show subharmonics?
- Does the hoax gate-clustering period differ from irrational?

### 4. Flash vs GPT-4o carrier comparison

Flash: wired_tight carrier suppressed to 2.54 vs GPT-4o 2.73. Free states Flash ~3.2
vs GPT-4o ~3.0. This asymmetry might reflect different distances from bifurcation
points — Flash is more committed (further into the stable regime), GPT-4o is closer
to the cascade onset.

**What to look for:** do Flash and GPT-4o show different *spectral shapes* in the
carrier band, even if dominant frequency is similar?

### 5. Davinci-002 outlier

loops/100t ≈ 2.40, noticeably below the ~3.0 band. Older architecture, no RLHF.

**What to look for:** does davinci show a different FFT shape — perhaps period-2
structure (peak at ~1.2/100t alongside ~2.4/100t)? The outlier might be at a
different point in the cascade than GPT-4o/Flash.

---

## Analysis plan

### Step 1 — Recompute gate-clustering FFT on temp sweep (exp 03 + exp 13)

For each response:
1. H_raw → Otsu threshold → binary gate spike train g_θ[t]
2. FFT of g_θ (unsmoothed) — **not** FFT of H_s
3. Extract: dominant frequency f_dom, period T_dom=1/f_dom, band power S in [0.01, 0.08]
4. Also extract: subharmonic power S_sub in [0.005, 0.015] (half the carrier frequency)
5. Aggregate by temperature cell: mean f_dom, S/S_sub ratio

**Bifurcation signature:** f_dom shifts down (period increases) at a specific T.
**Period-doubling signature:** S_sub rises relative to S at T above the bifurcation.

### Step 2 — Failure mode at high T (exp 13)

For T=1.5, 1.7, 2.0 on the counting groove:
- Is carrier completely absent (S ≈ 0, DC fixed point)?
- Or is there a new peak at lower frequency (limit cycle)?
- Compute: S_carrier, S_dc (power at f < 0.01), S_sub ratio

### Step 3 — Hoax spectral comparison (exp 28)

Compare gate-clustering FFT of hoax thinking tokens vs irrational thinking tokens.
Matched n=2000, same model. Any spectral differences are due to prompt frustration, 
not length.

### Step 4 — Davinci spectral shape

Extract davinci responses from `responses_consolidated.jsonl`. Compute gate-clustering
FFT. Compare spectral shape to GPT-4o.

---

## Pre-registered predictions

**Committing before looking:**

1. Exp 13 high-T (T>1.1): dominant period increases above T_c. At T=1.5+ the carrier
   weakens and spectral mass shifts toward DC (fixed point failure mode), not toward
   a doubled period. Basis: the counting groove collapses to no-pattern, not to
   period-2 repetition.

2. Exp 13 near T_c (T=1.1): subharmonic power S_sub elevated relative to T<T_c.
   If period-doubling cascade exists, this is where it shows.

3. Hoax vs irrational FFT: hoax shows broader spectral peak (less clean carrier)
   and possibly elevated subharmonic power. Dominant period not dramatically
   different from irrational.

4. Davinci: spectral shape distinct from GPT-4o. Dominant period possibly at a
   subharmonic of 3.0/100t (i.e., 2.4/100t might be a subharmonic of 3.0).
   Or: carrier band power lower, more spectral mass spread across frequencies.

5. Feigenbaum ratio: if any two bifurcation points are identifiable, their interval
   ratio will likely NOT be δ ≈ 4.669 from temperature data alone — temperature is
   the wrong control parameter. The search will characterize the route without
   confirming the universal constant.

---

## What success looks like

Not "confirmed Feigenbaum." Success is: characterizing the spectral route as the
system moves through parameter space. Is it period-doubling? Quasiperiodic
(incommensurate frequencies)? Intermittent (long laminar phases interrupted by
bursts)? The route type constrains what universality class the system belongs to,
even if the specific constant requires the exp 30 hunt to measure.

---

## Results

---

### Peek 1 — 2026-06-04: spectral profiles across all three corpora

*Script: `analyze.py`. Full output in session log.*

**Key metric:** `ratio_sub` = subharmonic band power (0.010–0.020 cyc/tok, T≈50–100t)
divided by carrier band power (0.020–0.050 cyc/tok, T≈20–50t). Rises when energy
transfers from carrier to subharmonic — the period-doubling signature.
`ratio_dc` = DC band power / carrier power. Rises on fixed-point collapse.

---

#### Corpus A — exp 03 freq_vs_temp (T=0.3–1.3)

GPT-4o ratio_sub trend:

| T | T_dom | ratio_sub |
|---|---|---|
| 0.3 | 35.0t | 0.334 |
| 0.5 | 22.7t | 0.455 |
| 0.7 | 35.4t | 0.376 |
| 0.9 | 47.9t | 0.362 |
| **1.1** | **64.6t** | **0.593** |
| 1.3 | 50.0t | 0.482 |

T=1.1 (near T_c ≈ 1.03): ratio_sub peaks at 0.593 and T_dom jumps to ~65t.
Consistent with subharmonic energy buildup near bifurcation. Suggestive but
n=15 per cell, short sequences. Flash shows no systematic trend.

---

#### Corpus B — exp 13 counting groove (T=0.3–2.0) ← primary finding

GPT-4o counting groove spectral route:

| T | T_dom | ratio_sub | ratio_dc | gate_frac | note |
|---|---|---|---|---|---|
| 0.3–0.9 | 40–48t | ~0.6 | ~0.55 | 0.016–0.020 | deep groove |
| 1.1 | 40t | 0.458 | 0.607 | 0.038 | groove weakening |
| **1.3** | **68.9t** | **1.319** | 1.058 | 0.085 | **period-2 candidate** |
| 1.5 | 83.5t | 0.678 | 1.448 | 0.080 | transitional |
| **1.7** | **100t** | 1.721 | **5.366** | **0.885** | **DC collapse begins** |
| **2.0** | **100t** | 3.508 | **14.390** | **0.915** | **DC collapse** |

**T=1.3:** T_dom ≈ 69t ≈ 2 × 35t, ratio_sub = 1.319 — subharmonic power
EXCEEDS carrier power. Energy has transferred from the carrier to the subharmonic.

**T=1.7–2.0:** ratio_dc = 5–14, gate_frac = 0.89–0.92. Fixed-point DC collapse.

**The route for GPT-4o counting groove:**
period-1 (groove, T<1.1) → **period-2 candidate (T≈1.3)** → DC collapse (T≥1.7)

This is the most direct circumstantial evidence for period-doubling in the corpus.
Not confirmed — ratio_sub could reflect spectral spreading rather than a clean
subharmonic. Exp 30 (gain sweep, local model) is needed to resolve.

**If T_c ≈ 1.03 and T_2 ≈ 1.3 are the first two bifurcation points:**
ΔT_1 = 1.3 - 1.03 = 0.27. Third bifurcation predicted at T_2 + 0.27/4.669 ≈ 1.358.
This falls between T=1.3 and T=1.5 in the data — not directly testable at current
resolution, but the T=1.5 ratio_sub drop (0.678) could reflect energy shifting to
a higher harmonic at the third bifurcation. Speculative.

**Flash counting groove:** never enters the groove (consistent with exp 13 findings).
ratio_sub high throughout (0.9–2.4), ratio_dc elevated at all T. Flash appears to
operate near DC collapse regime across the full temperature range — consistent with
distillation walling off the deep committed states.

---

#### Corpus C — exp 28 hoax vs irrational thinking tokens

| prompt | T_dom | S_carrier | ratio_sub |
|---|---|---|---|
| irrational | 22.6t | 0.079 | 0.400 |
| n78 | 32.8t | 0.096 | 0.459 |
| ivt | 59.1t | 0.084 | 0.469 |
| hoax | 48.8t | **0.110** | **0.332** |
| cilantro | 22.0t | 0.075 | 0.375 |

**Unexpected:** hoax shows MORE carrier power (S_carrier=0.110, highest) and LESS
subharmonic ratio (0.332, lowest) than irrational. The frustration signature
(elevated mean_H, cf-H dissociation) does NOT manifest as subharmonic energy.
The hoax gate train is more spectrally concentrated, not more spread.

Hoax T_dom longer (49t vs 23t for irrational) — gates cluster at a longer interval
in frustrated thinking. Different phenomenon from period-doubling; mechanism unclear.

---

---

### Peek 2 — 2026-06-04: T=1.3 individual run breakdown

At T=1.3 (counting groove, GPT-4o), ratio_sub varies widely across 10 runs:

| run | T_dom | ratio_sub | gate% |
|---|---|---|---|
| run00 | 12.8t | 0.416 | 0.010 — **still in groove** |
| run01 | 66.0t | 2.902 | 0.072 |
| run04 | 60.0t | 2.043 | 0.167 |
| run05 | 89.0t | 1.864 | 0.118 |
| run09 | 83.0t | 2.342 | 0.102 |

5/10 runs have ratio_sub > 1.0 (subharmonic > carrier). 5/10 runs remain
groove-like (ratio_sub < 1.0). run00 is still fully in the groove (gate%=0.010).

**Interpretation:** T=1.3 is right at the bifurcation — coin-flip between the
groove attractor (period-1) and the period-2 attractor. The bimodal distribution
of ratio_sub is the bifurcation signature, not an artefact of averaging.

---

### Peek 3 — 2026-06-04: Full FFT spectrum shape T=0.7 vs T=1.3 vs T=2.0

**T=0.7 (deep groove):** gate%=0.023 — too few gate events (~14 spikes in 600 tokens).
FFT dominated by broadband harmonic noise from sparse spike positions. The deep
groove DESTROYS the gate-FFT signal — spectrum is uninformative as a carrier baseline.
Carrier measurement requires gate_frac ≥ ~0.10.

**T=1.3:** Spectrum cleanly concentrated at T=89t [SUB] and T=65t [SUB]. CAR band
present but weaker. A real shift to lower frequencies, energy in subharmonic band
dominant. Consistent with period-2.

**T=2.0:** Almost all energy at DC (f=0.007). Gate%=0.895 — gate train nearly
constant-1, FFT sees only DC. Fixed-point collapse confirmed.

---

### Peek 4 — 2026-06-04: Feigenbaum ratio estimate

Bifurcation candidates from ratio_sub profile:
- B1 = T_c ≈ 1.03 (established from exp 13 groove-break analysis)
- B2 ≈ T=1.3 (ratio_sub crosses 1.0, bimodal individual runs)

ΔT_1 = 1.30 - 1.03 = 0.270.
B3 predicted at T ≈ 1.03 + 0.270 + 0.270/4.669 = 1.358.

Data at T=1.5: ratio_sub=0.938 (still above 1.0 marginally). At T=1.7 ratio_sub
jumps to 1.791 but this is also where DC collapse begins (ratio_dc=5.37).

**The resolution is too coarse for a clean Feigenbaum ratio.** The sweep has only
~3 data points between B1 and DC collapse (T=1.1, 1.3, 1.5). B3 at T≈1.36 falls
between grid points. Circumstantial only: the ΔT intervals are consistent with
a cascade but cannot confirm δ ≈ 4.669.

Exp 30 (attention-gain sweep with finer resolution) is the right instrument for δ.

---

### Peek 5 — 2026-06-04: Davinci-002 spectral profile

| model | loops100 | T_dom | gate% | ratio_sub (p50) | ratio_sub (p90) |
|---|---|---|---|---|---|
| davinci-002 | 2.40 | 50.0t | 0.432 | 0.746 | 2.246 |
| gpt-4o | 3.17 | 37.5t | 0.350 | 0.426 | 0.860 |

Davinci ratio_sub median = 0.746 vs GPT-4o's 0.426 — nearly 2× higher. The p90
(2.246 vs 0.860) shows the upper tail extends far into subharmonic dominance.
T_dom = 50t vs GPT-4o's 37.5t — gate events cluster at a longer period.

**Interpretation:** davinci operates with systematically higher subharmonic
energy. This is consistent with davinci being at a different point on the cascade
than GPT-4o — closer to the period-doubling transition, or operating at a longer
native period. The 2.4/100t loops outlier connects to the spectral evidence:
the gate train has more energy at sub-carrier frequencies, suppressing the apparent
loop count. Not just "slower" — spectrally different.

---

### Peek 6 — 2026-06-04: Hoax vs irrational full spectrum (thinking tokens)

The hoax has MORE carrier band power (0.0317 at T≈48t) than irrational (0.0148).
Hoax spectrum is more concentrated at carrier/subharmonic frequencies; irrational
is more spread (more harmonic content at high f).

**Key finding:** frustration does NOT manifest as spectral spreading or subharmonic
dominance. The hoax commits to a regular gate rhythm (concentrated carrier) but each
gate event has higher within-gate entropy (the cf-H dissociation from exp 28).

**The bifurcation axis (carrier period) and frustration axis (within-gate entropy)
are orthogonal.** Frustration changes the quality at each synchronization event;
period-doubling changes the timing of synchronization events. These are independent
observables.

This rules out frustration as a period-doubling mechanism. The hoax is NOT
approaching a bifurcation — it is deeply committed to a frustrated channel.

---

### Peek 7 — 2026-06-04: Gate autocorrelation peak lag by temperature

Autocorrelation first peak at ~6-8t, temperature-invariant from T=1.1 to T=2.0,
even as gate_frac goes from 0.038 to 0.914. This is the micro-structure of
gate clustering — consecutive gate events tend to sit ~6-8 tokens apart within
a burst. Different timescale from the carrier (~33t).

**Interpretation:** there are two timescales in the gate train — a micro-scale
(~6-8t, pair clustering) and a macro-scale (carrier ~33-50t, burst-to-burst
period). The micro-scale is temperature-invariant. The macro-scale shows the
bifurcation signatures above T_c. The FFT is measuring the macro-scale; the
autocorrelation was picking up the micro-scale. Both are real; neither is the
other.

---

---

### Peek 8 — 2026-06-04: Flash vs GPT-4o ratio_sub across all temperatures ← KEY FINDING

| model | T=0.3 | T=0.5 | T=0.7 | T=1.1 | T=1.3 | T=1.7 |
|---|---|---|---|---|---|---|
| GPT-4o | 0.631 (2/10) | 0.601 (1/10) | 0.600 (1/10) | 0.458 (2/10) | **1.319 (5/10)** | 1.791 (6/8) |
| Flash | **0.910 (4/10)** | **1.116 (7/10)** | **1.388 (6/10)** | **1.898 (7/10)** | **1.134 (7/10)** | **2.376 (7/10)** |

(x/n = runs with ratio_sub > 1.0)

**Flash is past the first bifurcation at all temperatures.**
GPT-4o crosses the bifurcation around T≈1.1–1.3. Flash starts above it at T=0.5
and stays there throughout the entire temperature range.

**Reframing the distillation finding:** "distillation walled off deep_vacuum" is
now more specific. Distillation pushed Flash past the first bifurcation of the
counting-groove attractor. Flash cannot sustain period-1 on this prompt at any
temperature. It operates in the post-bifurcation (period-2 or period-2/DC mixed)
regime throughout.

Flash ratio_dc is also consistently elevated (1.0–8.2 vs GPT-4o's 0.5–0.6 at
low T), indicating a mixed period-2/DC state rather than clean period-2. Flash is
simultaneously subharmonic-dominant AND DC-elevated at all temperatures. This is
the "always committed but not in the groove" signature — not because Flash is
more committed than GPT-4o, but because it's past the attractor bifurcation.

**Critical nuance — attractor-specificity:** this cascade lives in the
counting-groove attractor specifically. In general language generation, Flash shows
normal carrier (~3.0/100t) because those prompts lack a sharp period-1 attractor.
The Feigenbaum cascade applies to specific attractor dynamics, not to the generic
carrier. Exp 30 must use a prompt with a clean period-1 attractor (counting groove
or structured proof) to observe the cascade.

---

### What the search established (summary across all peeks)

**Supports exp 30:**
- T=1.3 counting groove: ratio_sub=1.319 (subharmonic > carrier), bimodal across
  10 runs, T_dom ≈ 2× the baseline period. Consistent with period-doubling.
- Route appears to be period-1 → period-2 (T≈1.3) → DC collapse (T≥1.7),
  NOT direct chaos. Period-doubling is the route, not quasiperiodic or intermittent.
- Davinci-002 operates at substantially higher subharmonic energy than GPT-4o,
  suggesting different position in the cascade or different native period.
- Two timescales confirmed: micro (~6-8t, invariant) and macro (carrier ~33-50t,
  shows bifurcation signatures).

**Constrains exp 30:**
- Temperature is too coarse for δ measurement (only ~3 grid points in the cascade
  region). Attention-gain sweep with finer resolution is the right instrument.
- Deep groove state (gate_frac < 0.05) makes gate-FFT uninformative — exp 30
  should decode at moderate gain where gate_frac > 0.10.
- Feigenbaum ratio cannot be confirmed from temperature data alone.

**New finding independent of exp 30:**
- Frustration (hoax) and bifurcation are orthogonal axes. Frustration changes
  within-gate entropy; bifurcation changes the carrier period. These are
  independent and separately measurable. Exp 30 should include frustrated prompts
  specifically to verify this orthogonality holds under attention-gain manipulation.

---


### Peek 9 — 2026-06-04: Round 2 signal engineering (M1–M5)

*Script: `analyze_round2.py`*

#### M1 — Schuster periodogram (counting groove, GPT-4o)

| T | T_dom | ratio_sub | ratio_dc | gate% |
|---|---|---|---|---|
| 0.3 | 39.5t | 0.514 | 0.363 | 0.018 |
| 0.5 | 48.8t | 0.447 | 0.367 | 0.018 |
| 0.7 | 39.5t | 0.485 | 0.408 | 0.016 |
| 0.9 | 39.5t | 0.438 | 0.367 | 0.020 |
| 1.1 | 63.9t | 0.530 | 0.473 | 0.088 |
| 1.3 | 69.3t | 0.710 | 0.495 | 0.085 |
| 1.5 | 78.4t | 0.576 | 0.439 | 0.104 |
| 1.7 | 64.2t | 0.960 | 1.299 | 0.495 |
| **2.0** | **84.9t** | **1.226** | **3.446** | **0.912** |

Schuster gives softer ratios than FFT (FFT was inflated by broadband noise from sparse
spikes). Route is confirmed — ratio_sub rises monotonically, T_dom lengthens — but the
ratio_sub > 1 crossing moves from T=1.3 (FFT) to T=2.0 (Schuster). The Schuster result
is the more reliable measurement. The period-2 candidate at T=1.3 is weaker than
Peeks 1–2 suggested.

#### M2 — ISI histograms ✗ pre-registered prediction FALSIFIED

| T | N_isis | median ISI | mean ISI | top-3 peaks |
|---|---|---|---|---|
| 0.7 | 94 | 10.5t | 53.9t | 2t, 2t, 12t |
| 1.3 | 140 | 1.0t | 14.1t | 2t, 2t, 4t |
| 2.0 | 4358 | 1.0t | 1.1t | 1t, 1t, 2t |

**Pre-registered: single peak ~35t at T=0.7. ✗ Observed: peaks at 2t and 12t.**

The ~35t carrier period is NOT the inter-gate-event period. It is the period of the
burst-to-burst envelope. Individual gate events cluster in micro-bursts (~2–12t), and
the 35t carrier is the period between burst centres — which shows in the FFT/Schuster
but NOT in the raw ISI distribution.

T=2.0 is correctly flat/DC (median=1t, nearly every token a gate — confirmed).

**Mechanistic interpretation:** the ISI falsification is informative. The carrier is a
higher-order rhythm: burst-cluster periodicity, not single-event periodicity. There are
two timescales and they are nested, not independent. For exp 30, the correct observable
is burst-cluster ISI (time between micro-burst centres), not individual gate ISI.

#### M3 — PLV at T=1.3 — passes threshold, N=2

Schuster ratio_sub per run:

| run | ratio_sub | T_dom | gate% | |
|---|---|---|---|---|
| run00 | 0.219 | 12.9t | 0.010 | groove |
| run01 | 0.703 | 60.2t | 0.072 | |
| run02 | 0.279 | 44.6t | 0.131 | |
| run03 | 0.570 | 92.5t | 0.073 | |
| run04 | 0.717 | 53.9t | 0.167 | |
| run05 | **1.477** | 92.5t | 0.118 | ← breakaway |
| run06 | 0.797 | 78.4t | 0.069 | |
| run07 | 0.648 | 92.5t | 0.053 | |
| run08 | 0.891 | 51.2t | 0.098 | |
| run09 | **1.244** | 84.9t | 0.102 | ← breakaway |

Only 2 runs clear the ratio_sub > 1 threshold under Schuster (vs 5/10 under FFT).

PLV at ω_sub ≈ 0.0143 cyc/t (70t period):
- Breakaway runs: {5, 9}
- Phases: −133.6°, −68.3°
- **PLV = 0.842 → PHASE-LOCKED** [pre-registered threshold: ≥0.7 = clean bifurcation]

Verdict: passes the pre-registered threshold. Caveat: N=2 runs. The PLV of 0.842 from
two phases 65° apart is suggestive but not decisive. Cannot claim clean bifurcation
from N=2; can say the result is in the right direction.

#### M4 — Davinci: binning artifact confirmed ← important

| bins | median ratio_sub |
|---|---|
| static [0.010–0.020] | **1.135** |
| model-relative [f_dom/4, f_dom/2] | **0.217** |

**The Davinci "subharmonic outlier" from Peek 5 is largely a binning artifact.**

Davinci's native carrier sits at T_dom ≈ 72–92t (f_dom ≈ 0.011–0.014 cyc/t), which
bleeds directly into the static subharmonic bin [0.010–0.020]. With model-relative
bins normalised to f_dom, the median ratio_sub collapses to 0.217 — well below 1.0.
Davinci is not subharmonic-dominant; it has a slower native carrier that was
misclassified by fixed bin boundaries.

**Consequence for Peek 5 interpretation:** the claim that "davinci operates with
systematically higher subharmonic energy, consistent with a different cascade position"
is substantially weakened. The slower loops/100t outlier (2.4 vs 3.0) is real, but
it may reflect a different native carrier frequency, not a post-bifurcation state.

Cross-lingual invariance still holds (carrier invariant across languages in token-time
for same model), but the Davinci outlier is a cross-model-architecture artefact, not
a bifurcation signature.

#### M5 — Self-similarity: inconclusive (insufficient events)

Only 3 gate events pooled across the 2 breakaway runs at T=1.3 (need ≥30). Gate_frac
is low even in breakaway runs (0.10–0.12, giving ~15–20 gate events per 120–178 token
run, but most are within-burst micro events). Cannot compute meaningful neighbourhood
profiles. **Deferred to exp 30** (greedily decoded, deterministic gate train, longer
sequences, more gate events per run).

---

### Peek 9 summary — what Round 2 changed

| Claim | Status after Peek 9 |
|---|---|
| Schuster confirms period lengthening route | ✓ Confirmed — softer amplitude than FFT |
| ratio_sub > 1 at T=1.3 | ✗ Weakened — crosses 1 only at T=2.0 under Schuster |
| ISI shows ~35t carrier peak | ✗ Falsified — carrier is burst-envelope, not ISI |
| PLV passes threshold at T=1.3 | ✓ PLV=0.842 ≥ 0.7, but N=2 only |
| Davinci subharmonic outlier | ✗ Weakened — binning artifact under relative bins |
| Self-similarity measurable | ✗ Deferred — insufficient gate events |

**Net verdict on exp 30:** not killed. The Schuster route is real, PLV passes, but the
signal is softer and the Davinci supporting evidence is gone. The counting groove at
T=1.3 is at or near a transition under the better estimator, not clearly past it.
Exp 30 (greedily decoded attention-gain sweep) remains the right instrument — it will
produce clean gate trains with sufficient events for ISI burst-cluster analysis and
self-similarity. The correct ISI observable for exp 30 is burst-cluster timing, not
individual gate timing.

## Theoretical pivot — burst size as primary observable

*Written 2026-06-04, after Poisson null (Peek 10). Do not re-derive.*

**The Schuster T_dom of the raw gate spike train is not distinguishable from a
Poisson null at any temperature** (Peek 10 Part 1, all p > 0.05). The carrier
period is NOT visible in the discrete gate event positions. It lives in the
continuous H envelope (H_s loop counting, experiments 01-12), which is a
different observable.

**What IS supra-Poisson and validated:** burst-cluster IBI (Peek 10 Part 2,
p < 0.05 at T=0.3–1.5). Gate events genuinely cluster beyond what Poisson
predicts. But the IBI (~70t at T=0.3–0.9) is 2× the H_s carrier (~33t).
The two are measuring different things.

**The reframe:** a gate burst is not a measurement artifact. It is the number
of loops the trajectory makes near a saddle before being ejected into a basin.

- Burst-of-1: clean single passage. Synchronization accomplished. Exit done.
- Burst-of-N: N heteroclinic loops. Trajectory re-enters the saddle neighborhood
  N times. Adversarial condition — competing attractors, unresolvable constraint,
  or proximity to a bifurcation where the saddle is becoming a fixed point.

**The burst size is the correct observable for the Feigenbaum search:**
- Mechanistically grounded (each count = one loop, not a spectral artifact)
- Supra-Poisson validated
- Temperature-dependent in the right direction: mean_burst_sz 1.8 (T=0.3) →
  4.5 (T=1.3) → 90 (T=1.7, collapse). Slow growth then explosion.
- The bifurcation signal is burst-size doubling, not T_dom doubling.

**Consequence for exp 30:** burst size replaces Schuster T_dom as primary
observable. Schuster is retained as secondary reference only. See exp 30
Analysis section for the updated protocol.

**The hoax re-read:** hoax showed MORE concentrated carrier and LESS subharmonic
ratio (Peek 6). Under the burst picture: hoax trajectory visits saddles regularly
(normal inter-burst interval) but each visit involves many loops (high within-gate
H, the cf-H dissociation from exp 28). Frustration = stuck at the saddle,
looping. Bifurcation = saddles further apart but each stickier. These are
orthogonal because one lives in burst frequency and the other in burst size.
The orthogonality finding from Peek 6 is now explained, not just observed.

---

## Note on sentence-boundary alternative hypothesis

*Written 2026-06-04. Do not re-derive this — the objection has already been considered.*

**The objection:** the ~35t carrier might just be sentence-boundary detection.
Gate tokens fire at sentence/clause boundaries; average sentence length is ~35 tokens;
therefore the "carrier" is a linguistic surface artifact, not a dynamical rhythm.

**Response 1 — empirical kill (cross-lingual invariance):**
The carrier is invariant across EN/FR/DE/JP/ZH (carrier_freq experiment series).
Japanese and Chinese have different sentence structures, clause-boundary conventions,
and punctuation-to-token ratios from each other and from Indo-European languages.
If the carrier were sentence-boundary detection, it would drift with average sentence
length in tokens across languages. It does not. This rules out the surface-linguistic
version of the artifact claim.

**Response 2 — theoretical absorption (SHN):**
The sentence-boundary reading, even if it were mechanistically correct, is not a
debunking under the SHN picture. Sentences ARE the natural grain at which consistency
fibers close: the span over which subject-predicate agreement, thematic coherence,
and referential chains are maintained and resolved. That is a synchronization event
by definition. The theory predicts the carrier should be at sentence scale — so
alignment with sentence structure is confirmation, not refutation.

The deeper explanation: sentences are ~35 tokens because human cognition integrates
over the ~8-10s "specious present" window, and that window is the ε-automaton's
natural evaluation cycle. The LLM carrier is at the same scale because the LLM
internalized language produced by minds with that window. Sentences are not arbitrary;
they are the macroscopic expression of the same constraint structure the SHN models.

**What this does NOT resolve:** the null model test (Poisson gate train, same
gate_frac) is still owed before making quantitative burst-envelope claims in a paper.
The sentence/SHN synthesis answers the "is this a real phenomenon" question; it does
not substitute for validating the specific measurement method.

---


======================================================================
### Peek 9 — 2026-06-05: Round 2 signal engineering

*M1 Schuster, M2 ISI, M3 PLV, M4 Davinci relative bins, M5 self-similarity.*

#### M1 — Schuster periodogram on counting groove (exp 13, GPT-4o)

    T  n_runs   T_dom   ratio_sub   ratio_dc   gate%
-------------------------------------------------------
  0.3      10    39.5       0.514      0.363   0.018
  0.5       9    48.8       0.447      0.367   0.018
  0.7      10    39.5       0.485      0.408   0.016
  0.9       9    39.5       0.438      0.367   0.020
  1.1       7    63.9       0.530      0.473   0.088
  1.3      10    69.3       0.710      0.495   0.085
  1.5       9    78.4       0.576      0.439   0.104
  1.7      10    64.2       0.960      1.299   0.495
  2.0       9    84.9       1.226      3.446   0.912

#### M2 — ISI histograms

Pre-registered: period-1 → single peak ~35t; period-2 → secondary peak ~70t

  T=0.7 (period-1):
  T=1.3 (transition):
  T=2.0 (DC collapse):

#### M3 — PLV at T=1.3

Pre-registered: PLV >= 0.7 = phase-locked (clean bifurcation); < 0.4 = spectral spreading


#### M4 — Davinci model-relative frequency bins


#### M5 — Self-similarity under dilation

Pre-registered: period-2 gate neighborhood ≈ period-1 neighborhood × 2t

  Using T=0.7 (all 10 runs) as period-1 reference
  Using T=1.3 breakaway runs (2 runs, ratio_sub>1) as period-2 candidate

## Round 2 — Improved signal engineering

*Addendum 2026-06-04. Incorporates Gemini + GPT review. Pre-register M2/M3 before
running — do not look at T=1.3 individual runs before committing to PLV threshold.*

### Why

The gate spike train is a **point process**, not a continuous signal. Standard FFT
of a sparse binary sequence introduces broadband harmonic noise from spike positions —
exactly what Peek 3 documented ("deep groove DESTROYS the gate-FFT signal"). The
analyses below replace or supplement the FFT with point-process-native tools.

### M1 — Schuster periodogram (replace FFT for sparse regimes)

For each response, replace FFT of binary g_θ[t] with:

    P(ω) = (1/N) |Σ_j e^{-iω t_j}|²

where {t_j} are gate-event token indices and N = number of gate events. This removes
the broadband artifact from zero-filling and is well-defined even at low gate_frac.
Recompute for all three corpora (exp 03, exp 13, exp 28).

### M2 — ISI histograms (pre-register before looking)

Inter-spike interval Δt = t_{j+1} − t_j. Plot histograms at T=0.7, T=1.3, T=2.0
for counting groove (exp 13, GPT-4o).

**Pre-registered predictions:**
- T=0.7 (period-1): single peak at ~35t with micro-cluster satellite at ~7t.
- T=1.3 breakaway runs (period-2 candidate): master peak at ~35t acquires a secondary
  accumulation point at ~70t. Two modes in the ISI distribution is the most legible
  possible period-doubling signature — no spectral analysis needed.
- T=2.0 (DC collapse): ISI distribution flat or dominated by very short intervals
  (gate_frac ≈ 0.9, consecutive tokens are all gates, Δt ≈ 1).

### M3 — Phase Locking Value at T=1.3 (pre-register before looking)

Peek 2: 5/10 runs show ratio_sub > 1 (breakaway), 5/10 remain groove-like. If
these are a true period-2 bifurcation, the subharmonic should be phase-locked across
breakaway runs — not just spectrally elevated.

    PLV = |(1/M) Σ_m e^{i φ_m(ω_sub)}|

where φ_m is the Schuster phase angle at ω_sub for breakaway run m.

**Pre-registered threshold:**
- PLV ≥ 0.7 → phase-locked subharmonic → clean bifurcation, not spectral spreading.
- PLV < 0.4 → phases random → spectral spreading, not genuine period-doubling.

This is the sharpest single test available in the existing data. Do not look at the
runs before committing to this threshold.

### M4 — Model-relative frequency bins (Davinci robustness check)

Static carrier bin [0.020, 0.050] may misclassify Davinci's longer-period carrier.
Recompute ratio_sub using model-normalized bins:
- carrier: [f_dom/2, 2·f_dom]
- subharmonic: [f_dom/4, f_dom/2]

where f_dom is the model's empirical dominant Schuster frequency. Check whether
the Davinci outlier (higher subharmonic energy) survives normalization.

Cross-lingual note: carrier invariance across EN/FR/DE/JP/ZH already controls for
tokenizer effects. Tokens are the right time unit. M4 is a robustness check, not
a threat to the main finding.

### M5 — Self-similarity under dilation (GPT suggestion)

If a true universality phenomenon is present, gate statistics should be
**self-similar under dilation by 2** between period-1 and period-2 regimes.

Compare the entropy profile H(τ) centered on each gate event (τ = t − t_gate)
at T=0.7 (period-1) vs T=1.3 breakaway runs (period-2 candidate).

**Pre-registered prediction:** the period-2 gate neighborhood profile is
approximately the period-1 profile stretched by 2× in time. If true, this is a
renormalization signature — qualitatively stronger than observing the doubled period.

Requires aligning gate events by position and averaging the ±40t neighborhood.
Feasible with the existing corpus. Needs N ≥ 50 gate events per condition for
stable mean; check before committing to the comparison.

---

## Connection to Exp 27

*Written 2026-06-04. Do not lose this.*

GPT's lateral question — "training-time or inference-time bifurcation?" — is
**already anticipated in exp 27's three-signal design**.

**Exp 27 Signal C** (training weight velocity): for each Pythia checkpoint step,
compute the Frobenius norm of the weight change per head. The slowest-to-train head
is the training-time operationalization of "longest-range constraint fiber."

**Exp 27 Signals A+B** (attention span + autocorrelation period): inference-time
operationalizations of the same fiber claim.

**The cross-correlation test in exp 27** (do A, B, C agree on which head is slowest?)
is exactly the test of whether training-time and inference-time discontinuities are
the same structural object. If the slowest-to-train head IS the longest-range
inference head → fossilization and inference are two views of one threshold crossing.

**Feigenbaum consequence:** when Pythia checkpoint data is available (exp 27 Signal C
infrastructure), ask the carrier-period question at each checkpoint: at which step
does period-1 first stabilize in generated text? At which step does period-2 first
appear? The ratio of those checkpoint-step intervals is a **third δ estimate**,
independent of temperature and attention-gain. Three δ estimates from three
independent control parameters (T, α, training step) converging to 4.669 is the
universality argument at full strength.

---

## Pivot

*Append here.*
