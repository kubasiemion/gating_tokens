# Experiment 23 — Spike Asymmetry: Pre/Post Gate Correlation Structure

## Conjecture

A barrier synchronization event has a signature beyond the spike itself. It has
**cost asymmetry** and **structural asymmetry** around the spike.

**The picture:** Multiple quasi-automata trace different constraint fibers through
the text (semantic role, syntactic structure, discourse coherence — or in chess:
piece legality, king safety, material balance). They run semi-independently for a
stretch — low mutual constraint, each advancing locally. At a synchronization event
(gate token), they must agree: is the current trajectory consistent across all
active fibers? The joint commitment collapses them simultaneously. After, they are
phase-locked and run forward sharing the commitment until the next gate.

**Two predictions follow:**

**P1 — Autocorrelation asymmetry.** Pre-gate H(t) is a near-superposition of
independent fiber contributions — more noise-like, lower autocorrelation. Post-gate
H(t) reflects phase-locked fibers running together — more structured, higher
autocorrelation. The spike is the binding event; the autocorrelation asymmetry is
the proof that binding happened rather than a hard token.

**P2 — Spike shape asymmetry.** The H spike at the gate token should be
asymmetric: steeper exit than entry. Binding is a barrier event (sharp, all fibers
snap simultaneously). Decoherence is a relaxation (gradual, fibers drift apart).
The spike rises slowly (fibers approaching synchronization) and falls fast (joint
commitment resolves all at once).

**Connection to existing asymmetry.** The C→U / U→C depth asymmetry already
measured (+0.213 out, −0.164 in) is reframed: not two basins of unequal depth.
Entering a bound regime (U→C) is a barrier event — the synchronization spike
overshoots and then snaps to committed execution. Leaving (C→U) is decoherence —
gradual H rise as fibers drift apart. The smaller magnitude of U→C crossings
reflects rapid post-spike collapse to committed execution, not a shallower basin.

**Falsification of the central claim.** A hard token (the model simply has low
probability mass on competitors at this position) would also produce an H spike.
But a hard token would produce a *symmetric* spike (entry and exit slopes equal)
and *no* post-gate autocorrelation increase. Asymmetry and autocorrelation increase
are the signatures only consistent with synchronization.

---

## Design

### Data

Both classifier logs:
- `classify_compare_log.jsonl`
- `classify_orbital_flash_log.jsonl`

Filter: `n_tokens >= 80`. Expected N: ~180 responses, ~3000–6000 gate tokens.

### H(t) computation

Standard pipeline: `top_logprobs` → normalize → Shannon entropy (H_top5).

### Step 1 — Gate token identification

Otsu threshold θ per response. Gate tokens: all positions with H(t) > θ.
Require at least 5 gate tokens per response for inclusion.

### Step 2 — Spike shape asymmetry

For each gate token, identify the local peak:

```
t_peak = argmax H(t) over [t_g − 3, t_g + 3]
```

Measure slopes over a fixed flank window (W_flank = 5 tokens):

```
entry_slope = mean(dH/dt) over [t_peak − W_flank, t_peak − 1]   # expected > 0
exit_slope  = mean(−dH/dt) over [t_peak + 1, t_peak + W_flank]  # expected > 0
asymmetry_ratio = exit_slope / entry_slope
```

Prediction: **mean asymmetry_ratio > 1** (exit steeper than entry).

Primary falsification: mean ratio ≤ 1, or ratio not significantly different from 1
(Mann-Whitney against null of ratio = 1, p < 0.05).

Secondary: ratio > 1 but the same in committed and leisure responses — the
asymmetry is a generic spike property, not a synchronization signature.

Exclude gate tokens where plateau width > 1 (flat-topped spikes have no clear
peak; asymmetry ratio undefined).

### Step 3 — Pre/post autocorrelation

For each gate token at position t_g, extract windows on detrended H(t)
(polynomial detrend degree 2, as in exp 22, to remove preamble/coda arc):

```
pre_window  = H_detrended[t_g − W : t_g − 1],  W = 15
post_window = H_detrended[t_g + 1 : t_g + W]
```

Compute Pearson autocorrelation at lag 1 for each window.
Exclude windows that overlap with adjacent gate tokens.

Prediction: **mean(post_autocorr) > mean(pre_autocorr)**.

Primary falsification: pre and post autocorrelation not significantly different.
Secondary: post < pre (opposite direction — spike is a peak of correlation, not
the start of it).

### Step 4 — Gate token character at C→U vs U→C crossings

For each classifier boundary crossing (C→U and U→C) in the log:

- Extract all gate tokens within ±10 tokens of the crossing
- Compute asymmetry_ratio and pre/post autocorrelation for each
- Compare C→U gate tokens vs U→C gate tokens

Prediction: **U→C gate tokens have higher asymmetry_ratio** (binding snap is
steeper) and **larger post/pre autocorrelation increase** (binding produces
stronger phase-locking than decoherence).

### Output

`runs/spike_asymmetry/`

| File | Contents |
|---|---|
| `spike_shapes.tsv` | per gate token: entry_slope, exit_slope, asymmetry_ratio, plateau_width, regime, model, source |
| `autocorr.tsv` | per gate token: pre_autocorr, post_autocorr, delta_autocorr, window_mean_H, regime, model |
| `crossing_gates.tsv` | gate tokens at crossings: crossing_direction, asymmetry_ratio, delta_autocorr |
| `summary.txt` | mean asymmetry_ratio, mean delta_autocorr, Mann-Whitney p-values, verdict |
| `figures/asymmetry_hist.png` | distribution of asymmetry_ratio by regime |
| `figures/autocorr_scatter.png` | pre vs post autocorrelation, coloured by regime |
| `figures/crossing_compare.png` | asymmetry_ratio: C→U vs U→C |

---

## Connection to existing results

**Exp 03 (SV tail mass):** High tail mass precedes U→C crossings — prospective
cleansing while fibers negotiate agreement. The pre-gate window at U→C crossings
should show higher H variance (fibers mid-negotiation) than at C→U crossings.
Test as a sanity check: pre-gate std(H) should be larger at U→C than C→U.

**Exp 22 (spectral H):** carrier_power correlates with n_crossings (r = +0.738).
Responses with more gate tokens (higher carrier power) should show stronger
autocorrelation asymmetry — more synchronization events, cleaner signal.

**Exp 01 (leisure revisited):** alt_gap is *larger* in leisure (winner more
decisive). Under the fiber picture: in leisure, few cross-constraints → fibers
barely coordinated → weak synchronization → symmetric spikes, low autocorrelation
asymmetry. In committed responses: many cross-constraints → strong synchronization
→ asymmetric spikes, higher autocorrelation asymmetry. This is a regime prediction:
asymmetry_ratio and delta_autocorr should be higher in committed than leisure.

---

## Known gaps (post Stage 1/1b)

### Gap 1 — No surrogate null (critical)

P2 (spike shape asymmetry) and P1/S1/S2 (pre/post texture) are all measured
by selecting peaks via Otsu threshold and computing statistics around them.
Threshold-selected peaks have a known artifact: the selection condition (H > θ)
guarantees H is high at the gate token; regression-to-the-mean on either flank
is governed by the local autocorrelation structure of H, not by synchronization.
If H in autoregressive generation has any intrinsic asymmetry — and it plausibly
does, because a committed continuation can drop H faster than uncertainty
accrues — then exit-steeper-than-entry, and post-gate spectral concentration,
fall out of the instrument, not the phenomenon.

**The fix: AAFT surrogate per response.** Phase-randomize the FFT of H(t) while
preserving the amplitude spectrum (matched marginal distribution and
autocorrelation envelope). Run the identical Otsu-gate pipeline on N=100
surrogates per response. The observed statistics must sit outside the surrogate
distribution to be interpretable. Anything inside is consistent with AR(1)
artifact and cannot support the synchronization claim.

Stage 1a and 1b results are currently uninterpretable against this null.
Stage 2 must run the surrogate before any verdict is issued.

### Gap 2 — Step 4 is post-hoc (secondary)

The C→U / U→C depth asymmetry (+0.213/−0.164) was already in hand when the
synchronization story was framed. Step 4 re-measures the same crossings with
new instruments — a confirmation there is partly the framework re-finding what
shaped it. Step 4 cannot rescue a failed P1/P2. The verdict in summary.txt
must be wired so that Step 4 is secondary: P1/P2 against surrogate are the
primary tests; Step 4 confirmation adds weight but cannot substitute.

### Gap 3 — Simpson's kill condition (understated in STOP 3)

If asymmetry holds in aggregate but in neither regime alone, the effect is the
regime mix, not synchronization. This is an explicit falsifier, not a footnote.
Add to verdict logic: **if aggregate holds but committed-only and leisure-only
both null → verdict = SIMPSON, not CONFIRMED.**

---

## Stage 2 design

Run on same data plus committed-heavy corpus (orbital logs filtered for
wired_tight / wired_prose, or fresh prompts designed for extended committed
generation).

### Step S0 — AAFT surrogate null (required before all else)

For each response H(t):
1. Compute FFT of detrended H(t).
2. Randomize phases uniformly while preserving amplitude spectrum.
3. Inverse FFT → surrogate H̃(t) with matched marginal and autocorrelation.
4. Run identical Otsu-gate pipeline (Steps 2, 3, S1, S2) on H̃(t).
5. Repeat N=100 times per response.

For each observed statistic (asymmetry_ratio, delta_se, delta_acf):
- Compute surrogate mean and 95th percentile.
- Report z-score of observed vs surrogate distribution.
- **Verdict condition:** observed > surrogate 95th percentile → interpretable.
  Otherwise → artifact, not evidence.

### Step S1 — Spectral entropy (refined)

Same as Stage 1b but:
- Regime split by computed committed_frac (not file labels).
- Report against AAFT surrogate z-score.
- Add explicit Simpson check: if aggregate z > 2 but neither
  committed-only nor leisure-only z > 2 → SIMPSON verdict.

### Step S2 — Carrier-period ACF (refined)

Same as Stage 1b but:
- Use per-response dominant FFT frequency to set the lag target
  (rather than fixed lags 20–40). Mismatch between actual carrier
  period and assumed lag range is a known source of null results.
- Report against AAFT surrogate z-score.

### Step S3 — dH/dt variance (invalidated)

Do not re-run. Gate tokens are local maxima; post-window descent
inflates dH/dt variance mechanically. Replace with: variance of H
itself (not derivative) in pre/post windows — not confounded by the
local maximum structure.

### Verdict wiring

```
PRIMARY:   S0 surrogate z-score for S1 and S2
SECONDARY: Step 4 (crossing character, C→U vs U→C)
KILL:      aggregate holds but neither regime alone → SIMPSON
CONFIRMED: S1 or S2 z > 2 against surrogate, within at least one regime
```

---

## STOP

Before running:

1. **Run S0 first.** If both S1 and S2 fall inside the surrogate distribution,
   stop. The instrument cannot distinguish synchronization from AR(1) artifact
   at this resolution. Report null and design a different approach.

2. **Window overlap.** At high gate density, W=45 windows for adjacent gate
   tokens will overlap. Use non-overlapping gate tokens (minimum separation = W).
   Report excluded fraction.

3. **Detrend before all texture measures.** Preamble/coda arc dominates
   autocorrelation and spectral measures. Detrend per-response (degree-2
   polynomial) before computing S1/S2. Spike shape (P2) uses raw H.

4. **Regime split from H(t), not labels.** File labels in raw data are
   aspirational prompting categories, not verified regime measurements.
   Use committed_frac (fraction of tokens below Otsu θ) as the regime proxy.
   Top/bottom tercile split; report middle tercile separately or exclude.

5. **The two predictions are not independent but have different failure modes.**
   P2 (slope ratio) is most vulnerable to the AR(1) artifact. S1 (spectral
   entropy) is most sensitive to agenda grip. S2 (carrier ACF) is most sensitive
   to naked carrier visibility. If one holds against surrogate and others don't,
   that is the result — report which claim survives, not whether "the conjecture"
   holds.
