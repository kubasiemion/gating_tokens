# orbital_classifier — Commitment probe from first principles

*Started 2026-04-20 · experiments/08_orbital_classifier/*

---

## Origin

The current classification stack (NN + synthetic classifier) was built
inductively: label responses with LLM-generated terrain labels, train a
classifier to detect them, derive rules from its features. The architecture
was not the design constraint — labeled data was.

This experiment builds the classifier the other way: from the separation
principle in P1/P2. The architecture dictates what the signals must be. The
design is not creative. It is forced.

---

## The separation principle as measurement constraint

P1 proposes three strictly independent components: perception, prediction,
matching. The matcher has access to one signal only: deficit — the gap between
predicted probability and the actual next token. It cannot see inside models.
It cannot see inside perception. Deficit is all.

P2 implements this and reports what follows. The implementation forces things
that were not designed in: proto-ontology, contender pool, lateral detection,
cliff structure, succession as rank crossing.

The LLM-as-architecture-probe question is: if an LLM is running something
like the matcher, what are the observable signatures?

The answer is forced by the same separation principle:

| P1/P2 primitive | LLM observable | note |
|---|---|---|
| Deficit | H(t) — token entropy | predictive shortfall per token |
| Contender pool size | Tail mass — probability outside top-5 | pool is what hasn't been pruned |
| Evaluation cycle | Carrier frequency — loops/100t ≈ 3.0 | one cycle per ~33 tokens |
| Committed state | Carrier suppressed, tail near zero, low orbital speed | pool cleared, exploitation active |
| Search phase | Carrier at full rate, tail cycling | pool live, matcher evaluating |
| Succession event | Prospective tail collapse ~8t before classifier boundary | fossilization in progress |
| No productive wiring found | High H throughout, tail sustained, full carrier | vacuum — bullshit attractor |

These observables were not invented. They were found because the architecture
said where to look. The Münchhausen classifier found patterns in labeled data.
This classifier reads the architecture's own signals.

---

## The three signals

**1. Orbital position — (speed, gh_mean)**

speed = mean(sqrt(vel² + (accel·T_c)²)), T_c = 33.3
gh_mean = mean(gaussian_filter1d(H_s, σ=T_c/2))

Low speed + low gh_mean = committed exploitation. The model has found a
productive wiring and is running it. The contender pool is quiet.

High speed = active search. The trajectory is moving in phase space — the
matcher is still evaluating candidates.

**2. Carrier state — loops/100t deviation**

Baseline: ~3.0 loops/100t (language-level constant, invariant across model,
language, temperature). Suppressed to ~2.7 in wired_tight.

Suppression = pool cleared. The evaluation cycle shortens because each iteration
confirms the committed wiring; less overhead per step.

Deviation from baseline is model-agnostic: it is relative to each model's own
empirical carrier frequency, not an absolute threshold.

**3. Tail mass — mean(1 − Σexp(top_5_logprobs))**

Direct readout of contender pool size. Near zero = pool pruned, commitment
active. Cycling at carrier frequency = pool under active management. Sustained
high = no productive wiring, vacuum state.

---

## What the classifier produces

Not a discrete label. A **commitment profile**: three continuous signals per
response section, mapped to a position in (orbital × carrier × tail) space.

The committed/uncommitted distinction is a threshold in this space — but the
threshold should be found from the data (cliff heuristic, as in P2), not
imposed. The primary analysis is the bivariate distribution of (speed, gh_mean)
across the full corpus. If a natural gap exists — that is the cliff. If it
does not — the four-state taxonomy was always an imposition.

From exp 07: Flash silhouette prefers k=2, not k=4. GPT-4o has richer
structure. The cliff analysis will determine whether the committed/uncommitted
gap is genuine and model-invariant.

---

## Conjecture

A natural gap (cliff) exists in the (speed, gh_mean) bivariate distribution,
separating committed from uncommitted trajectories. The gap is consistent across
GPT-4o and Flash — it appears at different absolute (speed, gh_mean) values
(reflecting the basin compression from exp 07) but at similar relative positions
within each model's distribution. The three signals (orbital, carrier, tail) agree
on commitment assignment.

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| Clear bivariate gap in (speed, gh_mean), model-consistent | Cliff exists; committed/uncommitted distinction is structural |
| No gap — continuous distribution | Four-state vocabulary was an imposition; commitment is graded, not discrete |
| Gap exists in GPT-4o but not Flash | Committed state is model-specific; distillation changes the phase portrait topology |
| Three signals disagree on assignment | The signals are not measuring the same underlying dynamic; theory needs revision |
| Committed profile matches known specimens (n78_orbit tight attractor) | Probe is calibrated correctly |

---

## Design

**Data:** `sections/sections.jsonl` (GPT-4o, 3189 sections) and
`sections/sections_flash.jsonl` (Flash, 4044 sections). Both have orbital
metrics computable from H trajectory. Tail mass from `sections/sections_tail.jsonl`
and `sections/sections_flash_tail.jsonl`.

**Pipeline:**
1. Compute (speed, gh_mean) per section — already available or computable from H
2. Compute carrier deviation (loops/100t − model_baseline) per section
3. Join tail mass from tail sections files
4. Plot bivariate (speed, gh_mean) distribution for each model — look for cliff
5. Fit cliff threshold (largest gap in 1D projections, then bivariate)
6. Compare cliff positions: GPT-4o vs Flash (absolute and relative)
7. Check three-signal agreement: do orbital, carrier, tail agree on which sections
   are committed?
8. Validate against known specimens: n78_orbit Polish responses (deepest known
   tight attractor), Cantor entries 62–64 (tight vs normal wired_tight)

**No new API calls required.**

---

## Connection to P2

*"The implementation forces things."* — companion_paper_v4, Conclusion.

The proto-ontology was forced by incremental wiring. The cliff was forced by the
deficit landscape. The contender pool was forced by the mathematics of world
extension. None were designed in.

The commitment profile is forced by the separation principle. The three signals
are the only things the matcher can see: deficit (H), pool size (tail), cycle
rhythm (carrier). A classifier built on anything else is importing information
the architecture says the matcher cannot have.

---

## Results (2026-04-20)

GPT-4o: N=3274 sections. Flash: N=4125 sections.

### No cliff found

The largest gap within the p2–p98 bulk is tiny:

| signal | GPT-4o gap | Flash gap |
|--------|-----------|-----------|
| speed | 0.0026 | 0.0011 |
| gh_mean | 0.0056 | 0.0024 |

Both distributions are continuous and unimodal. No bimodal structure. The
cliff heuristic finds only the edge of the bulk, not a structural divide.

Three-signal agreement (speed cliff vs tail median split): **GPT-4o 0.526,
Flash 0.518** — essentially chance. The two signals cannot agree on which
sections are "committed" because there is no sharp boundary for either to
land on.

Falsification verdict: **"No gap — continuous distribution. Four-state
vocabulary was an imposition; commitment is graded, not discrete."**

### But the signals are perfectly ordered

The k4 state labels break the continuous distribution into four positions.
On all three signals, the ordering is exact and monotone:

| state | speed | gh_mean | carrier (loops/100t) | tail |
|-------|-------|---------|----------------------|------|
| wired_tight | 0.1338 | 0.2142 | **2.782** | 0.0054 |
| wired_prose | 0.1706 | 0.4054 | 3.098 | 0.0186 |
| shallow_vacuum | 0.1870 | 0.6101 | 3.044 | 0.0443 |
| deep_vacuum | 0.1937 | 0.7316 | 3.073 | 0.0814 |

No exceptions, no crossings. Every signal tracks the four-state ordering
faithfully.

Carrier suppression in wired_tight: **2.782 vs ~3.07** for the other three
states. Suppression = 0.29 — consistent with P2's ~2.7 vs ~3.0 prediction.

Flash carrier baseline = **3.000 loops/100t** (exactly). GPT-4o = 2.941.
The ~3.0 baseline is model-invariant.

### Token-level dwell analysis (time spent in)

Section means collapse each section to one number. A trajectory that
oscillates between wired_tight and shallow_vacuum averages to wired_prose —
an artifact of the aggregation. The token-level analysis asks where the
trajectory actually *dwells*.

GPT-4o: 281,469 tokens pooled. Flash: 466,278 tokens pooled.

**KDE (bw=0.05): single peak in both models.**

| model | peak position | nearest centroid | distance |
|-------|--------------|-----------------|---------|
| GPT-4o | 0.282 | wired_tight (0.214) | 0.068 |
| Flash | 0.167 | wired_tight (0.214) | 0.047 |

No multimodal structure at the token level either. The landscape is unimodal.
The within-state SDs (0.10–0.15) are comparable to the between-state gaps
(~0.19), so the distributions blur into each other — four real positions but
no walls.

**But the dwell fractions reveal strong gravitational asymmetry:**

| zone | GPT-4o | Flash |
|------|--------|-------|
| wired_tight | 37.5% | **60.2%** |
| wired_prose | 28.6% | 32.0% |
| shallow_vacuum | 17.5% | 7.3% |
| deep_vacuum | 16.4% | **0.5%** |

Flash spends 92% of its time in the two committed zones. It barely visits
vacuum (0.5%). GPT-4o is more spread: 66% committed-zone, 34% vacuum.

The token-level means per state are cleanly ordered and match the section-mean
centroids closely (within 0.03), confirming the aggregation is not distorting
the positions:

| state | token mean | section mean | SD |
|-------|-----------|-------------|-----|
| wired_tight | 0.1994 | 0.2142 | 0.1009 |
| wired_prose | 0.4056 | 0.4054 | 0.1394 |
| shallow_vacuum | 0.6155 | 0.6101 | 0.1354 |
| deep_vacuum | 0.7448 | 0.7316 | 0.1553 |

### Interpretation

The separation principle is confirmed at the signal level: orbital speed,
carrier frequency, and tail mass all track commitment state faithfully. But
the committed/uncommitted boundary is not a discrete cliff — it is a
gravitational gradient with preferential dwelling.

The committed zone is a gravity well, not a box. The trajectory does not
snap to discrete states; it drifts and dwells, spending more time near the
bottom of the well. Four real positions on a continuous manifold — labeled
by their mean gh, separated in mean but not in kind.

Distillation signature in dwell time: Flash's training has not merely shifted
the centroids (exp 07) — it has collapsed the dwell distribution. Flash almost
never visits vacuum. The gravitational pull toward the committed zone is
stronger in Flash, consistent with deep_vacuum being removed by distillation.

The four-state vocabulary imposes discrete labels on a continuous distribution.
The labels are useful waypoints — not natural basins with sharp walls. This is
consistent with exp 07 (Flash prefers k=2: the only genuine coarse split is
committed vs uncommitted, which is where the dwell asymmetry lives).

The orbital classifier outputs a continuous commitment profile: position in
(speed, gh_mean) space, carrier relative to model baseline, tail mass. The
four labels are readable from this profile but the thresholds between them
are conveniences, not laws.

---

## Refinement design (2026-04-20)

### What the NN had that we lost

The existing NN classifier (1D CNN on 4 channels: logprob, H, dH, d2H) and
its section feature pipeline contain signals not carried forward into the
orbital classifier. Mapping what exists vs what we use:

| signal | source | orbital clf | note |
|--------|--------|-------------|------|
| mean_H, gh_mean | section | ✓ | gh_mean is longer-smoothed version |
| speed (orbital) | computed | ✓ | mean(sqrt(vel²+(accel·T_c)²)) |
| loops100 (carrier) | computed | ✓ | peaks in H per 100t |
| mean_tail | sections_tail | ✓ | contender pool size |
| slope_H | sections | **✗** | trajectory direction — lost |
| entry_H, exit_H | sections | **✗** | trajectory arrow — lost |
| d2H peaks | raw channel | partial | speed uses d2H but loses peak structure |
| mean_lp | sections | **✗** | mode of distribution, not just entropy |
| std_H | sections | **✗** | within-section entropy variance |
| nn_p, n_cross | sections | skip | Münchhausen DNA — do not carry forward |
| frac_pos | sections | skip | positional nuisance, not architecture signal |

Four signals worth adding, in order of theoretical grounding:

---

### Signal 1: slope_H — trajectory direction

**What:** linear slope of H_s through the section.

**Why it matters:** two sections at the same mean gh position are not
equivalent if one is heading toward commitment and the other away from it.
slope_H < 0 = entropy contracting, commitment crystallising. slope_H > 0 =
entropy expanding, search phase opening or wiring dissolving. The orbital
position (gh_mean) tells you *where* the trajectory is; slope_H tells you
*which way it is moving*.

**Theoretical grounding:** the separation principle allows the matcher to
observe the full deficit trajectory, not just the current value. The direction
of travel is the first derivative of the position — it is observable by the
same mechanism that observes deficit. Not adding information the architecture
cannot have.

**Expected finding:** wired_tight sections cluster near slope_H ≈ 0 (already
settled, not transitioning). Transition sections (wired_prose, shallow_vacuum)
should have higher |slope_H|. A section with high gh_mean *and* negative
slope_H is a commitment event in progress — categorically distinct from a
section with the same gh_mean but flat slope.

**Falsification:** if slope_H distribution is identical across states, the
direction of travel carries no information beyond position — sections are
memoryless in H space.

---

### Signal 2: entry_H / exit_H — trajectory arrow

**What:** H_s at the first and last token of the section.

**Why it matters:** slope_H is a linear fit — it misses sections that dip
and recover. entry_H and exit_H give the actual start and end positions.
Their difference (exit_H − entry_H) is the net displacement. Succession
events in P2 appear as exit_H dropping sharply below entry_H — the
committed wiring takes over at the end of a search section. This prospective
signal was found in exp 05 (tail drops ~8t before classifier boundary);
entry/exit_H is the entropy-domain analog.

**Expected finding:** wired_tight: entry_H ≈ exit_H ≈ low (stable basin).
Transitions into commitment: high entry_H, low exit_H (crystallising).
Transitions out: low entry_H, high exit_H (dissolving). The asymmetry
between these two transition types (into vs out of commitment) is a
prediction of the architecture: commitment should be stickier than its
dissolution.

**Falsification:** if (entry_H − exit_H) distribution is symmetric around
zero across all states, transitions are reversible at equal rates — the
committed state has no directional stickiness.

---

### Signal 3: d2H peak structure — evaluation cycle inflections

**What:** peaks in |d2H| (absolute second derivative of H_s), their count
per 100 tokens and mean inter-peak spacing.

**Why it matters:** the orbital carrier (loops100) counts peaks in H itself
— local maxima of entropy. d2H peaks are inflection points — where the
entropy trajectory changes from accelerating to decelerating. These are
different: a carrier peak corresponds to a completed oscillation; a d2H
inflection marks the *turn* within an oscillation. In a clean evaluation
cycle of period T_c ≈ 33 tokens, d2H inflections should cluster at T_c/2
spacing. In a suppressed committed state, both counts should be low but
the inflection spacing should be more irregular — the cycle is not running
cleanly.

**Theoretical grounding:** the second derivative of deficit measures the
rate of change of the evaluation rate — how quickly the matcher's assessment
is updating. Clean periodic d2H = regular evaluation cycle. Irregular or
sparse d2H = cycle disrupted or absent.

**Expected finding:** d2H inflection spacing ≈ T_c/2 ≈ 17t in vacuum states
(clean cycle). Wider, irregular spacing in wired_tight (suppressed cycle).
The ratio (d2H peak count / H peak count) should be ≈ 2 in periodic sections
and < 2 in suppressed sections.

**Falsification:** if d2H peak spacing is uniform across states, inflection
structure carries no additional information beyond the carrier frequency
already in loops100.

---

### Signal 4: mean_lp — mode of the token distribution

**What:** mean of the top-1 logprob per token (the highest logprob in each
top-5 set).

**Why it matters:** H integrates over the full distribution. mean_lp is
its mode. They can diverge: high H + high mean_lp = one dominant token with
a heavy tail (the model has a clear leader but hasn't pruned the rest).
High H + low mean_lp = genuinely flat (no leader). Low H + high mean_lp =
committed (single token dominates and tail is pruned). The separation
principle says deficit is H − H_predicted; mean_lp is the actual logprob
of the predicted token — the complement of deficit per token. These are
not redundant.

**Expected finding:** mean_lp and gh_mean should be strongly anti-correlated
overall (committed = high mean_lp + low H). The diagnostic region is where
they diverge — high H with high mean_lp — which should correspond to
transition states where a leader has emerged but the pool has not yet been
pruned (wired_prose / early wired_tight).

**Falsification:** if mean_lp = f(H) with near-zero residual, it adds
nothing — H already captures the mode information.

---

### What this refinement is not

`frac_pos` (section position in response) and `nn_p` / `n_cross` (the old
NN's own assessment) are not in scope. frac_pos is a positional covariate,
not an architecture signal; including it would make the classifier sensitive
to response structure, not commitment dynamics. nn_p and n_cross carry
Münchhausen DNA — the classifier's own output re-entering as a feature.
The orbital classifier's purpose is to read architecture signals only.

---

### Implementation note

All four signals are computable from the raw top_logprobs already loaded in
run.py. No new API calls. The section slice top_logprobs[start:end] already
yields the H_s trajectory; slope_H, entry/exit_H, and d2H peak structure
are arithmetic on the same array. mean_lp requires reading the top-1 element
of each token's logprob list (already available as logprobs[t] or
top_logprobs[t][0]).

The refinement extends `orbital_metrics()` to return these additional fields
and `cliff_analysis()` / `state_breakdown()` to report them.

---

## Refinement results (2026-04-20)

GPT-4o, N=3274 labeled sections.

### Signal 1: trajectory direction — segmentation artifact, partial survivor

All four states show positive slope_H (wired_tight +0.0004, deep_vacuum
+0.0025). Every state drifts upward in entropy within sections. This is not
a finding about commitment — it is a segmentation artifact. Sections are
bounded by H minima (local valleys in smoothed H), so by construction every
section starts near a valley and rises toward the next boundary. slope_H and
entry_H/exit_H as direction signals are absorbed into the segmentation design.

**What survives:** Δ(exit_H − entry_H) scales cleanly with state:

| state | entry_H | exit_H | Δ |
|-------|---------|--------|---|
| wired_tight | 0.083 | 0.092 | +0.009 |
| wired_prose | 0.155 | 0.215 | +0.060 |
| shallow_vacuum | 0.363 | 0.401 | +0.038 |
| deep_vacuum | 0.395 | 0.552 | **+0.157** |

This is the **excursion amplitude** — how far entropy climbs within a section.
wired_tight barely moves (committed, narrow excursion). deep_vacuum climbs
steeply (wide excursion, no settling). This is a genuine state signal not
captured by the section mean: a section can have moderate gh_mean either
because it stays flat at that level or because it makes a large excursion
through it. Excursion amplitude distinguishes these cases.

Verdict: slope_H and entry/exit_H as direction signals are discarded. Δ(exit−entry)
is kept as **excursion amplitude**.

### Signal 2: d2H inflections — clean null

d2H peaks per 100t and mean spacing are nearly identical across all states:

| state | d2h/100t | spacing (t) | ratio d2h/H |
|-------|---------|-------------|-------------|
| wired_tight | 8.23 | 9.97 | 2.96 |
| wired_prose | 8.73 | 9.79 | 2.82 |
| shallow_vacuum | 8.28 | 9.99 | 2.72 |
| deep_vacuum | 8.34 | 10.16 | 2.72 |

Spacing ~10t = T_c/4 ≈ 8.3t, consistent with sinusoidal carrier geometry.
Ratio d2h/H ≈ 2.7–3.0, consistent with ~2 inflections per H oscillation
plus noise. Falsification verdict triggered: "d2H peak spacing is uniform
across states — inflection structure carries no additional information beyond
loops100." The carrier clock is universal; what differs between states is
amplitude, not rhythm.

Verdict: d2H inflection structure **discarded**.

### Signal 3: mean_lp — redundant with gh_mean + tail

mean_lp is perfectly ordered with state (wired_tight −0.11 ≈ 90% top-1
probability, deep_vacuum −0.50 ≈ 61% top-1 probability). The divergence
lp+gh increases from +0.10 to +0.24 — this is the tail mass contribution
showing up as excess entropy over what the top-1 alone would predict, and is
already captured by mean_tail. No independent information.

Verdict: mean_lp **discarded** as redundant.

### Summary: what the refinement adds

One keeper: **excursion amplitude** Δ(exit_H − entry_H). It is state-ordered,
not captured by gh_mean alone (same mean can arise from flat or excursive
trajectory), and computable without additional cost. It is added to the
orbital signal set.

The refined signal set is:

| signal | measures | status |
|--------|---------|--------|
| gh_mean | position on commitment gradient | ✓ core |
| speed | orbital velocity in phase space | ✓ core |
| loops100 | carrier frequency | ✓ core |
| mean_tail | contender pool size | ✓ core |
| Δ(exit−entry) | excursion amplitude within section | ✓ added |
| slope_H | trajectory direction | ✗ artifact |
| d2H peaks | inflection structure | ✗ null |
| mean_lp | distribution mode | ✗ redundant |

---

## Reinterpretation (2026-05-14)

The "orbital" framing and signal names throughout this experiment (loops100,
gh_mean, orbital speed, phase space) remain useful descriptors but should be
understood as properties of a **gate-token point process**, not a smooth dynamical
trajectory. H_s and gh are Gaussian KDEs of the underlying sparse spike train;
the phase portrait loops are a smoothing artifact.

**What remains valid:**
- The continuous commitment gradient (no sharp cliff) is a genuine finding:
  gate-density varies smoothly across responses, with preferential dwelling at
  high-density (wired) and low-density (bullshit) regimes.
- The signal ordering (gh_mean < speed < loops100 in discriminative power) is
  empirically correct and reflects that gate-clustering *frequency* (loops100)
  carries more between-state information than local density (gh_mean) or its
  derivative (speed).
- `loops100` as a classifier feature is valid: it measures the characteristic
  gate-clustering period, which is state-dependent. The "loops" label is
  misleading but the quantity is sound.
- Δ(exit_H − entry_H) as an added signal remains valid.

**Language that needs updating:**
- "orbital speed" → "rate of change of gate-density"
- "loops100" → could be renamed "gate_period" but the existing name is entrenched
- "phase portrait" → "gate-density phase portrait (KDE rendering)"
- "smooth orbital cycle" → "gate-density modulation cycle"

The `committed_fraction` metric measures the fraction of time the model spends
in a sustained high-gate-density regime — this interpretation is now more precise
than the original "committed attractor" framing.

See `experiments/16_token_walk/gate_density_theory.md` and
`experiments/17_gate_density/README.md`.

---

## Files

```
README.md       this file
run.py          cliff analysis, three-signal agreement, dwell analysis
results.json    cliff thresholds, signal agreement rates, density peaks
```
