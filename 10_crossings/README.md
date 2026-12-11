# crossings — Committed/uncommitted transition events

*Started 2026-04-20 · experiments/10_crossings/*

---

## Origin

The sample phase portrait (sample.png) shows a GPT-4o response with a sharp
committed→uncommitted transition at token ~97. The inflection is visible
directly in the raw H trace and as a trajectory crossing in the phase portrait
— it is not a classification artifact.

Exp 08 found no cliff at the **population level**: the section-mean distribution
of (speed, gh_mean) is unimodal and continuous. This image shows a sharp
transition at the **individual level**. These are compatible.

Reconciliation: different responses cross the committed/uncommitted boundary
at different token positions and at different H values. When section means are
pooled, the crossings are smeared into a continuous distribution. The
population distribution is continuous because the transition locations are
distributed, not because the transitions themselves are gradual.

This experiment looks at the instance-level transition events directly,
without using the legacy k4 or NN classifier labels.

---

## Design principle

The legacy four-state taxonomy (wired_tight, wired_prose, shallow_vacuum,
deep_vacuum) is useful as a position label on the committed/uncommitted
manifold. It is not the right unit for studying transitions. The natural unit
is the **crossing event**: a sustained change in gh(t) from one side of a
threshold to the other.

The threshold θ = 0.50 is defined from the data:

    midpoint( wired_prose token mean, shallow_vacuum token mean )
    = midpoint( 0.406, 0.616 ) = 0.511 → rounded to 0.50

This places the threshold between the committed zone (wired_tight + wired_prose,
both < 0.41 at token level) and the vacuum zone (shallow_vacuum + deep_vacuum,
both > 0.61). It is not derived from the classifier — it is the natural gap
in the centroid positions found independently by k-means.

A crossing requires the trajectory to sustain the new state for at least
MIN_RUN = 15 tokens (to suppress sub-carrier-cycle noise). This corresponds
to roughly T_c/2, the half-period of the carrier oscillation.

---

## Measurements

**Per crossing event:**

- `crossing_type`: C→U (committed to uncommitted) or U→C
- `token_pos`: token index of the crossing
- `frac_pos`: token_pos / response_length (relative position in response)
- `H_at_crossing`: gh(t) value at the crossing token
- `pre_mean_gh`: mean gh(t) in the phase before the crossing
- `post_mean_gh`: mean gh(t) in the phase after the crossing
- `pre_duration`: tokens in the phase before the crossing
- `post_duration`: tokens in the phase after the crossing
- `sharpness`: mean |d(gh)/dt| in a window around the crossing

**Per response:**

- `n_crossings`: total crossings (after run-length filtering)
- `n_CU`: committed→uncommitted crossings
- `n_UC`: uncommitted→committed crossings  
- `first_crossing_type`: type of first crossing
- `first_crossing_token`: position of first crossing
- `committed_fraction`: fraction of tokens with gh(t) < θ
- `deepest_gh`: min gh(t) in response (deepest committed moment)
- `peak_gh`: max gh(t) in response (furthest into vacuum)
- `finish_reason`: stop or length

---

## Conjectures

1. Most responses begin in the committed zone (gh(0) < θ): consistent with
   exp 09 finding that preambles descend to low H. The first crossing is
   predominantly C→U.

2. The distribution of n_crossings is heavy at 0 and 1. Most responses either
   stay committed throughout or cross once. Multiple crossings exist but are
   minority.

3. Reasoning responses have lower committed_fraction than expected — they commit
   deeply but briefly, then cross to vacuum for the conclusion. Bullshit
   responses have higher committed_fraction or never commit at all.
   (This may invert the naive expectation.)

4. Crossing sharpness is bimodally distributed: sharp crossings (succession
   events, pool suddenly pruned or reopened) and gradual drifts. Sharp crossings
   have higher |d(gh)/dt| at the transition.

5. first_crossing_token scales with response length — longer responses cross
   later in absolute tokens but at similar fractional position.

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| Most gh(0) > θ (start uncommitted) | Preamble descent (exp 09) does not generalise; most responses open in vacuum |
| n_crossings ≈ 0 for most responses | Responses are monostable — they pick a regime and stay; no dynamics |
| n_crossings uniformly distributed | Crossings are random noise, not structured events |
| Crossing sharpness unimodal | No distinction between succession events and gradual drift |
| Committed fraction uncorrelated with regime label | The threshold θ does not carve the committed/uncommitted distinction |

---

## Connection to prior experiments

- **Exp 08**: found continuous population distribution — explained here as
  averaging over distributed crossing locations
- **Exp 09**: preamble descends (C at start), coda ascends (U at end) — this
  experiment characterises the body crossings between those boundaries
- **Exp 05** (tail_trace): pool clears ~8 tokens before classifier boundary —
  the crossing sharpness analysis may recover this prospective signal
- **P2**: succession events are the mechanism by which committed wiring changes.
  A C→U crossing is the dissolution of a committed state; a U→C crossing is
  the establishment of a new one.

---

## Results (2026-04-20)

GPT-4o. 699 responses processed (18 too short). 1157 crossing events total.
Threshold θ=0.50, min_run=15 tokens.

### Crossing distribution

| n_crossings | count | fraction |
|-------------|-------|---------|
| 0 | 228 | 32.6% |
| 1 | 161 | 23.0% |
| 2 | 117 | 16.7% |
| 3 | 82 | 11.7% |
| 4+ | 111 | 15.9% |

One third of responses are monostable — they pick a zone and stay. The rest
are dynamic, with a long tail of frequent crossers.

### Preamble conjecture confirmed at scale

87.7% of responses start committed (gh(0) < θ). First crossing type is C→U
in 85% of cases (401 C→U vs 70 U→C as first event). The preamble descent
(exp 09) is universal — the model nearly always opens in the committed zone.

More C→U crossings than U→C overall: 724 vs 433 (ratio 1.67). The trajectory
exits commitment more than it re-enters it. Consistent with the coda ascent
finding in exp 09: responses tend to end uncommitted (51.4% end uncommitted).

### Regime breakdown — classifier-free

| regime | n_crossings | committed_fraction | deepest_gh | gh_end |
|--------|------------|-------------------|-----------|--------|
| reasoning | 1.11 | **0.924** | 0.078 | 0.251 |
| filler | 1.71 | 0.800 | 0.208 | 0.490 |
| bullshit | 2.13 | **0.260** | 0.319 | 0.764 |

This is the committed_fraction read directly from raw gh(t) — no k4 labels,
no NN classifier. The separation is stark:
- Reasoning: 92% committed time, rarely crosses, ends in committed zone
- Bullshit: 74% uncommitted time, crosses twice on average, ends in deep vacuum

Note: reasoning responses have deepest_gh=0.078 — they reach nearly H=0 at
their most committed point. Bullshit responses never reach below 0.319.

### Crossing geometry

H_at_crossing: mean=0.503 (SD=0.003). Crossings happen at the threshold with
near-zero variance — the gh trajectory passes through θ smoothly. This
validates the threshold choice.

C→U: pre_gh=0.388 → post_gh=0.601 (Δ=+0.213)
U→C: pre_gh=0.570 → post_gh=0.407 (Δ=−0.164)

The asymmetry (Δ=+0.213 vs −0.164) means exits from commitment reach further
into vacuum than re-entries pull back into commitment. Commitment is a stronger
attractor than vacuum (consistent with exp 08 dwell fractions: 37.5% wired_tight
vs 16.4% deep_vacuum for GPT-4o).

### Stop vs length

stop responses: 33.9% end committed (66.1% end in vacuum)
length responses: 59.2% end committed

Length-truncated responses are cut mid-committed-run — the model is still in
its groove when the budget runs out. Stop responses naturally end during the
ascending coda (exp 09 finding).

### Sharpness — gradual drift dominates

Sharpness distribution is smooth (not bimodal as conjectured).
mean=0.00598, p75=0.00789, p95=0.01143. The heavy gh smoothing (σ≈16.6t)
absorbs the sharp succession events that exp 05 found at the 8-token
timescale. To recover succession-event sharpness, tail mass velocity at
the crossing would be needed.

Falsification verdict: sharpness bimodality — **not found** at this
smoothing scale.

### Verification against sample.png

The reference response (UNCOMMITTED, C→U at frac≈0.54) is entirely consistent:
- Starts committed (87.7% of responses do)
- First crossing is C→U (85% are)
- Ends uncommitted in vacuum (66% of stop responses do)
- 1 crossing — the single-crossing modal case (23% of responses)

---

## Files

```
README.md       this file
run.py          crossing detection, per-event characterisation, corpus stats
results.json    corpus crossing statistics (written by run.py)
```
