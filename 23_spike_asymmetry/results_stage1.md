# Exp 23 — Stage 1 Results

## Data

164 responses, n_tokens ≥ 80, from classify_compare_log, classify_orbital_flash_log,
classify_compare_flash_log, classify_long_log. Models: GPT-4o, Gemini 2.5 Flash.

Gate tokens: 28,965 total. Plateau-excluded: 62. Valid for asymmetry analysis: 28,903.

## Spike shape asymmetry

| Filter | n | mean ratio | median ratio | >1 fraction |
|---|---|---|---|---|
| All valid (both slopes, non-plateau) | 28,903 | +2.537 | +0.989 | 0.436 |
| Isolated spikes (entry>0.05, exit>0.05) | 20,023 | +1.215 | +1.000 | 0.498 |

The mean is inflated by outliers (extreme positive ratios when entry_slope is small).
The median and the >1 fraction are the reliable statistics.

**Median asymmetry ratio = 1.000 exactly. >1 fraction = 0.498.**

The spikes are symmetric. Exit slope and entry slope are indistinguishable:
- mean entry_slope = 0.162, mean exit_slope = 0.164
- median entry_slope = 0.174, median exit_slope = 0.176

MWU p(ratio > 1.0) = 1.00 — the alternative of steeper exit is maximally unsupported.

## Pre/post autocorrelation

Measured on detrended H(t), lag-1 Pearson autocorrelation in W=15 windows before
and after each gate token. Valid windows: 27,499.

| Statistic | Value |
|---|---|
| mean delta_ac (post − pre) | −0.0036 |
| median delta_ac | −0.0016 |
| >0 fraction | 0.498 |
| MWU p(post > pre) | 0.930 |

**Null result.** Pre and post autocorrelation are indistinguishable.

## Crossing gate tokens

Gate tokens within ±10 of a classifier boundary crossing (nn_p threshold = 0.5).

| Direction | n | mean ratio |
|---|---|---|
| C→U | 3,458 | −2.056 |
| U→C | 3,618 | −1.856 |

The negative means are driven by extreme outliers — the ratio is unstable when
entry_slope is near zero. 84% of crossing gate tokens have positive ratios, but
extreme negative outliers dominate the mean. The crossing analysis is unreliable
at this granularity.

## Verdict

**NEITHER measure shows the predicted asymmetry.**

Both predictions fail cleanly:
- P1 (post-gate autocorrelation higher): null, delta ≈ 0
- P2 (exit slope steeper than entry): null, median ratio = 1.000
