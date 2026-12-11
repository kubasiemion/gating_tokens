# Exp 24 — Tail Lead Results

## Data

856 responses, 13,417 gate tokens with valid ±20 windows.
2 responses skipped (too few gate tokens).

## Peri-gate profile shape

Mean tail_mass and H, aligned to gate t=0 (selected as H > Otsu θ):

| offset | tail_mass ALL | H ALL | tail_mass high-cf | tail_mass low-cf |
|---|---|---|---|---|
| −20 (baseline) | 0.0296 | 0.420 | 0.0111 | 0.0527 |
| −8  | 0.0302 | 0.405 | 0.0104 | 0.0550 |
| −4  | 0.0278 | 0.378 | 0.0088 | 0.0513 |
| −1  | 0.0192 | 0.287 | 0.0061 | 0.0381 |
|  0 (gate) | 0.0682 | 0.973 | 0.0444 | 0.0925 |
| +1  | 0.0389 | 0.519 | 0.0209 | 0.0623 |
| +8  | 0.0326 | 0.448 | 0.0134 | 0.0576 |

**Profile shape — tail_mass:** flat from t=−20 to t=−8, then gradual dip
from t=−4 to t=−1 (0.030 → 0.019, −35% relative), spike at gate (0.068,
+130% from baseline), rapid recovery, baseline by t=+8.

**Profile shape — H:** monotonic descent in pre-gate window (0.42 → 0.29),
spike at gate (0.97), rapid partial recovery, settling above baseline post-gate.

**Profile shape — residual tail (H regressed out):** flat throughout pre-gate
and post-gate windows. Slight negative dip at t=0 (−0.012), meaning the gate
token's tail_mass is lower than H would predict. Concentration of competition
is within the top-5 at gate tokens; tail is relatively quieter than expected.

## Surrogate verdict

| Statistic | Observed | Surrogate mean z | Confirmed? |
|---|---|---|---|
| Pre-gate dip depth | −0.0104 | z=−0.47 | NULL |
| Lead time (tail before H) | −4.1 tokens | z=−0.13 | NULL |

Both inside the AAFT surrogate distribution. Consistent with autocorrelation artifact.

## Lead time breakdown

Mean lead = onset_H − onset_tail. Positive = tail dips before H rises.

| Subset | n | mean lead | >0 frac | Wilcoxon p |
|---|---|---|---|---|
| ALL | 643 | −4.10 | 0.288 | 1.000 |
| high-cf | 135 | −0.24 | 0.585 | 0.335 |
| mid-cf | 119 | −5.39 | 0.218 | 1.000 |
| low-cf | 389 | −5.05 | 0.206 | 1.000 |

Regime interaction (high-cf lead > low-cf lead): MW p < 0.001.

**Direction:** negative lead means H onset precedes tail onset — H rises before
tail dips, not the other way. In leisure responses the lag is ~5 tokens. In
committed responses the lag is near zero (−0.24, not significant). The surrogate
does not confirm either result.

## Interpretation

**Null against surrogate.** The pre-gate tail suppression (−35% dip over 4
tokens before gate) is within the AAFT distribution. The profile shape is
explained by H(t)'s autocorrelation structure: as H descends in the pre-gate
window, the top-5 sum rises (H and tail anti-correlate at r ≈ 0.62), so tail
passively drops. The dip is not an independent signal.

**Gate token tail spike is real but uninterpretable here.** At t=0, tail_mass
rises to 2.3× baseline. This reflects genuine distributional broadening at
competitive positions — not just top-5 spread, but probability also escaping
into rank 6+. However, this is captured by the same autocorrelation that drives H.
The residual tail at t=0 is slightly negative: gate tokens concentrate competition
within top-5 more than rank-normalized H predicts.

**Committed responses, near-zero lead.** The near-zero lag in high-cf responses
(mean −0.24, >0 frac 0.585) is consistent with tail and H moving together, or
slightly with tail leading. Not statistically significant, not surrogate-confirmed.
Worth noting without overclaiming.

**Instrument floor (STOP 4 from README).** The top-5 proxy censors tail_mass
at low-H tokens, where the suppression would be strongest. Pre-gate baseline
tokens are in committed execution (low H, top-5 sum near 1), so tail_mass ≈ 0
at baseline. Any suppression below an already-floored value is undetectable.
The null result is partially explained by instrument insensitivity in the regime
where the signal is predicted.

## Status

The prospective cleansing (8-token lead of constraint resolution before gate) is
not detectable with the top-5 tail proxy. It may not exist at this scale, or it
may exist but be below the floor of this instrument. The RTX full logit access
is the correct next instrument. SV tail mass (Exp 03) reached the same conclusion
from a different angle — both point to a signal that lives at ranks beyond top-5
and requires full logit access to test cleanly.
