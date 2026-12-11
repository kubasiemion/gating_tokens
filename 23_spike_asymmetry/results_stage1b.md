# Exp 23 — Stage 1b Results

## Data

858 responses: classify_compare_log, classify_orbital_flash_log,
classify_compare_flash_log, classify_long_log, plus raw individual files
(copilot, gemini_thinking, opus3, gpt_web — reasoning/bullshit/filler categories).

File labels not used for regime split — unreliable (aspirational prompting
categories from early pipeline). Regime proxy computed from H(t) directly:
`committed_frac` = fraction of tokens below Otsu θ per response.

Split: top tercile (committed_frac ≥ 67th percentile) = high-cf; bottom
tercile (committed_frac ≤ 33rd percentile) = low-cf. Middle tercile excluded
from regime-stratified analysis.

6,048 gate token windows (W=45, minimum gate separation 47 tokens).

## Results by measure

### S1 — Spectral entropy of H(t) in pre/post windows

Post-gate spectral entropy < pre-gate: H is more spectrally concentrated
(more periodic) after the gate token.

| Subset | n | mean delta | median delta | <0 frac | p(delta<0) |
|---|---|---|---|---|---|
| ALL | 6048 | +0.0027 | −0.0012 | 0.503 | 0.240 ✗ |
| high-cf (committed) | 1996 | **−0.0069** | **−0.0075** | **0.520** | **0.0095 ✓** |
| low-cf (leisure) | 2000 | +0.0118 | +0.0045 | 0.489 | 0.891 ✗ |

S1 holds in committed responses, null in leisure. The post-gate H is more
spectrally concentrated specifically when the response is in a high committed-
fraction regime. In leisure, the effect is absent and possibly reversed.

### S2 — Carrier-period ACF delta (lags 20–40, post − pre)

Post-gate H shows stronger autocorrelation at carrier-period lags.

| Subset | n | mean delta | median delta | >0 frac | p(delta>0) |
|---|---|---|---|---|---|
| ALL | 6048 | +0.0030 | +0.0019 | 0.524 | <0.0001 ✓ |
| high-cf (committed) | 1996 | +0.0034 | +0.0012 | 0.514 | 0.057 ✗ |
| low-cf (leisure) | 2000 | **+0.0031** | **+0.0029** | **0.539** | **<0.0001 ✓** |

S2 holds in leisure responses and in the aggregate, borderline null in
committed. Post-gate H is more autocorrelated at carrier-period lags in
leisure generation.

### S3 — dH/dt variance delta (post − pre)

| Subset | n | mean delta | <0 frac | p(delta<0) |
|---|---|---|---|---|
| ALL | 6048 | +0.0256 | 0.431 | 1.000 ✗ |

Wrong direction throughout. Post-gate dH/dt variance is higher, not lower.
Confirmed artifact from Stage 1: gate tokens are local H maxima; the post-
window includes the descent plus the next ascent, increasing sign reversals
in dH/dt regardless of phase structure. S3 uninformative as designed.

## The dissociation

S1 and S2 each hold — but in opposite regime populations:

| Measure | Committed | Leisure |
|---|---|---|
| S1 spectral entropy ↓ (more concentrated) | ✓ p=0.010 | ✗ |
| S2 carrier-period ACF ↑ (more periodic) | ✗ (p=0.057) | ✓ p<0.0001 |

This is not a noise artifact — the split is computed from H(t) itself, not
from unreliable file labels. The two measures are tracking different structure
in different parts of the phase portrait.
