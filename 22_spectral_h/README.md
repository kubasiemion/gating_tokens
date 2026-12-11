# Experiment 22 — Spectral Features of H(t): Correlation with Existing Signals

## Conjecture

The committed/uncommitted distinction manifests in spectral structure beyond
mean carrier frequency. Specifically:

**C1 — Carrier bandwidth:** committed responses have a narrower spectral peak
in the carrier band (2–6 cycles/100t) — more clock-like, more periodic. Leisure
responses have a broader or absent peak — the gate-density rhythm is present but
less regular.

**C2 — Low-frequency power:** the slow regime drift (gh signal, timescale >>T_c)
contributes distinct low-frequency power (<1 cycle/100t). This component should
correlate with the *shape* of the H(t) arc (preamble descent, coda ascent) but
not with mean_H directly.

**C3 — Spectral entropy:** a more committed response has a more peaked spectrum
(lower spectral entropy — most power in the carrier band). A leisure or bullshit
response has a flatter spectrum (power spread across all frequencies — higher
spectral entropy).

**Primary falsification:** all three spectral features are redundant with mean_H
(Spearman r > 0.8 for each). If so, the FT adds no signal beyond what the mean
already captures — the spectrum is fully determined by the amplitude distribution,
not by the temporal structure.

**Secondary falsification (C1):** carrier bandwidth does not differ between
wired_tight and deep_vacuum responses matched on mean_H. If two responses have
the same mean entropy but different regimes, their bandwidths should still differ
if C1 holds.

---

## Design

### Dataset

Both classify logs:
- `classify_compare_log.jsonl` — primary (GPT-4o + Gemini Flash, mixed regimes)
- `classify_orbital_flash_log.jsonl` — secondary (Flash heavy)

Filter: `n_tokens >= 80` (minimum for reliable FFT at carrier frequencies).
Expected N: ~800–1200 (response, model) pairs after filtering.

### H(t) computation

From `top_logprobs` (5 log-probabilities per token position):

```python
lps = np.array(entry['responses'][model]['top_logprobs'])  # (n_tokens, 5)
probs = np.exp(lps)
probs_norm = probs / probs.sum(axis=1, keepdims=True)
H = -(probs_norm * np.log(probs_norm + 1e-12)).sum(axis=1)
```

This is exactly H_top5 as computed throughout the cuda experiments.

### Spectral features (per response)

**Step 1: detrend.** Subtract a degree-2 polynomial fit to remove the preamble/coda
arc (same as carrier pipeline in exp 01 / chess §11).

**Step 2: FFT** on detrended H(t). Frequencies in cycles/100t.

**Step 3: extract three features:**

```
carrier_power    = mean power in [2.0, 6.0] cycles/100t band
low_freq_power   = mean power in [0.0, 1.0] cycles/100t band  
spectral_entropy = -sum(p * log(p))  where p = power/sum(power) over all freqs
```

For `carrier_bandwidth`: fit a Gaussian to the spectral peak in [1.5, 8.0]
cycles/100t; FWHM of the fit is the bandwidth. If no clear peak (peak power
< 2× mean power in band), bandwidth = NaN and the response is excluded from C1
analysis.

### Existing signals to correlate against

From stored features and labels per (response, model):

| Signal | Source |
|---|---|
| `mean_H` | `features['mean_H']` |
| `std_H` | `features['std_H']` |
| `regime` | `full_synth_label` (wired_tight / wired_prose / shallow_vacuum / deep_vacuum / bullshit) |
| `carrier_freq` | Re-computed here (FFT peak in carrier band, as in exp 01) |
| `n_tokens` | `n_tokens` |

### Analysis

**Primary:** Spearman correlation matrix: [carrier_power, low_freq_power,
spectral_entropy, carrier_bandwidth] × [mean_H, std_H, carrier_freq]. If all
correlations |r| > 0.8, spectral features are redundant — report and close.

**Secondary (C1):** within regime-matched pairs (wired_tight vs deep_vacuum,
matched on mean_H within ±0.1 nats), compare carrier_bandwidth. Mann-Whitney U.

**Tertiary:** scatter plots: spectral_entropy vs mean_H (are there
outliers — high mean_H but narrow bandwidth, or vice versa?), coloured by regime.
Outliers are the interesting cases.

### Output

`runs/spectral_h/features.tsv` — one row per (entry_id, model):
columns: entry_id, model, n_tokens, mean_H, std_H, regime, carrier_freq,
carrier_power, low_freq_power, spectral_entropy, carrier_bandwidth

`runs/spectral_h/correlations.txt` — Spearman matrix + verdict

`runs/spectral_h/scatter.png` — 2×2 grid of scatter plots

---

## STOP

Before running:

1. The detrend removes the preamble/coda arc, which is real structure. If C2
   (low-frequency power tracks regime drift) is correct, detrending will remove
   exactly the signal you're looking for. Consider running with and without
   detrend to test C2: with detrend tests C1/C3; without detrend tests C2.

2. The carrier_freq and carrier_bandwidth are not independent of mean_H when
   responses are short. For n_tokens < 80, the FFT resolution is ~1.25
   cycles/100t — too coarse to distinguish 3.0 from 4.0. The n_tokens >= 80
   filter is a minimum; prefer n_tokens >= 120 for bandwidth estimation.

3. `full_synth_label` is a classifier output, not ground truth. The correlation
   analysis treats it as regime ground truth. Any spurious correlations between
   spectral features and regime are potentially circular (the classifier used H
   features to assign labels). Check whether the correlation holds when regime is
   replaced by mean_H directly.
