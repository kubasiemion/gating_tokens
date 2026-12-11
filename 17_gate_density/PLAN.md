# Experiment 17 — Gate-density reconstruction of carrier

## Claim to test

The carrier frequency visible in FFT(H_s) matches the carrier in the
**unsmoothed** gate-token point process FFT(g_θ), without any shared
smoothing kernel.

If true: H_s is an indirect KDE estimator of gate-density. The carrier
is a property of gate-token clustering, not of the smoothing kernel.

## Data

`classify_orbital_flash_log.jsonl` — same 31 entries as Test 3'.
No new API calls.

## Method

For each entry (n_tokens ≥ 150):

1. Compute H_raw from top_lps
2. Compute H_s = gaussian_filter1d(H_raw, σ_H=4)
3. Compute PSD_orig = FFT(H_s − mean); extract S_orig (band power in
   [0.015, 0.055]) and f_orig (peak frequency within band)
4. Compute gate indicator g_θ[t] = 1 if H_raw[t] > θ else 0
   - **Primary θ**: 75th percentile of H_raw per entry
     (robust: flags top quarter of H values as gates; avoids the
     median's mistake of labelling half all tokens as gates)
   - Sensitivity sweep: P{50,60,70,75,80,90}
   - Also: Otsu threshold (maximises between-class variance)
5. Compute PSD_gate = FFT(g_θ − mean) — **no smoothing** (primary)
   Extract S_gate, f_gate
6. Secondary: repeat step 5 with gaussian_filter1d(g_θ, σ_gate) for
   σ_gate ∈ {4, 8, 16} to show convergence toward H_s as σ_gate grows
7. z-score: lightweight permutation test (200 shuffles of H_raw)
   to flag significant entries for f comparison

## Why unsmoothed is the genuine test

Smoothing g_θ with the same σ=4 kernel as H_s is nearly circular:
both signals are monotone transforms of H_raw passed through the same
filter. Shared kernel → shared spectral content almost by construction.

The unsmoothed g_θ shares no kernel with H_s. If they agree on carrier
frequency, the claim is confirmed non-trivially.

The σ_gate sweep serves as a secondary demonstration: if r increases
monotonically with σ_gate, it shows that smooth H_s converges to the
KDE of the gate process as bandwidth grows — confirming the KDE
interpretation rather than testing it.

## Comparison metrics

**A. Band-power correlation** (most robust — no peak-finding)
   Pearson r(S_orig, S_gate) across all 31 entries.
   Primary prediction: r > 0.6 for θ=P75, σ_gate=0.

**B. Peak-frequency match** (direct carrier test)
   |f_orig − f_gate| per entry; mean ± std.
   Only for z > 2 entries (carrier real enough to have a peak).
   Primary prediction: mean |Δf| < 0.01 cycles/token.

**C. PSD shape correlation** (strongest test)
   Per-entry Pearson r between PSD_orig and PSD_gate across f ≤ 0.12.
   Primary prediction: mean r_shape > 0.4 for unsmoothed; rises with σ_gate.

## Output

- Table: idx, model, n, z, f_orig, f_gate, |Δf|, S_orig, S_gate, r_shape
- Aggregate: r_band, r_freq (z>2), mean |Δf|, mean r_shape
- σ_gate sweep summary: r_band vs σ_gate at θ=P75
- Plot (--plot):
  - scatter.png — 2×2: (S, f) × (σ_gate=0, σ_gate=4), diagonal=perfect match
  - heatmap_NN.png — r_shape vs (θ_pctile, σ_gate) for one entry

## What would falsify the claim

- r_band < 0.3 at primary settings (gate density and H_s spectrally unrelated)
- f_gate systematically offset from f_orig (biased, not just noisy)
- r_shape near zero at all σ_gate (completely different spectral structure)
- r_band doesn't increase with σ_gate (smoothing g_θ doesn't converge to H_s)

## Open questions / risks

1. Short sequences (n < 200): ~6 FFT bins in carrier band — peak estimates coarse.
   Handled: flag in table; r_band uses all entries; f comparison weighted by n_tokens.

2. Entries with no real carrier (z ≤ 2): f_orig and f_gate are both noise peaks.
   Handled: exclude from metric B; include in metric A.

3. If r_band(σ_gate=0) ≈ 0 but r_band(σ_gate=16) ≈ 0.8: claim holds but at coarser
   scale — gate-density at fine resolution doesn't match H_s, only after heavy
   smoothing. Interesting: implies the carrier period >> typical gate cluster width.

## Files

```
experiments/17_gate_density/
    PLAN.md           — this file
    gate_density.py   — script
    plots/            — scatter.png, heatmap_NN.png
```

## Commands

```bash
cd classifier

# full run:
python experiments/17_gate_density/gate_density.py

# with plots (median-z entry for heatmap):
python experiments/17_gate_density/gate_density.py --plot

# specific heatmap entry:
python experiments/17_gate_density/gate_density.py --plot --heatmap-idx 9

# faster (fewer shuffles):
python experiments/17_gate_density/gate_density.py --n-shuffle 100
```
