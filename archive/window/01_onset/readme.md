# 01 — Interference onset: minimum window size

## Conjecture

Constructive interference between constraint sub-systems requires a minimum number of
tokens to become measurable. Before that, the window contains only the opening of one
pattern — not enough context for multiple shadows to be simultaneously active.

**Prediction:**
- Below some threshold window size W_min, classifier signal is near chance on all
  prompt types (derivation, mechanistic, discourse)
- Above W_min, the derivation–discourse gap opens up
- W_min is smaller for derivation prompts (algebraic structure forces early alignment)
  than for mechanistic ones (mechanism needs more setup before it constrains)
- The signal-to-noise ratio stabilizes at a characteristic window size; further
  increases add little

**Operationalisation:**
- Run NN + synthetic classifier at WINDOW ∈ {10, 20, 30, 50, 75, 100, 150}
- Use existing raw logprob data (model_comparison_raw.json — no new API calls needed)
- Metric: mean frac_above and full_synth_prob per (window_size, prompt_type, model)
- Plot: signal vs window size, one line per prompt type

## Method

Script: `onset.py`
Data: `../model_comparison_raw.json` (18 runs: 3 prompts × 2 models × 3 runs)

## Results

**Date:** 2026-04-04  
**Data:** 18 runs (3 prompts × 2 models × 3 runs), model_comparison_raw.json  
**Windows tested:** 10, 20, 30, 50, 75, 100, 150 (stride=5)

### Outcome: conjecture falsified — signal is flat from W=10

The predicted onset curve does not appear. The derivation–discourse gap is fully
present at W=10 and does not grow with window size. Representative values (frac_above):

| W   | gpt-4o perp | gpt-4o act | gpt-4o fore | gemini perp | gemini act | gemini fore |
|-----|-------------|------------|-------------|-------------|------------|-------------|
| 10  | 0.551       | 0.416      | 0.267       | 0.916       | 0.669      | 0.561       |
| 50  | 0.551       | 0.344      | 0.102       | 0.972       | 0.799      | 0.565       |
| 150 | 0.566       | 0.274      | 0.020       | 1.000       | 0.886      | 0.517       |

### Interpretation

Interference is not accumulative — it is present in the first tokens. The opening
tokens of a derivation response are immediately over-constrained by the algebraic
structure; discourse tokens are immediately under-constrained. The classifier detects
a *local* property of the distribution, not one that emerges over context.

This shifts the interesting question: not "how wide must the window be" but "does
the signal vary across position in the response, and does that variation carry
information about interference depth?"

### Anomaly: GPT-4o forecasting drops monotonically with window size

GPT-4o forecasting: frac_above 0.267 (W=10) → 0.020 (W=150).  
Gemini forecasting: flat ~0.55 across all window sizes.

Larger windows increasingly suppress GPT-4o on discourse but have no effect on
Gemini. This asymmetry is not predicted by the current frame. One hypothesis: GPT-4o
discourse responses have a coherent opening (low entropy burst) followed by
increasingly diffuse text; wider windows dilute the opening signal. Gemini discourse
responses are uniformly diffuse throughout.

### Next

→ Experiment 03 (prompt perturbation) is now the higher priority — the signal is
robust to window size, so the interesting variable is what activates it in the first
place.
