# Sub-experiment R — Pythia-160M Residual Stream LID (Whitened)

## Question

Do switchboard tokens occupy higher-dimensional local neighbourhoods in the residual
stream of Pythia-160M than interior tokens, measured after per-layer whitening?

This is a methodological correction to Sub-N (Pythia-70M, unwhitened vectors):

1. **Wrong model:** Sub-N used Pythia-70M, which is *at* the joker window. The
   Q3/Q1 signal was expected but not testable (Q3 tokens are too rare in natural
   English text). At 160M, above the joker window, the active signal is SW vs INT
   (Sub-L PS3 confirmed SW/INT inversion at 160M).

2. **No whitening:** Sub-N used raw residual vectors. Raw LID grows with activation
   magnitude across layers and across zones with different norms, making cross-layer
   and cross-zone comparisons unreliable. Per-layer z-score whitening using the
   full-layer distribution removes this confound while preserving relative geometry.

## Pre-registered predictions

| Label | Prediction | Falsification |
|---|---|---|
| PR1 | LID(Q1/SW) > LID(interior) at final layer L12 after whitening | ratio ≤ 1.0 at L12 |
| PR2 | SW/INT ratio grows L0 → peak in L4-L8 → slight compress at L12 | flat or front-loaded |
| PR3 | LID(SW) > LID(middle) > LID(interior) at L12 | middle ≤ INT or middle ≥ SW |

## Method

- Model: Pythia-160M step143000 (12 layers, d_model=768)
- Zone map: derived from 160M embedding table (k-means, k=20; cross-stratum distance;
  bottom 5% = switchboard, 5-25% = middle, top 75% = interior; Q1-Q4 = freq quartiles)
- Corpus: 84 GPT-4o completions from classify_compare_log.jsonl +
  classify_compare_flash_log.jsonl (same as Sub-N)
- Whitening: per-layer z-score using full-layer distribution (all zones pooled)
  This preserves relative geometry within each layer while making layers comparable
- TwoNN: k=4, up to 3000 vectors per (zone, layer)

## Results (2026-06-11, CUDA, 84 texts, 3s)

### Pool sizes at layer 6

| Zone | n |
|---|---|
| Q1 | 1300 |
| Q2 | 48 |
| Q3 | 113 |
| Q4 | 23 |
| middle | 26638 |
| interior | 15041 |

Q2 (n=48) and Q4 (n=23) pools are small — LID estimates for those zones are unreliable.
Q1 (n=1300), Q3 (n=113), middle and interior are reliable.

### Whitened TwoNN LID by zone × layer

| layer | Q1 | Q2 | Q3 | Q4 | middle | interior |
|---|---|---|---|---|---|---|
| L0 (emb) | nan | 0.16 | 0.08 | nan | 0.08 | 0.10 |
| L1 | 1.80 | 3.13 | 2.16 | 3.03 | 3.41 | 1.87 |
| L2 | 1.83 | 3.49 | 2.29 | 3.10 | 3.49 | 2.43 |
| L3 | 1.84 | 3.41 | 2.43 | 3.33 | 3.80 | 2.49 |
| L4 | 1.92 | 4.51 | 2.64 | 3.74 | 4.70 | 3.30 |
| L5 | 2.06 | 4.97 | 2.66 | 3.46 | 5.00 | 3.64 |
| L6 | 2.10 | 5.16 | 2.64 | 3.34 | 4.96 | 3.83 |
| L7 | 2.17 | 5.13 | 2.29 | 3.33 | 4.82 | 3.09 |
| L8 | 2.20 | 5.45 | 2.42 | 2.95 | 5.44 | 3.69 |
| L9 | 2.23 | 5.42 | 2.43 | 2.97 | 5.41 | 3.54 |
| L10 | 2.26 | 4.96 | 2.35 | 2.95 | 5.09 | 4.13 |
| L11 | 2.28 | 5.39 | 2.40 | 3.05 | 4.53 | 2.91 |
| **L12 (fin)** | **2.46** | **6.50** | **2.64** | **3.11** | **5.78** | **4.56** |

### SW/INT ratio (Q1 / interior) by layer

| layer | ratio |
|---|---|
| L1 | 0.967 |
| L2 | 0.752 |
| L3 | 0.741 |
| L4 | 0.582 |
| L5 | 0.564 |
| L6 | 0.549 |
| L7 | 0.704 |
| L8 | 0.596 |
| L9 | 0.631 |
| L10 | 0.547 |
| L11 | 0.783 |
| L12 | **0.540** |

## Findings

### Finding 1: PR1 FALSIFIED — SW has lower LID than interior throughout

At L12: Q1 LID = 2.46, interior LID = 4.56, ratio = 0.540. Switchboard tokens occupy
*lower*-dimensional local neighbourhoods than interior tokens, the opposite of the
prediction. This is consistent across all layers (ratio < 1.0 from L2 onward).

### Finding 2: PR3 FALSIFIED — ordering is middle > interior > Q1

The actual ordering at L12 is middle (5.78) > interior (4.56) > Q1 (2.46).
Both the direction and the ordering are inverted relative to PR3.

### Finding 3: Middle zone has the highest LID throughout

Middle tokens (5–25% cross-stratum distance percentile; moderately boundary-adjacent)
consistently have the highest LID from L4 onward, peaking at L12 = 5.78. Interior tokens
(deep within strata) sit at intermediate LID. Switchboard tokens (most boundary-adjacent)
have the lowest LID.

### Finding 4: PR2 FALSIFIED — ratio is flat and below 1.0 throughout

There is no build-up of SW/INT ratio from L0 to a peak in L4–L8. The ratio drops from
~1.0 at L1 to ~0.55 by L4 and stays there. No mid-network peak, no compression at L12
— the ratio is monotonically low after the first layer.

## Interpretation

The prediction assumed that boundary tokens (Q1/SW) are *more* geometrically complex
because they span multiple strata simultaneously. The data shows the opposite: switchboard
tokens are the most *compressed* in the residual stream. They are the most predictable
syntactically (function words, determiners, punctuation) — the model resolves them early
and with low ambiguity. Interior tokens (content words in clear semantic regions) and
middle tokens (at moderate stratum boundaries) carry more unresolved geometric richness
through the forward pass.

The high-LID finding in Sub-L (Q3/Q1 ≈ 81× in *static embeddings*) reflects the
organisation of the embedding table, not the residual stream dynamics. That ratio does
not survive the forward pass: by L2, Q1 already has lower LID than interior.

## Prediction status

| Prediction | Status |
|---|---|
| PR1: LID(SW) > LID(INT) at L12 | **FALSIFIED** (ratio = 0.540; SW < INT at all layers ≥ L2) |
| PR2: SW/INT ratio grows L0 → peak L4-L8 → compress L12 | **FALSIFIED** (monotonically low, no peak) |
| PR3: LID(SW) > LID(middle) > LID(INT) at L12 | **FALSIFIED** (ordering inverted: middle > INT > SW) |

## Files

- `../subR_160m_normalized_lid.py` — main script
- `results/zone_map_160m.json` — cached zone assignment (built on first run)
- `results/subR_nall_cuda.json` — full results
