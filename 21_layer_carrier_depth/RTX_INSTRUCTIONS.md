# Exp 21 — RTX Instructions: Layer Carrier Depth

**For:** RTX CC (Alice)
**Repo:** cognitive-architecture (cuda project, `classifier/` directory)
**Log back to:** ALICE_LOG.md in this file's directory, same format as chess log

---

## What you are testing

**Prediction:** In a deep language model, the carrier frequency (gate-density
rhythm, ~3 cycles/100t) stabilises at a lower layer than the committed/uncommitted
regime distinction first appears.

Notation:
- `L_carrier` = layer at which carrier freq first stabilises (within 0.5 of final-layer value)
- `L_regime`  = layer at which balanced accuracy for committed vs leisure first ≥ 75%

Prediction: **L_carrier < L_regime**

Falsification: L_carrier ≥ L_regime (both emerge together or carrier is deeper).

---

## Setup

```bash
# Pull latest
git pull

# Install (if not already present)
pip install transformer_lens

# Work from classifier/
cd classifier
```

Data files are already in `classifier/`:
- `classify_compare_log.jsonl` — 74 entries, GPT-4o + Gemini responses,
  labelled `reasoning` (committed) or `bullshit` (leisure)

---

## Run

```bash
python experiments/21_layer_carrier_depth/measure_layer_h.py \
  --log classify_compare_log.jsonl \
  --model EleutherAI/pythia-1.4b \
  --n_committed 20 \
  --n_leisure 20 \
  --max_seq_len 512 \
  --out runs/layer_carrier_depth/
```

**What this does:**
1. Loads 20 committed + 20 leisure (prompt, response_text) pairs from compare_log
2. For each pair, runs Pythia in teacher-forcing mode on `prompt + " " + response_text`
3. Uses `run_with_hooks` (not `run_with_cache`) — hooks compute H(t) inline at each
   layer and discard the residual stream immediately. Peak memory = one RS at a time.
4. Each sequence is capped at `--max_seq_len` tokens (prompt+response combined)
5. Analyses only the **response-token positions** (not the prompt prefix)
6. Computes carrier frequency (detrended FFT peak) and balanced accuracy at each layer

Expected runtime: ~15 min on RTX 4090 for 40 samples × 25 layers.

**If still OOM:** lower `--max_seq_len 256`. This reduces the response-token window
but the carrier at ~3 cycles/100t needs only ~60 tokens to detect.

**If Pythia-1.4B fails to download:** use `--model EleutherAI/pythia-410m` (6 layers,
410M params — shallower but still valid as a proof of concept).

---

## Outputs (written to `runs/layer_carrier_depth/`)

- `layer_stats.tsv` — per-layer: carrier_freq_mean, carrier_freq_std, regime_acc,
  H_mean_committed, H_mean_leisure
- `summary.txt` — L_carrier, L_regime, verdict (CONFIRMED / FALSIFIED / WARNING)
- `profile.png` — 2-panel plot: carrier freq vs layer, regime accuracy vs layer,
  vertical lines at L_carrier and L_regime

---

## Sanity checks (run before trusting results)

1. **Final layer carrier ~3 cycles/100t.** The cuda pipeline measured ~3 loops/100t
   on language text. If Pythia final-layer carrier is ≤ 1 or ≥ 8, something is
   wrong with the projection.

2. **Layer-0 carrier absent or noisy.** Raw embeddings should not show a carrier
   (z-score < 2). If there is a carrier at layer 0, report it — it means the carrier
   is encoded in the token embeddings themselves, which is a finding.

3. **Regime accuracy at layer 0 near 50%.** Raw embeddings should not separate
   committed from leisure. If they do, the signal is in the prompt, not the
   generated continuation — report it.

4. **H_mean_committed < H_mean_leisure at the final layer.** The committed responses
   (GPT-4o reasoning) should have lower mean H than leisure (bullshit) when seen
   through Pythia. If not, the regime labels don't transfer to Pythia — report it
   and the rest of the analysis is still valid as a measurement, just the comparison
   to ground truth is weakened.

---

## If L_regime never reaches 75%

Report the maximum accuracy achieved and at which layer. The layer profile is still
informative even if the threshold is not crossed. Note that the labels come from
GPT-4o classification; if Pythia generates qualitatively different text for the same
prompts, the regime distinction may be weaker or absent. This is a known risk —
flag it in the log.

---

## What to report in ALICE_LOG.md

Required:
- Whether sanity checks 1–4 passed
- L_carrier, L_regime (or "not reached"), verdict
- The full layer-profile table (carrier_freq_mean, regime_acc per layer)
- Whether the final-layer carrier matches the expected ~3 cycles/100t

Optional but valuable:
- Whether carrier_z (significance vs permutation null) tracks carrier_freq across layers
- Whether H_mean separation (committed vs leisure) grows monotonically with depth
  or shows a phase transition at a specific layer

Commit `runs/layer_carrier_depth/` and push before writing the log entry.
