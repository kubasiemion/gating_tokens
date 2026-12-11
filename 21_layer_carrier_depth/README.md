# Experiment 21 — Layer-by-Layer Carrier and Regime Emergence

## Conjecture

In a deep language model, the carrier frequency (gate-density modulation rhythm)
emerges at lower layers than the committed/uncommitted regime distinction.

Reasoning from the chess model:
- Carrier is local: K=16 tokens sufficient (chess plateau result, §11 of FINDINGS.md)
- Regime distinction requires larger effective span
- Log-depth theorem: span = O(2^depth), so K=16 → ~4 layer-equivalents, K=64 → ~6

The carrier is a lower-layer phenomenon. It reflects the saddle density of the
domain's shift map — readable from local token statistics, which are available
early in the layer stack. The committed/uncommitted distinction requires tracking
long-range attractor pulls, which requires more depth.

**Prediction:**
L_carrier < L_regime

where L_carrier = layer at which H(t) carrier frequency first stabilizes at its
final value, and L_regime = layer at which committed/uncommitted classification
first achieves reliable accuracy.

**Falsification:** L_carrier ≥ L_regime (carrier and regime emerge together, or
carrier emerges later). This would mean the carrier is not a local phenomenon but
requires the same depth as regime tracking — revising the constraint-locality claim.

**Status:** lead. Protocol: run prompts with known regime labels through a model
with hook access. Extract per-layer H(t). Apply existing carrier and regime
pipelines at each layer.

---

## Design

### Model
Pythia-1.4B (EleutherAI) — chosen because:
- TransformerLens support (hook access at every layer)
- 24 transformer layers — enough to see a meaningful profile
- Accessible on RTX or cloud, ~3GB VRAM
- No API needed; full logit distribution available

Fallback: GPT-2 XL (48 layers, TransformerLens supported) or Pythia-6.9B.

Install: `pip install transformer_lens`

### Prompts

Use the existing classify_compare_log.jsonl and classify_orbital_flash_log.jsonl
from the cuda project. These contain responses already labelled committed vs leisure
from the classifier. Select:
- 20 committed responses (committed_fraction > 0.7, from classifier output)
- 20 leisure responses (committed_fraction < 0.3)
- Response length: 80–150 tokens (long enough for carrier detection, short enough
  to run 40 forward passes efficiently)

**Important:** we are running Pythia on the same *prompts* as GPT-4o/Gemini, not
on Pythia's own outputs. The goal is to measure the layer depth at which regime
structure appears in the residual stream, using prompts with externally validated
regime labels. Pythia's carrier/regime will differ from GPT-4o's in absolute value;
what we're measuring is the *depth profile* (at what fraction of total depth do
things emerge), which should be comparable.

### Per-layer H(t) computation

At each token position t during a forward pass, hook the residual stream output
after each transformer block. Project through the unembedding matrix:

```
logits_L(t) = layer_norm(RS_L(t)) @ W_U
H_L(t) = entropy(softmax(logits_L(t)))
```

This gives a full H(t) trace at each layer L = 0, 1, ..., 23.

Layer 0 = embedding output (before any transformer blocks)
Layer L = output of block L-1 (post-attention, post-MLP, post-residual-add)

### Carrier extraction per layer

For each response and each layer:
1. H_L(t) trace over the response tokens
2. Subtract degree-2 polynomial fit (detrend, as in chess §11)
3. FFT → find peak frequency f_L
4. Also compute z-score of peak vs permutation null (10 permutations)

Plot f_L vs layer. Find L_carrier = layer at which f_L stabilizes (< 0.5 cycle/100t
change per additional layer, over the last 5 layers).

### Regime classification per layer

For each response and each layer:
1. Compute mean_H_L (mean of H_L(t) over the response)
2. Classify: committed if mean_H_L < θ, leisure if mean_H_L > θ
   (θ chosen to maximize balanced accuracy on the 40 labelled responses)
3. Record balanced_accuracy_L

Plot balanced_accuracy_L vs layer. Find L_regime = layer at which accuracy first
exceeds 75% (and remains there).

### Output

`runs/layer_carrier_depth/results.tsv` — one row per (response, layer):
columns: response_id, known_regime, layer, mean_H, carrier_freq, carrier_z,
         classified_regime

`runs/layer_carrier_depth/profile.png` — 2-panel figure:
- Panel 1: carrier frequency vs layer (mean ± std across 40 responses)
- Panel 2: regime classification accuracy vs layer
- Both: vertical line at L_carrier and L_regime; annotation of the gap

### Sanity checks

1. At the final layer (L=23), carrier frequency should reproduce the ~3 loops/100t
   result from the cuda experiments. If not, the Pythia projection is broken.
2. At layer 0 (raw embeddings), carrier should be absent or noisy.
3. Regime classification at layer 0 should be near chance (50%).

---

## STOP

Before running:
1. The cuda prompt set uses GPT-4o/Gemini responses. When Pythia generates from
   those prompts, it may produce low-quality responses (wrong domain, incoherent).
   The *prompts* are what matters — the analysis runs on Pythia's *continuations*
   from those prompts. Check that Pythia produces coherent enough text on a few
   examples before running all 40.
2. Alternative: run Pythia on its own completions of simple prompts with known
   difficulty structure (e.g., "List the prime numbers up to 100" = committed;
   "Write a short poem about autumn" = leisure). Cleaner but doesn't connect to
   the cuda experiment labels.
3. The L_carrier / L_regime comparison assumes the same prompts drive both
   measurements. If regime classification is still at chance when the carrier
   stabilizes, that's the prediction confirmed. If they emerge at the same layer,
   that's the falsification — record it and reframe.
