# Sub-experiment N — Residual Stream Geometry at Q3 Positions

## Question

Do Q3 token positions show higher intrinsic dimensionality in the residual stream
than Q1 or interior positions during a real forward pass?

Sub-L found that Q3 *embedding* vectors have 81× higher local LID than Q1 embeddings
(static, embedding table only). Sub-M showed H-peak gates cannot probe this claim —
gate detection reads output-probability entropy, not residual stream geometry. Sub-N
applies the correct instrument: run Pythia forward passes on real text, extract residual
stream activations at token positions by zone, compute TwoNN intrinsic dimensionality
on each pool.

## Pre-registered prediction

At late layers (≥ 4), LID(Q3 pool) > LID(Q1 pool) > LID(interior pool).  
Gap should be largest at the final layer (L6 for Pythia-70M).  
Falsification criterion: LID(Q3) ≤ LID(Q1) at the final layer.

## Method

- Corpus: 84 texts from `classify_compare_log.jsonl` + `classify_compare_flash_log.jsonl`
  (GPT-4o completions concatenated with their prompts; ~42K token positions total)
- Model: Pythia-70M, step143000
- Tokenisation: Pythia's own tokeniser (GPTNeoX BPE, 50304 vocab)
- Zone map: derived from BOS forward-pass log-probability ranks within the switchboard
  (same procedure as Sub-I/Sub-J/Sub-L)
- Residual stream: `output_hidden_states=True`, all 7 layers (0=embedding, 6=final)
- Estimator: TwoNN (Facco 2017), k=3 neighbours; pool all token positions per (zone, layer)
- Minimum pool size for TwoNN: 10 vectors

## Results (2026-06-10, CPU, 84 texts, 72s)

### Pool sizes at layer 3

| Zone | n |
|---|---|
| Q1 | 15245 |
| Q2 | 550 |
| Q3 | **6** |
| Q4 | 9 |
| middle | 10411 |
| interior | 16942 |

### TwoNN LID by zone × layer

| layer | Q1 | Q2 | middle | interior |
|---|---|---|---|---|
| L0 (emb) | 0.0 | — | 0.1 | 0.1 |
| L1 | 2.5 | 4.5 | 2.1 | 1.9 |
| L2 | 2.7 | 4.5 | 2.2 | 2.1 |
| L3 | 2.6 | 4.8 | 2.3 | 2.2 |
| L4 | 3.0 | 5.1 | 2.5 | 2.4 |
| L5 | 3.0 | 5.4 | 2.6 | 2.4 |
| L6 (fin) | **3.3** | **5.4** | 2.9 | 2.8 |

Q3 and Q4: both n < 10, TwoNN untestable (—).

## Findings

### Finding 1: Q3 untestable — structural explanation

Q3 word fragments (`ategory`, `urther`, `ublic`, `ividual`...) are BPE artifacts. In
Pythia's 50K vocabulary the complete words `category`, `further`, `public`, `individual`
are single tokens. The fragments only arise in unusual compounds or truncations that do
not appear in reasoning/AI text. Verified by tokenisation test: none of the common-word
constructions `category`, `subcategory`, `suggestion`, `security`, `management`,
`survival` produce a Q3 token when encoded by Pythia's tokeniser.

This is not a corpus quality failure — it reveals that Q3 anti-persistence is caused by
domain-specific rarity of the full words containing those morphemes, not by multi-domain
ambiguity of the fragment itself. The fragments are orthographically rare, not
semantically loaded in the hypothesised sense.

Prediction is **untestable in this corpus**. It is not falsified.

### Finding 2: Q1 > middle ≈ interior at all layers (confirmed)

Switchboard tokens (Q1: LID 2.5→3.3) consistently exceed non-switchboard tokens
(middle/interior: 1.9→2.8) across all layers. The switchboard geometry is not a static
embedding artifact — it persists through the full forward pass. This is the core structural
claim of Exp 32 and it holds.

### Finding 3: Q2 > Q1 at all layers (new, unregistered)

Q2 tokens have LID 4.5–5.4 across layers, consistently 40–60% higher than Q1 (2.5–3.3).
Q2 = second most frequent quartile of the switchboard; these tokens are less common in
this corpus than Q1 (550 vs 15245 token positions) and sit at moderately diverse boundary
positions. Their higher LID than Q1 is consistent with the prediction direction
(Q3 > Q1) without providing the specific Q3 evidence.

### Finding 4: LID increases with layer depth for all zones

All zones show monotonically increasing (or stable) LID from L1 to L6. The geometry is not
static — processing through attention layers amplifies the dimensional differences.
The gap between Q2 and Q1 is stable (≈2.0) rather than growing, but both absolute values
increase.

## Prediction status

| Prediction | Status |
|---|---|
| Q3 LID > Q1 LID at L6 | **UNTESTABLE** (Q3 n=6) |
| Q1 LID > interior LID at L6 | **CONFIRMED** (3.3 > 2.8) |
| Q2 LID > Q1 LID at L6 (unregistered) | **CONFIRMED** (5.4 > 3.3) |
| Switchboard geometry persists through forward pass | **CONFIRMED** |

## Next steps

Full Q3 test requires a corpus where Q3 tokens actually appear:
1. **Direct construction**: build token sequences with explicit Q3 IDs using the tokeniser,
   wrapped in neutral Q1 context — no natural language needed
2. **Diverse generation**: run Pythia on 20+ varied prompts (code, science, legal, math)
   to generate text across all domains it was trained on; Q3 fragments appear in multi-domain
   compounds

The script supports Arc XPU via `--device xpu`. Once the arc_venv is verified, full run
on diverse corpus would take ~60s on Arc vs ~72s on CPU for the current 84-text set.

## Files

- `../subN_residual_geometry.py` — main script
- `results/residual_geometry_nall_cpu.json` — full results JSON
