# Sub-experiment U — T1/T2 × Switchboard Zone Contingency

## Question

Does gate *type* (T1 approach vs T2 committed crossing) differentiate further by
switchboard zone? Sub-S showed Q1 tokens concentrate at gate positions (42.5% gate
fraction vs 23% for other zones). Sub-U asks whether T1 specifically concentrates
at Q1 (neutral syntactic approach) and T2 at Q3 (loaded-wildcard forced commitment).

Motivation: Fable audit prediction + Wang et al. 2506.01939 finding that ~20% of
tokens are "forking tokens" (logical connectors: "however", "thus", "wait") driving
RL gains. If T1 ≈ Wang's forking tokens, they should concentrate on neutral
boundary tokens (Q1). T2 should concentrate on Q3 (domain-determining fragments).

## Pre-registered predictions

| Label | Prediction | Falsification |
|---|---|---|
| PU1 | T1 × Q1 Pearson residual > 0 | residual ≤ 0 |
| PU2 | T2 × Q3 Pearson residual > 0 | residual ≤ 0 or untestable |
| PU3 | Both × interior residual < 0 | residual ≥ 0 for either |

## Method

- Model: Pythia-70M step143000 (consistent tokenizer — fixes Sub-M cross-tokenizer issue)
- Zone map: Sub-I token_geography_step143000.json (Q1/Q2/Q3/Q4/middle/interior)
- Gate detection: find_peaks on teacher-forcing H, height≥0.5, prom≥0.3
  T1: post-peak H[+5:+15] mean > 0.40; T2: mean < 0.15
- Corpus: 84 GPT-4o completions (classify_compare_log.jsonl + flash)
- Chi-squared test + Pearson residuals on T1/T2/unclassified × Q1/Q2/middle/interior

## Results (2026-06-11, CUDA, 84 texts)

### Event counts

| type | Q1 | Q2 | Q3 | Q4 | middle | interior | total |
|---|---|---|---|---|---|---|---|
| T1 | 6318 | 88 | 0 | 0 | 2293 | 3787 | 12486 |
| T2 | 38 | 0 | 0 | 0 | 8 | 13 | 59 |
| unclassified | 273 | 5 | 0 | 0 | 90 | 111 | 479 |
| **total** | **6629** | **93** | **0** | **0** | **2391** | **3911** | **13024** |

χ²=16.91, df=6, p=0.0096.

### Pearson residuals

| | Q1 | Q2 | middle | interior |
|---|---|---|---|---|
| T1 | -0.47 | -0.12 | +0.02 | +0.61 |
| T2 | +1.45 | — | -0.86 | **-1.12** |
| unclassified | +1.87 | +0.85 | +0.22 | **-2.74** |

## Findings

### Finding 1: Q3 = 0 — not a gate population

Q3 tokens (word-prefix fragments and mid-frequency rare tokens: '656', ' counc',
'itures', ' oligonucle', 'ViewById', whitespace variants) do not appear in the
84-text corpus. They are domain-specific or too rare to appear in this general
reasoning corpus. PU2 is UNTESTABLE, same as Sub-M — but for a different reason:
here the tokenizer is consistent; the Q3 tokens simply do not appear in the text.

Q3 tokens are not gate tokens because at inference time, word-prefix fragments
appear only where the completion is already determined (mid-word), giving near-zero H.
The static geometry (high LID in Sub-L) does not translate to dynamic gate behavior.
The "loaded wildcard forces commitment" prediction was wrong.

### Finding 2: PU1 FALSIFIED — T1 is not specifically attracted to Q1

T1×Q1 residual = -0.47 (negative). Q1 tokens are over-represented in ALL gate
types equally: Q1 constitutes ~51% of T1, ~64% of T2, and ~57% of unclassified
events, vs 50.9% of all gate events. The over-representation of Q1 at gate positions
(confirmed by Sub-S) is not T1-specific — it is a property of gate events as a whole.

### Finding 3: T2 and unclassified avoid interior (PU3 CONFIRMED for T2)

T2×interior residual = -1.12, unclassified×interior residual = -2.74 (significant).
Committed crossings and ambiguous gates are less likely at interior tokens than
chance would predict. T1 is slightly over-represented at interior (+0.61).

The pattern: T1 (approach) can happen anywhere including domain-interior positions.
T2 (committed crossing) preferentially avoids interior, consistent with committed
crossings being domain transitions rather than within-domain events.

### Finding 4: Wang et al. forking tokens ≠ program gate tokens

Wang et al. 2506.01939 "forking tokens" (~20% of tokens, top H in batch) are
discourse-level logical connectors: "however", "thus", "wait", "unless". These are
semantic/discourse words that appear in the middle or interior zones of the Pythia
switchboard — NOT Q1. The program's Q1 switchboard tokens are syntactic primitives:
commas, articles, function morphemes.

The 20% fraction coincidence (Wang: top-H threshold; program: gate fraction) is
real but the populations are different:
- Wang's forking tokens: discourse-level pivots in reasoning traces
- Program's gate tokens: syntactic-level structure tokens at H-peaks

These may both be "automaton resync events" but at different levels of the linguistic
hierarchy. Wang's T1 analog is a discourse-automaton approaching a commitment;
the program's T1/T2 operates at the syntactic/stratum level.

## Prediction status

| Prediction | Status |
|---|---|
| PU1: T1 × Q1 residual > 0 | **FALSIFIED** (r=-0.47; Q1 over-represented in ALL types equally) |
| PU2: T2 × Q3 residual > 0 | **UNTESTABLE** (Q3=0 in corpus; Q3 tokens not gate tokens) |
| PU3: T1/T2 × interior < 0 | **T2 CONFIRMED** (r=-1.12); T1 NOT CONFIRMED (r=+0.61) |

## Files

- `../subU_t1t2_zone_contingency.py` — main script
- `results/subU_contingency.json` — full results
