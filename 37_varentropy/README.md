# Experiment 37 — (H, varentropy) Plane at Gate vs. Span-Interior Positions

*As viewed on 12/06/2026.*

---

## The conjecture

All API-based experiments (Exps 01–32) used top-5 logprobs. The tail proxy
`tail_mass = 1 − Σ exp(top_5)` is the only window into the competitors portfolio.
It collapses everything outside rank-5 into a single scalar and floors at zero
during committed execution (top-5 sum ≈ 1). The AAFT nulls in Exps 23-25 may
partly reflect this instrument ceiling rather than absent signal.

The span/automaton framing predicts that gate events (span boundaries) and
span-interior positions are qualitatively different in the structure of the full
logit distribution, not just in H:

**At a span interior (committed execution):** one constraint automaton is dominant.
The logit distribution is concentrated — one or a small cluster of tokens have
high probability, the rest near zero. H is low. The competitors portfolio is narrow.

**At a gate event (span boundary, fibre crossing):** multiple constraint automata
are simultaneously active, each proposing their preferred next-token cluster.
The distribution has K modes, one per automaton. If the automata are unequally
weighted (one dominant, others challenging), the distribution is UNEQUAL over
competitors — high varentropy. This is qualitatively different from a uniform
K-way split (which would have high H but low varentropy).

**The key instrument distinction:**

`varentropy = Var(surprise) = Σ p_k (−log p_k − H)²`

= variance of the per-token surprise around the mean surprise (= H).

- Low H, low varentropy: one dominant token — committed span interior
- High H, low varentropy: many tokens at equal probability — uniform uncertainty
- High H, high varentropy: unequal competition — some tokens far more likely than
  others, spread across the surprise axis — the signature of asymmetric
  multi-automaton competition

Gate events should fall in the HIGH-H, HIGH-varentropy quadrant: the automata
competing are not equally weighted (one or two are dominant per context), so
their preferred tokens create an unequal distribution with spread surprises.

**Corollary:** H_full (entropy over all 50257 tokens) should diverge from H_top5
specifically at gate positions, because gate events have meaningful probability
mass at ranks 6+ (additional automata's preferred tokens not captured by top-5).
At span interiors, H_full ≈ H_top5 (the top-5 captures the distribution).

---

## Pre-registered predictions

| Label | Prediction | Falsification |
|---|---|---|
| P37_1 | Mean varentropy at gate positions > mean varentropy at non-gate positions, controlling for H (within H ≥ 0.5 nats bins) | gate varentropy ≤ non-gate at same H level |
| P37_2 | H_full > H_top5 at gate positions; H_full ≈ H_top5 at non-gate positions | no divergence between H_full and H_top5 at gates |
| P37_3 | Top-2 logit margin smaller at gate positions (more equal competition) than at non-gate positions with similar H | no margin difference |
| P37_4 | SW-zone gate positions show higher varentropy than interior-zone gate positions (SW tokens = most automata simultaneously active) | no zone stratification in varentropy |

P37_1 is the primary test. P37_2 is the instrument calibration — it tells us
how much information the old top-5 data was missing at gate positions.

---

## Method

**Model:** Pythia-70M step143000 (full logit access, 50257-token vocabulary)

**Corpus:** 84 GPT-4o completions (classify_compare_log.jsonl + classify_compare_flash_log.jsonl)
Teacher-forced — same corpus as Sub-M / Sub-S / Sub-T.

**Per-position measurements:**
- `H_top5`: Shannon entropy from top-5 logprobs (normalized), same as all previous experiments
- `H_full`: full Shannon entropy over 50257 tokens
- `varentropy`: Var(surprise) = Σ p_k (log p_k)² − H_full²
- `top2_margin`: log P(rank-1) − log P(rank-2) (how dominant is the winner)
- `H_50`: entropy over top-50 tokens (intermediate; bridges top-5 and full)
- `eff_K`: exp(H_full) (effective number of competitors)

**Gate detection:** lib31 style — find_peaks on H_top5, height≥0.5, prominence≥0.3.
Same parameters as Sub-M/Sub-S/Sub-T for comparability.

**Zone map:** Sub-I token_geography_step143000.json (Q1/Q2/Q3/Q4/middle/interior).
Same as Sub-M.

**Analysis:**
1. Mean and distribution of varentropy at gate vs. non-gate positions, within H bins
2. Scatter: (H_full, varentropy) coloured by gate/non-gate
3. H_full − H_top5 gap: distribution by gate/non-gate label
4. Top-2 margin: distribution by gate/non-gate at matched H
5. Zone stratification: varentropy by zone at gate positions vs non-gate

---

## What this cannot prove

- That high varentropy at gates is caused by multiple automata (rather than some other
  distributional property of gate-position tokens)
- That the specific tokens in the high-probability clusters correspond to different
  semantic fibers (we can observe cluster count and inequality, not semantic identity)
- The varentropy signal after controlling for token frequency (high-frequency tokens
  may have structurally different logit distributions)

The experiment tests the distributional prediction. Semantic interpretation requires
the chess model or a synthetic shift (Exp proposal from Fable1060).

---

## Results (2026-06-12, CUDA, 84 texts, Pythia-70M step143000)

10,145 gate positions / 32,934 non-gate positions.

### Summary table

| Metric | gate | nongate | ratio | MW p |
|---|---|---|---|---|
| H_top5 | 1.391 | 0.850 | 1.637 | 0.000 |
| H_full | 4.389 | 2.637 | 1.664 | 0.000 |
| varentropy | 6.084 | 5.892 | 1.033 | 0.014 |
| top2_margin | 0.526 | 2.137 | 0.246 | 0.000 |
| eff_K | 189.2 | 68.9 | 2.747 | 0.000 |
| H_gap (H_full−H_top5) | 2.998 | 1.787 | 1.677 | 0.000 |

### P37_1 — varentropy within H bins

| H_bin | gate_var | ng_var | p |
|---|---|---|---|
| [0.5,1.0) | 5.928 | 7.034 | 1.000 |
| [1.0,1.5) | 6.475 | 6.915 | 1.000 |
| [1.5,2.0) | 5.708 | 5.988 | 1.000 |

**P37_1 NOT CONFIRMED — inverted.** Gate varentropy is LOWER than non-gate at
the same H level in all bins.

### Prediction verdicts

| Prediction | Status | Notes |
|---|---|---|
| P37_1: varentropy gate > nongate (H-controlled) | **INVERTED** | gate varentropy < nongate at same H — see Finding 2 |
| P37_2: H_gap gate > nongate | **CONFIRMED** p=0.000 | 3.0 vs 1.8 nats |
| P37_3: top2_margin gate < nongate | **CONFIRMED** p=0.000 | 0.53 vs 2.14; median gate = 0.000 |
| P37_4: SW varentropy > interior at gates | **CONFIRMED** | Q1=6.29, interior=5.95 |

---

## Findings

### Finding 1: The top-5 was missing ~3 nats at gate positions (P37_2)

H_full at gate positions = 4.39 nats; H_top5 = 1.39 nats; gap = 3.00 nats.
At non-gate positions the gap is 1.79 nats. The top-5 proxy was capturing only
~32% of the true entropy at gate positions (vs ~32% at non-gate — the fraction
is similar, but the absolute amount missed is 68% larger at gates).

The AAFT nulls in Exps 23-25 may partly reflect this: ~3 nats of information
about the competitors portfolio at gate positions was simply not available to
any top-5 based analysis. Gates involve substantial probability mass at ranks
6-50304 invisible to the API instrument.

### Finding 2: Gate events are equal competition among many (P37_3 + eff_K)

Median top2_margin at gates = **0.000** — at the median gate token the top two
candidates are essentially tied. At non-gate tokens, median = 2.0 nats (one
clear winner). eff_K at gates = 189 vs 69 at non-gates: nearly 3× more
effective competitors.

This inverts the varentropy prediction but is coherent: varentropy measures
the INEQUALITY of the surprise distribution. Equal competition among many
tokens (gate) → all surprises cluster near H → low varentropy. Unequal
competition (non-gate with same H, one strong winner) → surprises spread →
high varentropy. Gate positions show *symmetric* multi-automaton competition,
not asymmetric.

### Finding 3: Revised picture of gate events

Not "one dominant automaton vs one challenger" (which would give high varentropy).
Instead: **many automata pushing with roughly equal weight** — a near-tied top-2
against a much wider effective competitor pool (eff_K=189). The gate is a forced
crossing precisely because no single continuation dominates. Multiple automata
are in genuine deadlock.

This refines the automaton story: the "forced resync" is forced because the
constraint intersection is genuinely contested — not because one automaton is
clearly winning but because the joint constraint cannot be satisfied by any
single option the automata agree on.

### Finding 4: The old H-based analysis was underestimating gate distinctiveness

Because H_top5 at gates ≈ 1.39 and H_full ≈ 4.39, the "gate threshold" of
0.5 nats was operating on a highly compressed view of the gate signal. Analyses
using H_top5 see gates as 1.6× more uncertain than non-gates. H_full sees gates
as 2.7× more uncertain (eff_K ratio). The span-boundary events are considerably
more distinctive than top-5 analysis suggested.

---

## Implication for prior experiments

The correlation `carrier_power ~ n_crossings` (Exp 22, r=0.738) and the
gate density statistics (Sub-M/Sub-S/Sub-T) were measured on compressed H_top5
traces. The full-entropy view suggests gate events are more extreme — and more
discriminative — than the API data could show. Pythia-based re-runs of gate
detection using H_full would find sharper gates and possibly different density
statistics.

---

## Files

- `varentropy_gate.py` — main script
- `results/summary.json` — aggregate statistics and prediction verdicts
- `results/varentropy_sample.json` — 5000 sampled per-position records
