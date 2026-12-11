# Exp 25 — Gate Approach Dynamics: Results

## Data

856 responses, 13,417 gate tokens. 2 responses skipped (too few gate tokens).

---

## Methodological correction: pre-test artifact

The exploratory pre-test (run before this experiment, reported as motivation)
used `inner = range(-8, 1)` — 9 tokens INCLUDING the gate itself (offset 0).
The gate token has mean H = 0.866 (committed) vs H = 0.150 at offset −1.
The step H[−1]→H[0] is +0.717 for committed responses — by far the largest
single step in the profile. This step inflated the inner window's mean |dH|
and created the apparent +0.024 escalation.

Corrected: `INNER = range(-8, 0)`, 8 tokens, gate excluded.

| Window | mean |dH| (committed) | delta vs outer |
|---|---|---|
| outer [-16, -8] | 0.2477 | — |
| inner [-8, -1] pre-test (includes gate) | 0.2715 | +0.024 |
| inner [-8, -1] corrected (excludes gate) | 0.2035 | **−0.044** |

The pre-test finding was the gate spike, not the approach. All conjectures are
re-evaluated on the corrected windows.

---

## Results

### Mean |dH| by window

| Subset | outer [-16,-8] | inner [-8,-1] | post [+8,+16] | Δ(inner−outer) | p |
|---|---|---|---|---|---|
| ALL | 0.387 | 0.349 | 0.413 | −0.038 | 1.000 |
| high-cf | 0.248 | 0.204 | 0.289 | −0.044 | 1.000 |
| mid-cf | 0.413 | 0.367 | 0.437 | −0.046 | 1.000 |
| low-cf | 0.501 | 0.478 | 0.515 | −0.023 | 1.000 |

Inner window is quieter than outer in all regimes. Wilcoxon p=1.000 everywhere
(inner < outer, not > outer). The approach to the gate is a QUIETER stretch
of H(t), not an escalating one.

### Sign-alternation rate

| Subset | outer | inner | Δ |
|---|---|---|---|
| ALL | 0.635 | 0.638 | +0.003 |
| high-cf | 0.628 | 0.635 | +0.006 |
| low-cf | 0.640 | 0.642 | +0.002 |

Flat. No oscillation structure in either direction.

### Lag-1 ACF

| Subset | outer | inner | Δ |
|---|---|---|---|
| ALL | −0.048 | −0.041 | +0.006 |
| high-cf | −0.039 | −0.039 | 0.000 |
| low-cf | −0.057 | −0.045 | +0.012 |

Near-null. Small positive shift in low-cf (more persistent H approaching gate)
but does not survive surrogate (z_acf mean = 0.04).

### AAFT surrogate z-scores

| Statistic | n | mean z | >±1.65 frac | Verdict |
|---|---|---|---|---|
| z_escalation ratio | 856 | 20.65* | 0.062 | NULL |
| z_alt decrease | 856 | +0.05 | 0.041 | NULL |
| z_acf increase | 856 | +0.04 | 0.051 | NULL |

*z_escalation mean is spurious: driven by responses with near-zero outer_abs_dH
where ratio blows up. Median escalation_ratio = 0.902 < 1.0. The fraction
above +1.65 is 6.2%, indistinguishable from nominal false-positive rate (5%).
Verdict is NULL.

### Conjecture D: escalation ~ committed_frac

Spearman ρ = −0.045 (p < 0.001). The correlation exists but is negative —
higher committed_frac produces LOWER escalation ratio. Opposite of prediction.

---

## Verdict by conjecture

| Conjecture | Prediction | Result |
|---|---|---|
| A — tic-tok oscillation | alt_rate increases in inner vs outer | FALSIFIED: alt_rate flat (+0.003) |
| B — ratcheting approach | \|dH\| escalates in inner vs outer | FALSIFIED: \|dH\| decreases (−0.038), surrogate z=0.06 frac |
| C — ACF gradient | lag-1 ACF increases in inner vs outer | NULL: z=0.04, inside surrogate |
| D — escalation ~ cf | ρ > 0 | FALSIFIED: ρ = −0.045, opposite sign |

---

## Interpretation

The H(t) approach to a gate token is characterised by a QUIETER stretch —
lower |dH|, flat alternation rate, near-zero ACF gradient. The gate fires out
of a local minimum of H dynamics, not a crescendo. This is consistent with the
known profile: H descends into committed execution in the pre-gate window
(low entropy, smooth trajectory), then spikes sharply at the gate token itself.

The tic-tok interaction between quasi-automata, if it exists at this scale,
does not project onto H(t) as an escalating oscillation or ratchet. The gate
fires from quiet, not from noise.

Two compatible readings:

1. **The chess model pattern does not generalise to language.** Position forcing
   in a small constrained game is visible in residual stream activations
   because the state space is small and the alternation maps directly onto
   piece evaluations. In language, the interaction between constraint fibers
   is higher-dimensional and the net projection onto H is a directional
   descent, not an oscillation.

2. **The interaction is below H resolution.** The quiet pre-gate H could be
   the macroscopic envelope of a fine-grained oscillation that cancels in
   scalar projection. The two automata alternate in attention head space;
   their net effect on the output distribution is a smooth compression.
   Reading (2) is plausible but unfalsifiable from this instrument.

The gate event itself (t=0 tail_mass spike, z=2.2 against AAFT, confirmed in
Exp 24) remains the cleanest logprob-level signature of the commitment event.
The approach does not add signal beyond what the gate spike already provides.
