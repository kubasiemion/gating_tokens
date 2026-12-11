# Experiment 25 — Gate Approach Dynamics: Escalating Constraint Before Commitment

## Origin

In the small chess model (RTX, full residual stream access), an alternating
pattern is visible in the token-by-token activations in the 10–15 tokens before
a "gate crisis" — a position-forcing sequence where the model has no good move
and must commit to a costly one. The pattern looks like two quasi-automata
(e.g., king-safety fiber and material-balance fiber) trading forcing responses:
A constrains → B responds → A constrains harder → escalation until the gate fires.

The question: is a shadow of this tic-tok interaction visible in the logprob
signal H(t) of the language model, in the approach window before gate tokens?

---

## Conjectures

### Conjecture A — Oscillating approach (tic-tok as sign-alternation)

If the two quasi-automata alternate forcing moves that land on different tokens,
H(t) in the approach window should oscillate: high → low → high → low, with
increasing amplitude. The prediction:

- Sign-alternation rate of H increases approaching the gate
- Specifically: alt_rate in [-8, 0] > alt_rate in [-16, -8]
- Effect stronger in committed responses (genuine multi-fiber constraint)
  than in leisure (weak fiber coupling)

**Status: PRE-FALSIFIED in exploratory pre-test.**

The pre-test (Exp 25 pre-run, 2026-05-25) found the opposite: sign-alternation
DECREASES in the inner window (committed: Δ=−0.019, p<0.001). The approach to
the gate is smoother in sign pattern, not more oscillatory.

This conjecture is recorded as a falsification. P2 below is the revised reading
of the same data.

### Conjecture B — Ratcheting approach (escalating amplitude, decreasing noise)

The quasi-automata interaction does not alternate in H — it co-drives. Both
fibers push H toward commitment (lower entropy, tighter constraint) with
increasing step size per token. The prediction:

- Mean |dH/dt| increases in [-8, 0] vs [-16, -8] (larger steps, same direction)
- Sign-alternation DECREASES (the approach is directional, not oscillatory)
- Effect is regime-specific: strong in committed, absent in leisure
- The approach is a ratchet toward the gate, not a pendulum

**Pre-test result:** mean |dH| +0.024 in committed (p<0.001), flat in leisure
(p=0.18). Consistent with B. Needs AAFT to distinguish from autocorrelation.

### Conjecture C — Lag-1 autocorrelation gradient

If the approach is becoming more directional, the lag-1 autocorrelation of H
should become more positive (less sign-flipping) closer to the gate. This is
the autocorrelation signature of Conjecture B.

Prediction: acf_lag1(H) in [-8, 0] > acf_lag1(H) in [-16, -8], specifically
in committed responses.

### Conjecture D — Escalation ratio predicts gate depth

If the ratcheting mechanism is causal (not incidental), the strength of the
escalation (inner/outer |dH| ratio) should correlate positively with committed_frac:
responses with deeper constraint coupling should show stronger escalation.

---

## Method

### Data

All usable responses: JSONL logs + raw/ directory, n_tokens ≥ 80. Same corpus
as Exp 23/24. Expected N: ~900 responses, ~15,000 gate tokens.

### Step 1 — Per-gate statistics in approach windows

For each gate token g, extract H(t) at offsets [-20, +20].
Compute per-gate:

```
outer window: H at offsets [-16, -8]   (8 tokens)
inner window: H at offsets [-8,  0]    (9 tokens, includes gate)
post  window: H at offsets [+8, +16]   (8 tokens, control)

alt_rate(window)    = fraction of consecutive pairs where dH alternates sign
mean_abs_dH(window) = mean |H(t+1) - H(t)| over window
acf_lag1(window)    = Pearson ACF at lag 1 (sign of this = direction of persistence)
escalation_ratio    = mean_abs_dH(inner) / mean_abs_dH(outer)
```

Exclude gate tokens where outer or inner window overlaps an adjacent gate
(min separation = 20 tokens, enforced in profile extraction).

### Step 2 — AAFT surrogate null

For each response H(t):
1. AAFT: phase-randomize FFT of H(t), preserve amplitude spectrum.
2. Run identical Otsu gate selection on surrogate H.
3. Compute same per-gate statistics on surrogate gates.
4. Repeat N=100 surrogates per response.
5. Z-score: (observed stat - surrogate mean) / surrogate std, per response.

Primary verdict statistics:
- z_escalation: mean_abs_dH escalation ratio vs surrogate
- z_alt:        sign-alternation vs surrogate (expected null or negative)
- z_acf:        lag-1 ACF vs surrogate

Verdict threshold: |z| > 1.65 (one-tailed) to flag as above/below surrogate.

### Step 3 — Regime split

Split by committed_frac tercile (from H, not file labels).

For each tercile and for ALL:
- Mean outer/inner/post for each statistic
- Wilcoxon test: inner > outer (escalation direction)
- MW test: high-cf escalation ratio > low-cf escalation ratio

### Step 4 — Escalation-depth correlation (Conjecture D)

Per gate token: Spearman correlation between escalation_ratio and committed_frac.
Expected: positive, specific to inner window, not present for post window.

### Output

`runs/gate_approach/`

| File | Contents |
|---|---|
| `approach.tsv` | per gate token: all window statistics + committed_frac |
| `surrogate_z.tsv` | per response: z_escalation, z_alt, z_acf |
| `summary.txt` | aggregate statistics, regime splits, verdicts |
| `figures/escalation_by_cf.png` | inner/outer ratio vs committed_frac |
| `figures/window_profiles.png` | mean |dH| profile aligned to gate |
| `figures/acf_gradient.png` | lag-1 ACF in outer vs inner by regime |

---

## Verdict wiring

```
PRIMARY:   z_escalation > +1.65 against AAFT in at least one regime
SECONDARY: regime interaction (high-cf escalation > low-cf escalation)
KILL:      escalation holds in aggregate but not in committed-only → SIMPSON
CONFIRMED: surrogate-cleared escalation in committed, absent in leisure
NULL:      z_escalation inside surrogate distribution

Conjecture A (tic-tok oscillation): already falsified in exploratory pre-test.
  Record but do not retest — pre-test used full corpus, result is stable.
```

---

## Connection to existing results

**RTX chess model:** The alternating pattern in residual stream activations is
the motivating observation. If Conjectures B/C are confirmed here, the
logprob ratchet is the scalar shadow of what the full residual stream shows
in detail. The two instruments are compatible even if they don't show the same
shape — H(t) projects out the oscillation and retains the envelope.

**Exp 03 (prospective cleansing):** Tail mass drops ~8 tokens before U→C
crossings. If the ratcheting approach is real, the [-8, 0] window is where
the tail suppression happens AND where H(t) shows increasing step size. The
two instruments (SV tail mass and |dH|) would be measuring the same event
from different projections.

**Exp 24 (tail lead):** The t=0 gate spike in tail_mass was confirmed (z=2.2).
The gate is a genuine distributional broadening event. Exp 25 asks what the
H(t) dynamics look like in the tokens leading to that broadening.

**Exp 23 (spike asymmetry):** The spike itself is symmetric (entry/exit slopes
equal). Exp 25 looks at the approach, not the spike — compatible by design.

---

## STOP

1. **AAFT before reporting B/C.** The pre-test found escalating |dH| and
   decreasing alternation, both significant by Wilcoxon. But these are
   within-corpus tests with no null. The AAFT surrogate determines whether
   the escalation is above what autocorrelation structure predicts.

2. **Do not resurrect Conjecture A.** The pre-test used the full corpus. A
   post-hoc subset that "finds" oscillation is not a replication — it is
   p-hacking. A is falsified.

3. **Post window as control.** The post window [+8, +16] should show the same
   or LOWER escalation than outer (the gate has fired; the ratchet has
   released). If post > inner, that is a regime-artefact, not a gate effect.

4. **Regime split from H, not file labels.** committed_frac = fraction of
   tokens below Otsu θ, computed per response.
