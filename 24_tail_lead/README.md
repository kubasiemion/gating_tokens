# Experiment 24 — Tail Lead: Does Tail Mass Precede H Spikes?

## Motivation

Exp 23 closed with a clean picture: the H spike at gate tokens is symmetric,
leaves no H baseline trace before or after, and is invisible to all pre/post
texture measures against a proper surrogate null. H is the wrong channel.

But the mechanism must have a footprint somewhere. Exp 03 (SV tail mass) found
prospective cleansing: tail mass drops ~8 tokens before U→C crossings. The action
is in the tail — ranks 6+, outside the top-5 window that H measures.

This experiment asks the same question per gate token, in a different instrument
and at a finer time resolution: does tail mass start suppressing before H rises?

## Conjecture

Constraint resolution runs ahead of top-5 competition. When multiple fibers are
approaching synchronization, the model begins eliminating low-probability
alternatives (tail suppression) while the top-5 candidates are still competing
equally (H stable). The H spike appears only when the top-5 resolution fires.

**The prediction:** the peri-gate profile of tail mass shows a significant dip
beginning ~8 tokens before the gate, while H does not deviate from baseline until
~2–3 tokens before. Tail mass leads H at gate tokens.

**Asymmetry prediction:** the dip should be more pronounced for committed responses
(genuine constraint resolution) than leisure (soft gate, weak fiber coupling).

## Instrument

`tail_mass(t) = 1 − Σ exp(logprob_k[t])` for k in top-5.

This is the probability mass outside the top-5 window. Existing data (top-5
logprobs from both JSONL logs and raw/ responses) is sufficient. Correlation with
H is r ≈ 0.62 — substantial independent variance in the tail channel.

Note: the top-5 proxy underestimates true tail mass (some probability at ranks
6–∞ is counted in top-5 sum if sum < 1). The direction of bias is conservative:
any lead detected on this proxy would be stronger with full logprobs.

## Design

### Data

All usable responses: JSONL logs + raw/ directory, n_tokens ≥ 80.
Expected N: ~900 responses, ~15,000 gate tokens.

### Step 1 — Peri-gate profile

For each response:
1. Compute H(t) and tail_mass(t) for all t.
2. Otsu threshold θ on H(t). Gate tokens: H(t) > θ, min separation = 20 tokens
   (non-overlapping windows).
3. For each gate token g: extract both H and tail_mass over [g−20, g+20].
4. Accumulate: mean H profile and mean tail_mass profile, both aligned to gate t=0.

Report: group mean profiles with 95% bootstrap CI across gate tokens.

**Primary visual test:** do the profiles dissociate in time? Tail mass dipping
before H rises is the signal.

### Step 2 — Lead time quantification

For each gate token g:
- `onset_H`: first t < 0 where H(t) exceeds its [g−20, g−12] baseline mean + 1 SD
- `onset_tail`: first t < 0 where tail_mass(t) drops below its [g−20, g−12] baseline
  mean − 1 SD

`lead = onset_H − onset_tail` (positive = tail leads H)

Primary test: mean lead > 0 (Wilcoxon signed-rank vs 0).
Secondary: lead is larger in committed than leisure responses.

Exclude gate tokens where onset cannot be identified in either channel.

### Step 3 — Residual tail profile

Regress H out of tail_mass per response (linear, token-by-token):
`tail_resid(t) = tail_mass(t) − (a·H(t) + b)`

Compute the peri-gate profile of tail_resid. This isolates tail signal that is
independent of H. If the pre-gate dip survives in residual form, it is not a
passive consequence of H dynamics — it is a separate channel.

### Step 4 — AAFT surrogate null

For each response, phase-randomize the tail_mass series (preserve amplitude
spectrum and autocorrelation) → N=100 surrogates. Run identical gate alignment
on surrogates. Report z-score of:
- Peak dip depth pre-gate (t ∈ [−10, −1])
- Mean lead time

Verdict condition: observed z > 1.65 → interpretable. Otherwise consistent with
autocorrelation artifact.

Run the same surrogate on tail_resid to test whether the H-independent tail
signal also survives.

### Step 5 — Regime split

Split by committed_frac tercile (computed from H, not file labels). Report:
- Profile shape per tercile
- Lead time per tercile
- MW test: high-cf lead > low-cf lead

### Output

`runs/tail_lead/`

| File | Contents |
|---|---|
| `profiles.tsv` | per gate token: H and tail_mass at each of 41 offsets |
| `lead_times.tsv` | per gate token: onset_H, onset_tail, lead, committed_frac |
| `surrogate_z.tsv` | per response: z_depth, z_lead against AAFT |
| `summary.txt` | mean lead, surrogate z-scores, verdicts |
| `figures/profile_H_vs_tail.png` | aligned mean profiles with CI |
| `figures/lead_hist.png` | distribution of lead times by regime |

---

## Verdict wiring

```
PRIMARY:   Step 4 surrogate z > 1.65 for lead time or pre-gate dip depth
SECONDARY: Step 5 regime interaction (committed lead > leisure lead)
KILL:      lead holds in aggregate but not in either regime alone → SIMPSON
CONFIRMED: surrogate-cleared lead > 0 in at least one regime
NULL:      all surrogate z inside distribution
```

If surrogate kills lead in H-space but not in tail_resid-space → the signal
is in the H-independent tail, not in the shared variance. Report this explicitly.

---

## Connection to existing results

**Exp 03 (SV tail mass):** The prospective cleansing finding was at the crossing
scale (U→C events) and used window-averaged SV tail mass. This experiment is
per-gate-token and per-token resolution. If both find an 8-token lead, they
corroborate from different instruments and different scales.

**Exp 23 (spike asymmetry):** The baseline shift pre-test (H[gate±8,±15]) was
flat for committed and opposite-sign for leisure — explained by H drift, not
binding. Tail mass has 38% variance independent of H. If that independent
fraction carries the lead signal, it is genuine new information.

**RTX:** When available, full logit access gives true tail mass (not proxy).
RTX results would be Stage 2 of this experiment: same design, better instrument.

---

## STOP

1. **Run Step 4 before reporting anything.** The 8-token lead is physically
   motivated but so was the pre/post H asymmetry. AAFT is mandatory.

2. **Onset detection is fragile.** Threshold at baseline ± 1 SD may miss slow
   drifts or fire on noise. Report both threshold-based onset AND the profile
   shape; if they disagree, the profile wins for interpretation.

3. **tail_mass and H share variance.** The correlation r ≈ 0.62 means Step 3
   (residual) is load-bearing, not optional. A lead in raw tail_mass could be
   entirely driven by the shared H component.

4. **Top-5 underestimates tail at confident tokens.** When sum(exp(top_5)) ≈ 1,
   tail_mass ≈ 0 regardless of the true rank-6+ probability. This censoring is
   strongest at low-H tokens — exactly where the pre-gate suppression should show
   up most clearly (H is low before the gate, so top-5 sum is near 1, masking any
   tail signal). Be explicit about this limitation in the results.
