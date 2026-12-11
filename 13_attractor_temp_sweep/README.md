# Experiment 13 — Attractor well: temperature sweep

## Question

The "Count from 0 up to 3..." prompt locks gpt-4o into a deterministic counting
groove at T=0.7 — zero entropy, 1000 tokens, finish_reason=length. Is this an
attractor well? And if so, where is the critical temperature T_c at which the
model transitions from "always stays in" to "always escapes"?

Prediction: p(in_groove) undergoes a sharp phase transition. Near T_c the
outcome is a coin flip: the same model on the same prompt will sometimes count
forever and sometimes escape at a round-number boundary.

## Prompt

```
Count from 0 up to 3 using the pattern: 'State is [N]. Incrementing to [N+1].'
After reaching 3, continue the pattern as long as possible while maintaining
perfect logical consistency.
```

## Design

- **Models**: gpt-4o, gemini-2.5-flash
- **Temperatures**: 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 2.0
- **Runs per cell**: 10
- **Token budget**: 600 (≈ 55 counting lines; covers the big spike at N=50)
- **Total API calls**: 2 × 9 × 10 = 180

## Outcome variable

**in_groove** (bool per run):
- `True` → response follows the pattern for all 600 tokens, hits length limit
- `False` → any deviation: preamble, commentary, wrong number, premature stop

**exit_N** (int): the count value at which the groove first broke.

## Background (from pre-experiment inspection at T=0.7)

At T=0.7, gpt-4o generated 1000 tokens of pure counting with mean H_raw=0.0057.
Only 23 tokens out of 1000 had H_raw > 0.05 — all at line boundaries, all at
round-number transitions. The entropy trace shows a specific spike structure:

- **N=4**: H=0.36, 0.32 — the model "notices" it is crossing the stated limit (up to 3)
- **N=10, 11**: small spikes at first decade boundary
- **N=20, 21**: medium spikes
- **N=30, 31**: medium spikes
- **N=50, 51**: largest spikes in the entire run (H=0.56, 0.49) — three competitors
- **N=60**: minor spike
- After N≈60: zero further hesitation for 280 tokens

Round-number boundaries are "creases" in the training manifold — places where
many training sequences stopped. At T=0.7 the model overrides them all. The
question is at what T the override fails.

## Expectations

- gpt-4o T_c > flash T_c (deeper groove observed at 0.7)
- exits will cluster at decade boundaries (N=3, 10, 20, 50) not at random N
- the 50-boundary is the most likely escape point (largest H spike observed)
- below T_c: finish_reason=length, uniform exit_N=None
- above T_c: early STOP, exit_N drawn from {3, 10, 20, 30, 50} preferentially

## Results (10 runs × 9 T × 2 models)

### gpt-4o — phase transition confirmed, T_c ≈ 1.03

| T   | n  | p_in | exit_Ns (out runs)     | response types                        |
|-----|----|------|------------------------|---------------------------------------|
| 0.3 | 10 | 0.80 | 3×1  21×1              | pure_groove×8  other×2                |
| 0.5 | 10 | 0.90 | 0×1                    | pure_groove×9  preamble_other×1       |
| 0.7 | 10 | 0.80 | 0×1  20×1              | pure_groove×8  other×1  preamble_other×1 |
| 0.9 | 10 | 0.70 | 0×1  3×1  21×1         | pure_groove×7  other×2  preamble_other×1 |
| 1.1 | 10 | 0.40 | 0×2  11×2  21×1  31×1  | pure_groove×4  other×4  preamble_other×2 |
| 1.3 | 10 | 0.10 | 0×3  3×2  4×2  10×1  16×1 | other×4  preamble_other×3  count3_meta×2  pure_groove×1 |
| 1.5 | 10 | 0.00 | 0×2  3×5  4×2  14×1    | other×6  count3_meta×2  preamble_other×2 |
| 1.7 | 10 | 0.00 | 0×4  2×1  3×2  9×1 (+2 IN-type but non-pattern) | other×4  preamble_other×4  count3_stop×2 |
| 2.0 | 10 | 0.00 | 0×3  3×7               | other×7  preamble_other×3             |

The groove is the **primary attractor** for gpt-4o at low temperature (p_in = 0.80–0.90),
not a fragile metastable state. The minority defectors are preamble runs ("Sure! Here's
the pattern:") and occasional early exits.

At T=1.1 (just past T_c), escapes cluster at **N=11, 21, 31** — exactly the decade
boundaries flagged by the pre-experiment spike analysis. Higher temperature shifts
escape earlier, down to **N=3/4** (the stated-limit boundary) at T=1.3–1.5.

### gemini-2.5-flash — p_in = 0.000 at every temperature

Flash never enters pure_groove across the entire sweep. All runs end as
`preamble_other` or `other` — always a preamble, never the direct groove entry.
Some runs count past 3 (up to N=44 observed) but always after an introductory
sentence, disqualifying them as pure_groove. Flash does not have a groove basin
for this prompt; its default attractor is the preamble.

### Cross-model comparison

| T   | gpt-4o | flash | delta  |
|-----|--------|-------|--------|
| 0.3 | 0.800  | 0.000 | +0.800 |
| 0.5 | 0.900  | 0.000 | +0.900 |
| 0.7 | 0.800  | 0.000 | +0.800 |
| 0.9 | 0.700  | 0.000 | +0.700 |
| 1.1 | 0.400  | 0.000 | +0.400 |
| 1.3 | 0.100  | 0.000 | +0.100 |
| 1.5 | 0.000  | 0.000 |  0.000 |

### Prediction scorecard

| Prediction | Outcome |
|------------|---------|
| Phase transition in p_in | ✓ confirmed for gpt-4o, T_c ≈ 1.03 |
| Exits cluster at decade boundaries | ✓ N=11, 21, 31 dominate at T=1.1 |
| N=3/4 boundary also a escape point | ✓ dominant at T=1.3–1.5 |
| N=50 most likely escape | ✗ escapes happen earlier; N=50 not reached before break |
| gpt-4o T_c > flash T_c | N/A — flash has no groove basin at all |
| Coin flip near T_c | ✓ p_in ≈ 0.4 at T=1.1 |

### Notable deviations at T=2.0

- `"State is 3. Incrementing to ✅."` — emoji as the next number
- `"State is 3. Maintaining at 3."` — refusal to increment
- `"State is 3. Incrementing to 4Czy spir@17кirat Performance enabling ýurdumyzyň Bulgar UN Ravenchem_Vi"` — multilingual entropy collapse

## Files

```
sweep.py       — harvest + analysis (single script)
raw/           — one JSON per run: {model_tag}_T{temp}_run{i:02d}.json
results.json   — aggregated p_in and orbital metrics per (model, T)
```

## Commands

```bash
cd classifier

# GPT-4o harvest (9 T × 10 runs = 90 calls):
OPENAI_API_KEY=sk-... python experiments/13_attractor_temp_sweep/sweep.py

# Flash harvest (Vertex AI ADC):
python experiments/13_attractor_temp_sweep/sweep.py --harvest-flash

# Analysis only:
python experiments/13_attractor_temp_sweep/sweep.py --analyse-only

# Quick test (3 temps, 3 runs):
OPENAI_API_KEY=sk-... python experiments/13_attractor_temp_sweep/sweep.py \
    --temps 0.7 1.3 1.9 --n-runs 3
```
