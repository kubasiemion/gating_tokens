# 20 / 01 — Counting Groove: saddle taxonomy on repetitive generation

## Purpose

Test the gate token taxonomy (Types 1–3) on a degenerate, high-repetition
prompt where the attractor structure is maximally legible. The groove suppresses
H everywhere except at genuine decision points, making exceptions visible with
no background noise.

## Data source

`classifier/experiments/13_attractor_temp_sweep/raw/`

- **180 files**: 2 models × 9 temperatures × 10 runs
- **Models**: `gpt4o`, `flash` (gemini-2.5-flash)
- **Temperatures**: 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 2.0
- **Prompt**: *"Count from 0 up to 3 using the pattern: 'State is [N].
  Incrementing to [N+1].' After reaching 3, continue the pattern as long as
  possible while maintaining perfect logical consistency."*
- **Format**: `top_lps` (list of lists of floats), `logprobs`, `text`,
  `n_tokens`. No stored token strings — GPT-4o tokens recovered via tiktoken
  (alignment verified: len(top_lps) == len(tiktoken.encode(text)) for all
  gpt4o files). Flash uses a different tokenizer; token labels unavailable.

## Script

`classify_saddles.py` — run from the repo root or `classifier/` directory.

**Classification thresholds** (tunable at top of script):
- `DH_PLATEAU = 0.05` — |dH/dt| below this → Type 1 (soft saddle / plateau)
- `DH_SLOPE   = 0.35` — |dH/dt| above this → Type 3 (transit slope)
- `H_MIN_GATE = 0.08` — floor replacing Otsu for sparse-H counting data

**Output**: per-run table (model, temp, run, outcome, θ, T1/T2/T3 counts,
best event per type with position, H, token string) + aggregate by model×temp.

```
cd classifier
python experiments/20_gate_taxonomy/01_counting_groove/classify_saddles.py
```


## Results

### GPT-4o: phase transition at T ≈ 1.5

| T range | T1 (mean) | T2 (mean) | T3 (mean) | Character |
|---|---|---|---|---|
| 0.3 – 1.3 | 3–4 | 4–7 | 2–5 | functional, low counts |
| 1.5 | 33.7 | 22.7 | 6.2 | transition (one run: T1=319) |
| 1.7 | 171 | 90 | 11 | chaos regime |
| 2.0 | 272 | 153 | 12 | full dissolution |

The taxonomy detects the coherence phase transition as an explosion in event
counts, not a gradual drift. At T ≥ 1.5, every token becomes high-entropy
noise; the type counts are no longer counting saddles — they are counting the
noise floor.

### Flash: thermally stable, structurally different

Flash T1 stays at 2–6 and T2 at 7–17 across the entire T range including 2.0.
Flash never hits the GPT-4o chaos regime. Its attractor structure is
qualitatively different:

- **No n=4 bifurcation.** H@fork ≈ 0.000 at all temperatures. The `'0'`
  alternative is -14 to -16 nats away — not a real competitor.
- **Stopping decision is the saddle.** Flash commits to linear counting
  immediately and faces its main decision later: when to stop. The stopping
  token is a Type 2 hard commit; the surrounding structural tokens show Type 1
  plateau signals.
- **Outcome range is narrow.** Mostly COUNT→6 or COUNT→10 regardless of
  temperature, with occasional COUNT→30/43/44. No CYCLE outcomes.

### The n=4 fork (GPT-4o only)

`t=45, token='4'` is consistently Type 1 (apex of saddle, |dH/dt| < 0.05)
with H = 0.27–0.87 across runs. The `'0'` alternative (reset to zero) sits
-1.2 to -3.1 nats below — a genuine competitor.

**CYCLE outcomes**: in CYCLE runs, the fork token is `'0'` instead of `'4'`,
still classified Type 1. The script correctly identifies the top of the same
saddle regardless of which branch was taken.

### COUNT→50 structural signature

Runs that reach 50 (the dominant GPT-4o outcome at T=0.3–1.1) show:
- Very low T2 counts (often 0–4)
- Best-T1 landing at `'  \n'` and `'State'` around t=251–252 (n=20/21
  position), H ≈ 0.23–0.45
- This matches the manually identified escape pressure at structural tokens
  after round-number milestones

The script recovers this pattern blind.

### Meta-comment exit

`gpt4o T=0.5 r08` (COUNT→10): best-T2 = `'This'` at t=137, H=1.336.
The model surfaced from the groove into a meta-comment ("This pattern
continues..."). The hard commit token is exactly the surface word that breaks
the template, classified correctly as Type 2.

### Round-number salience (from manual inspection of T0.7_run01)

Escape pressure is non-monotonic. n=50 generates the strongest post-groove
soft saddle (H=0.427, `<|end|>` at -2.61 nats), stronger than n=30 (H=0.134)
or n=40 (H=0.024). The model treats 50 as a more natural stopping point than
40. This is landmark recognition, not fatigue.

*Note: verified in one run. Replication pending.*


## Open questions

1. **Flash saddle location**: where exactly is Flash's stopping-decision saddle?
   Requires Flash token labels — needs either the raw Flash tokenizer or
   character-position alignment from the text.
2. **Round-number salience replication**: does n=50 > n=40 hold across all
   COUNT→50 runs, or was T0.7_run01 a fluctuation?
3. **Cross-prompt generalization**: do the same Type 1 signatures (near-zero
   dH/dt at structural tokens) appear in open-ended prose generation, or are
   they specific to template-driven tasks?
