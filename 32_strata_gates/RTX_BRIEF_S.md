# RTX Brief — Sub-S: Gate × Zone × Residual LID (Pythia-70M)

Self-contained instructions for a fresh Claude Code session on the RTX machine.
Sub-R is done and committed. Sub-S is next.

## Context

Sub-R (Pythia-160M, whitened) falsified all three predictions: switchboard tokens
have the LOWEST residual LID, middle-zone tokens have the HIGHEST.

Sub-S asks: do gate events (H-peaks in Pythia-70M's own surprisal trace) amplify
the LID signal specifically in the middle zone? If gates are stratum-transition
events, the amplification should be zone-selective — middle zone elevated at gates,
interior zone not (or less so).

## Machine requirements

- CUDA GPU (RTX 3060 or similar)
- Python env with: torch, transformers, sklearn, scipy, numpy
- Pythia-70M checkpoint at `classifier/experiments/32_strata_gates/checkpoints/pythia-70m/step143000/`

## Step 1 — Pull

```bash
cd /home/kuba/claude/cuda
git pull
```

If auth needed:
```bash
git remote set-url origin https://ghp_REDACTED@github.com/kubasiemion/cognitive-architecture.git
git fetch origin && git reset --hard origin/main
```

## Step 2 — Verify

```bash
cd /home/kuba/claude/cuda/classifier/experiments/32_strata_gates
python -c "import torch; print(torch.cuda.is_available())"
ls checkpoints/pythia-70m/step143000/
ls results/token_geography_step143000.json
```

Expected: `True`, model files, geography file present.

## Step 3 — Quick test

```bash
python subS_gate_zone_lid.py --n 3 --no-save
```

Expected: zone map prints ~2516 SW tokens, gate events detected, LID table for 3 texts
(many NaN due to small pools — that's fine for a test).

## Step 4 — Full run

```bash
python subS_gate_zone_lid.py --device cuda
```

Runtime: ~10-30s on RTX (Pythia-70M is small).

## Step 5 — Record results

The script prints three tables (one per zone) showing LID(gate) | LID(nongate) | ratio
across layers, followed by PS1/PS2/PS3 verdicts.

Key numbers to record:
- **Gate fraction** (how many gate events out of total positions)
- **Pool sizes** for (middle, gate) and (interior, gate) at the mid-layer
- **PS1:** ratio_middle at L6 — is gate LID > nongate LID in the middle zone?
- **PS2:** ratio_middle vs ratio_interior at L6 — is the effect zone-selective?
- **PS3:** absolute gate LID ordering at L6 — does middle > interior > SW hold?

Append to `subS_gate_zone_lid/README.md`:

```markdown
## Results (2026-XX-XX, CUDA, 84 texts, Xs)

### Gate events
- Total positions: XXXX  Gate: XXXX (XX%)
- T1: XXXX  T2: XXXX  unclassified: XXXX

### Pool sizes at mid-layer
| zone | gate | nongate |
|---|---|---|
| SW | X | X |
| middle | X | X |
| interior | X | X |

### Whitened TwoNN LID — middle zone
| layer | LID_gate | LID_nongate | ratio |
[paste table from stdout]

### Whitened TwoNN LID — interior zone
| layer | LID_gate | LID_nongate | ratio |
[paste table from stdout]

### Whitened TwoNN LID — SW zone
| layer | LID_gate | LID_nongate | ratio |
[paste table from stdout]

### Prediction verdicts
| PS1 | ... | ... |
| PS2 | ... | ... |
| PS3 | ... | ... |
```

## Step 6 — Commit and push

```bash
cd /home/kuba/claude/cuda
git add classifier/experiments/32_strata_gates/subS_gate_zone_lid/
git commit -m "Exp 32 Sub-S: gate × zone LID — [brief verdict]"
git push
```

## What the results mean

**If PS1 CONFIRMED (gate/nongate > 1.0 in middle zone):**
Gate events are geometrically special at middle-zone positions — the model spans more
directions at the stratum boundary when crossing it than when passing through normally.
This is the first direct evidence that gates have a residual-stream geometric signature.

**If PS1 NOT CONFIRMED:**
Gate events (defined by H-peak in Pythia's surprisal) do not correspond to elevated
geometric complexity in the residual stream, even at the zone where complexity is highest.
Either (a) Pythia's H-peaks on teacher-forced GPT-4o text are not real stratum crossings
(teacher forcing on out-of-distribution text creates H-peaks for other reasons), or
(b) stratum crossings don't leave a same-layer LID footprint in 70M.

**If PS2 CONFIRMED but PS1 borderline:**
The gate × zone interaction is real but the absolute PS1 threshold (ratio > 1.0) is
too strict. A zone-selective ratio pattern (middle > interior) would still be meaningful.

**Note on teacher forcing:** Pythia is being run on GPT-4o completions, not its own
outputs. H-peaks may be inflated where Pythia would have chosen differently.
If gate fraction exceeds 40%, the teacher-forcing mismatch is probably distorting gate
detection. In that case, note it and consider a follow-up using Pythia's own generated
text (same method as Sub-M run 2).
