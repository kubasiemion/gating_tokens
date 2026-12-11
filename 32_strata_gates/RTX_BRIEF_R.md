# RTX Brief — Sub-R: Pythia-160M Residual Stream LID (Whitened)

Self-contained instructions for a fresh Claude Code session on the RTX machine.

## Context

This is Experiment 32 ("Strata and Gates") in the cognitive-architecture project.
Sub-A (chess gate LID) is complete and committed. Sub-R is the next GPU job.

**What Sub-R tests:** Do switchboard tokens (the model's "joker" vocabulary — punctuation,
digits, function words that appear at stratum boundaries) show higher local intrinsic
dimension in the *residual stream* during inference than deep-interior tokens?

Sub-N (on Pythia-70M, unwhitened) was inconclusive. Sub-R corrects two flaws:
1. Uses Pythia-160M (above the joker window; the SW/INT signal is active there)
2. Per-layer z-score whitening before TwoNN (raw vectors confound layer depth with
   geometry; whitening makes layers comparable)

All code is written. You just run it.

## Machine requirements

- CUDA GPU (RTX 3060 or similar; ~4GB VRAM minimum)
- Pythia-160M checkpoint already at:
  `classifier/experiments/32_strata_gates/checkpoints/pythia-160m/step143000/`
- Python env with: torch, transformers, sklearn, scipy, numpy
  (same env used for Sub-A)

## Step 1 — Pull latest code

```bash
cd /home/kuba/claude/cuda
git pull
```

If pull fails (divergent history), reset to remote:
```bash
git fetch origin && git reset --hard origin/main
```

The GitHub token is `ghp_REDACTED`. If authentication
is needed, set it:
```bash
git remote set-url origin https://ghp_REDACTED@github.com/kubasiemion/cognitive-architecture.git
```

## Step 2 — Verify environment

```bash
cd /home/kuba/claude/cuda/classifier/experiments/32_strata_gates
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "from transformers import GPTNeoXForCausalLM; print('transformers OK')"
ls checkpoints/pythia-160m/step143000/
```

Expected: `True  NVIDIA GeForce RTX 3060`, `transformers OK`, and model files listed.

## Step 3 — Quick test (2 texts)

Before the full run, verify the pipeline works:

```bash
python subR_160m_normalized_lid.py --n 2 --no-save
```

Expected output:
- Zone map built (or loaded from cache) with ~2516 switchboard tokens
- Layer count: 0..12 (13 layers total: embedding + 12 transformer blocks)
- Two texts processed in <60s
- LID table printed (will have NaN for small pools — that's fine with n=2)

If you see OOM errors, add `--device cpu` (slower but will work).

## Step 4 — Full run

```bash
python subR_160m_normalized_lid.py --device cuda
```

Runtime estimate: ~5-15 min on RTX 3060 (84 texts × 160M forward pass).

Zone map computation runs first (~2-3 min, CPU): k-means on 50K × 768 embedding
table. This is a one-time cost — cached to `subR_160m_normalized_lid/results/zone_map_160m.json`.

If the run is interrupted after zone map is built, re-running will load the cached
map and skip that step.

## Step 5 — Read and record results

The script prints:
1. Full LID table (zones × layers)
2. PR1/PR2/PR3 prediction verdicts at the final layer
3. SW/INT ratio trajectory across layers

**Key numbers to watch:**

- **PR1 (primary):** Q1 LID vs interior LID at L12. Is Q1 > interior?
- **PR2:** Does SW/INT ratio grow from L0 → some peak → slight compress at L12?
  A peak at L6-L9 would confirm the "fold geometry builds through the network" prediction.
- **PR3:** Is middle between SW and INT at L12?

Record results by appending to `subR_160m_normalized_lid/README.md`:

```markdown
## Results (appended by RTX run)

### Zone map (160M step143000)
- Switchboard n=XXXX, middle n=XXXX, interior n=XXXX
- Q1/Q2/Q3/Q4: each ~625 tokens

### Pool sizes at mid-layer
- Q1: XXXX  Q2: XXXX  Q3: XXXX  Q4: XXXX  middle: XXXX  interior: XXXX

### Whitened TwoNN LID table
| layer | Q1 | Q2 | Q3 | Q4 | middle | interior |
|---|---|---|---|---|---|---|
[paste table from stdout]

### SW/INT ratio by layer
[paste trajectory]

### Prediction verdicts
| PR1 | ... | ... |
| PR2 | ... | ... |
| PR3 | ... | ... |
```

## Step 6 — Commit and push

```bash
cd /home/kuba/claude/cuda
git add classifier/experiments/32_strata_gates/subR_160m_normalized_lid/
git commit -m "Exp 32 Sub-R: 160M whitened LID — [brief verdict, e.g. PR1 CONFIRMED ratio=X.XX]"
git push
```

## What the results mean

**If PR1 CONFIRMED (SW > INT at L12):**
The Robinson et al. saddle-point geometry is not just a static property of the embedding
table — it persists and builds through the full forward pass. Switchboard tokens are
dynamically processed in a higher-dimensional region at every layer. This is the
geometric correlate of the Joker Hypothesis: at switchboard positions the residual
stream genuinely spans multiple stratum directions simultaneously.

**If PR1 NOT CONFIRMED:**
The SW/INT static LID difference (Sub-L) is a consequence of the embedding table
geometry but does not survive the transformer's forward-pass compression. The fold
geometry is present at L0 but erased by the forward pass. This would suggest the
joker mechanism is real at the weight-space level but not at the inference-dynamics
level.

**If PR2 shows a mid-stack peak:**
The fold geometry is actively built by the middle layers (L4-L8) and partially
compressed by the final layers (which collapse toward the logit distribution).
This matches the Sub-A chess finding (peak effect at L4, not L6) and would be a
convergent result across architectures.

**If PR2 is flat or front-loaded:**
The fold geometry is injected at the embedding layer and not further elaborated.
The transformer is using a pre-set geometry, not constructing one.

## Troubleshooting

**OOM error:** Add `--device cpu` (runtime ~30-60 min instead of 5-15 min)

**`classify_compare_log.jsonl` not found:**
The file should be at `../../classify_compare_log.jsonl` relative to
`32_strata_gates/`. Check:
```bash
ls /home/kuba/claude/cuda/classifier/classify_compare_log.jsonl
```

**Zone map gives unexpected counts:**
Re-run with `--rebuild-zones` to recompute from scratch. The cache at
`subR_160m_normalized_lid/results/zone_map_160m.json` will be overwritten.

**transformers not installed:**
```bash
pip install transformers accelerate
```
