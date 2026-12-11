# RTX Session Brief — Sub-A: Chess Gate LID

## What you are doing

Running Sub-A of Experiment 32 on the RTX machine.

**Goal:** Show that at gate tokens (detected from the chess model's own H traces),
the residual stream has higher local intrinsic dimension (TwoNN LID) than at matched
non-gate tokens. This tests the core claim: gate events are stratum transitions where
the model spans multiple constraint subspaces simultaneously.

**Why chess:** The chess model has a known generative structure — a deterministic
legality automaton product a stochastic policy process. Unlike Pythia on English text,
we can (in a later step) decompose each gate into which automaton demanded it.
The 5M chess model already shows the saddle-transit pattern (confirmed in earlier work).

## Step 0 — Verify environment

```bash
cd /home/kuba/claude/chess
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected: `True  NVIDIA GeForce RTX 3060` (or similar).

The chess corpus data must be present. Check:
```bash
ls data/raw/lichess_2016-01_annotated.pgn   # main corpus
ls data/raw/studies/                          # study PGNs (already committed)
```

If `lichess_2016-01_annotated.pgn` is missing, fetch it (takes ~30 min):
```bash
cd data
python3 fetch_annotated_games.py 2016-01
```

The 2013-01 bare corpus is NOT needed for Sub-A (we use annotated + studies only).

## Step 1 — Train the chess model

Checkpoints are not committed. Train from scratch (~2-3h on RTX 3060):

```bash
cd /home/kuba/claude/chess
python model/train.py runs/r01_gpt7m_moves/
```

The training loop saves automatically:
- `runs/r01_gpt7m_moves/checkpoints/epoch_005.pt`
- `runs/r01_gpt7m_moves/checkpoints/epoch_010.pt`
- `runs/r01_gpt7m_moves/checkpoints/epoch_015.pt`
- `runs/r01_gpt7m_moves/checkpoints/epoch_020.pt`
- `runs/r01_gpt7m_moves/checkpoints/best.pt`

Watch the val_ppl column. Expected trajectory: ~200 at epoch 1, settling near 4-8 by
epoch 20 (chess is much more constrained than English text).

## Step 2 — Run Sub-A

```bash
cd /home/kuba/claude/cuda/classifier/experiments/32_strata_gates
python subA_chess_gate_lid.py
```

This:
1. Loads each checkpoint
2. Runs 200 chess games (validation split) through the model
3. Detects gate peaks in H (θ_gate=0.5 nats, prominence=0.3)
4. Collects residual stream vectors at gate positions and non-gate positions
5. Runs TwoNN LID per layer — normalized (direction only, strips depth confound)
6. Reports LID(gate) vs LID(non-gate) at each layer and checkpoint

Output goes to: `subA_chess_gate_lid/results/`

Optional flags:
```bash
--n-games 300         # more games = more robust estimates
--checkpoints best    # run only the final checkpoint for a quick test
```

## Step 3 — What to look for

**Primary:** At L6 (final layer), does LID(gate) > LID(non-gate)?
- ratio > 1.0 → CONFIRMED (gate tokens span more dimensions than non-gate)
- ratio ≈ 1.0 → NOT CONFIRMED (gate events are not geometrically special)

**Secondary:** Does the ratio grow through training?
- If the geometry builds up through training (Phase 2), ratio at epoch 5 < ratio at epoch 20
- This would confirm "folding as optimization" — the compression pass makes crossings
  geometrically distinct

**T1 vs T2:** Does T1 (approach) have higher LID than T2 (resolved) at L6?
- T1 = post-peak H stays high → model approaching but not crossing
- T2 = post-peak H drops → model committed, crossed into stratum
- T1 higher LID would mean: approach gates are more geometrically ambiguous

**Gate fraction:** Should be ~20-25% of tokens (consistent with prior work).
If it's near 50%+ the thresholds need raising; near 5%- the thresholds need lowering.

## Step 4 — Commit

```bash
cd /home/kuba/claude/cuda
git add classifier/experiments/32_strata_gates/subA_chess_gate_lid/
git add classifier/experiments/32_strata_gates/subA_chess_gate_lid.py
git commit -m "Exp 32 Sub-A: chess gate LID — [CONFIRMED/NOT CONFIRMED] ratio=[value]"
```

Then write a README at `subA_chess_gate_lid/README.md` with the findings, matching the
style of `subN_residual_geometry/README.md` (pre-registered predictions, result table,
flat interpretation — confirmed or falsified, no retroactive smoothing).

## Context files to read if you need background

- `README.md` (this directory) — full Exp 32 description and all sub-experiment results
- `subN_residual_geometry/` — how TwoNN was used on residual streams (same approach)
- `subM_gate_zone_contingency.py` — how gate detection was implemented for English text
- `/home/kuba/claude/chess/WARMUP.md` — chess model overview

## Key parameters (do not change without documenting)

| Parameter | Value | Reason |
|---|---|---|
| LOG_VOCAB (chess) | log(1458) ≈ 7.29 | chess vocab, not GPT-4o |
| THETA_GATE | 0.5 nats | same as Sub-M |
| THETA_PROM | 0.3 nats | same as Sub-M |
| THETA_LOW | 0.15 nats | T2 threshold |
| THETA_HIGH | 0.40 nats | T1 threshold |
| TwoNN k | 3 | same as Sub-N/Sub-P |
| Normalization | L2 per vector | strips depth confound |
