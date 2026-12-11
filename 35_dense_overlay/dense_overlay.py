#!/usr/bin/env python3
"""
dense_overlay.py — Experiment 35: Dense checkpoint overlay of induction score × L0 LID.

Exp 34 established causal ordering: induction circuits form (step64→step1000) BEFORE
the L0 LID cliff (step1000→step4000). But both observations span single checkpoint
windows — the precise timing within each window is unknown.

With 7 checkpoints (step64, 128, 256, 512, 1000, 2000, 4000) we can resolve:
  (a) when exactly induction circuits form in the step64→step1000 window
  (b) when exactly L0 starts collapsing in the step1000→step4000 window
  (c) whether there is a measurable gap between (a) and (b)

L0 LID: TwoNN on the embedding table (same as l0_lid_sweep.py Sub-H).
Induction: Olsson-style first_pass - second_pass loss (same as induction_score.py Exp 34).

Usage (from 35_dense_overlay/ directory):
    python dense_overlay.py
    python dense_overlay.py --device cuda
    python dense_overlay.py --n-seqs 200
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path(__file__).parent.parent / "32_strata_gates" / "checkpoints" / "pythia-70m"
OUT_DIR   = Path(__file__).parent / "results"

# Dense steps: fill both windows
#   induction window: step64 → step1000  (step128, step256, step512 are new)
#   LID cliff window: step1000 → step4000 (step2000 is new)
STEPS = ["step64", "step128", "step256", "step512", "step1000", "step2000", "step4000"]

# Exp 34 reference for context
EXP34_REF = {
    "step0":      {"induction": -0.0001, "L0_LID": 137.64},
    "step64":     {"induction": -0.0005, "L0_LID": 136.13},
    "step1000":   {"induction":  9.412,  "L0_LID":  99.18},
    "step4000":   {"induction": 10.570,  "L0_LID":  40.87},
    "step143000": {"induction":  5.751,  "L0_LID":  40.58},
}

N_SEQS  = 500
SEQ_LEN = 64
N_SAMPLE_LID = 10_000  # embedding rows subsampled for TwoNN


# ── Induction score (Olsson 2022 style) ───────────────────────────────────────

def measure_induction(model, tokenizer, n_seqs, seq_len, device, rng):
    vocab = tokenizer.vocab_size
    scores = []
    model.eval()
    with torch.no_grad():
        for _ in range(n_seqs):
            seq = rng.integers(0, vocab, size=seq_len, dtype=np.int64)

            # Second pass: [seq][seq] — model saw seq already
            dup  = np.concatenate([seq, seq])
            ids  = torch.from_numpy(dup).unsqueeze(0).to(device)
            lp   = F.log_softmax(model(ids).logits[0].float(), dim=-1)
            second = [float(-lp[seq_len - 1 + t, dup[seq_len + t]]) for t in range(seq_len - 1)]

            # First pass: [random_prefix][seq] — fresh context, no repetition
            prefix = rng.integers(0, vocab, size=seq_len, dtype=np.int64)
            ctx    = np.concatenate([prefix, seq])
            ids2   = torch.from_numpy(ctx).unsqueeze(0).to(device)
            lp2    = F.log_softmax(model(ids2).logits[0].float(), dim=-1)
            first  = [float(-lp2[seq_len - 1 + t, ctx[seq_len + t]]) for t in range(seq_len - 1)]

            scores.append(float(np.mean(first) - np.mean(second)))
    return float(np.mean(scores)), float(np.std(scores) / np.sqrt(len(scores)))


# ── L0 LID (TwoNN on embedding table) ─────────────────────────────────────────

def twonn_lid(X: np.ndarray) -> float:
    """Global TwoNN estimator matching l0_lid_sweep.py (Sub-H) exactly."""
    nn = NearestNeighbors(n_neighbors=3, algorithm='auto').fit(X)
    dists, _ = nn.kneighbors(X)
    r1, r2 = dists[:, 1], dists[:, 2]
    valid = r1 > 1e-12
    r1, r2 = r1[valid], r2[valid]
    n = len(r1)
    if n < 10:
        return float('nan')
    return float(n / np.sum(np.log(r2 / r1)))


def measure_l0_lid(ckpt_path: Path, n_sample: int, rng: np.random.Generator) -> float:
    model = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt_path), torch_dtype=torch.float32, output_hidden_states=False
    )
    emb = model.gpt_neox.embed_in.weight.detach().cpu().float().numpy()
    del model

    if len(emb) > n_sample:
        idx = rng.choice(len(emb), n_sample, replace=False)
        emb = emb[idx]

    return twonn_lid(emb)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',  default=None)
    parser.add_argument('--n-seqs',  type=int, default=N_SEQS)
    parser.add_argument('--no-save', action='store_true')
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    print(f"Device: {device}  |  n_seqs={args.n_seqs}  seq_len={SEQ_LEN}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "dense_overlay.json"

    # Load existing results for crash-resume
    if not args.no_save and out_file.exists():
        with open(out_file) as f:
            results = json.load(f)
        print(f"Resuming: {list(results.keys())} already done", flush=True)
    else:
        results = {}

    rng = np.random.default_rng(42)

    # Tokenizer from step143000 (shared across checkpoints)
    tok_path = CKPT_BASE / "step143000"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_path))

    for step in STEPS:
        if step in results:
            print(f"  SKIP {step}: already in results", flush=True)
            continue

        ckpt = CKPT_BASE / step
        if not (ckpt / "model.safetensors").exists():
            print(f"  SKIP {step}: weights missing", flush=True)
            continue

        print(f"\n── {step} ──────────────────────────────────────", flush=True)

        # L0 LID (CPU only — just reads embedding table)
        print(f"  L0 LID (embedding table, CPU)...", flush=True)
        l0_lid = measure_l0_lid(ckpt, N_SAMPLE_LID, rng)
        print(f"  L0 LID = {l0_lid:.2f}", flush=True)

        # Induction score
        dtype = torch.float16 if 'cuda' in str(device) else torch.float32
        model = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt), torch_dtype=dtype, output_hidden_states=False
        ).eval().to(device)
        print(f"  Induction score ({args.n_seqs} seqs)...", flush=True)
        ind_score, ind_se = measure_induction(model, tokenizer, args.n_seqs, SEQ_LEN,
                                              device, rng)
        print(f"  Induction score = {ind_score:+.4f} ± {ind_se:.4f}", flush=True)

        del model
        if 'cuda' in str(device):
            torch.cuda.empty_cache()

        results[step] = {'L0_LID': l0_lid, 'induction': ind_score, 'induction_se': ind_se}

        # Incremental save after each checkpoint
        if not args.no_save:
            with open(out_file, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"  Saved → {out_file}", flush=True)

    # ── Overlay table ──────────────────────────────────────────────────────────

    # Combine with Exp34 reference (step0, step1000 re-used where covered)
    all_steps_ordered = ["step0", "step64", "step128", "step256", "step512",
                         "step1000", "step2000", "step4000", "step143000"]
    step_num = {"step0": 0, "step64": 64, "step128": 128, "step256": 256,
                "step512": 512, "step1000": 1000, "step2000": 2000,
                "step4000": 4000, "step143000": 143000}

    print(f"\n\n{'='*72}")
    print(f"Dense overlay: induction score × L0 LID")
    print(f"  (†) = Exp 34 reference values")
    print(f"\n  {'step':12s}  {'ind_score':>11s}  {'±':>6s}  {'L0_LID':>8s}  {'LID_drop%':>10s}")
    print(f"  {'-'*12}  {'-'*11}  {'-'*6}  {'-'*8}  {'-'*10}")

    lid0 = EXP34_REF["step0"]["L0_LID"]
    for step in all_steps_ordered:
        if step in results:
            r = results[step]
            ind, se, lid = r['induction'], r['induction_se'], r['L0_LID']
            drop = 100 * (lid0 - lid) / lid0
            print(f"  {step:12s}  {ind:>+11.4f}  {se:>6.4f}  {lid:>8.2f}  {drop:>9.1f}%")
        elif step in EXP34_REF:
            r = EXP34_REF[step]
            ind, lid = r['induction'], r['L0_LID']
            drop = 100 * (lid0 - lid) / lid0
            print(f"  {step:12s}  {ind:>+11.4f}       †  {lid:>8.2f}†  {drop:>9.1f}%†")

    # ── Find transition points ─────────────────────────────────────────────────

    print(f"\n── Transition analysis ──")

    # Induction: find first step where score > 1.0 (threshold for meaningful induction)
    print(f"\n  Induction threshold crossing (score > 1.0 nats):")
    ind_steps = [(s, results[s]['induction']) for s in STEPS if s in results]
    for step, score in ind_steps:
        flag = " ← FIRST CROSSING" if score > 1.0 and all(
            r < 1.0 for s2, r in ind_steps if step_num.get(s2, 0) < step_num.get(step, 0)
        ) else ""
        print(f"    {step:12s}  {score:+.4f}{flag}")

    # LID: find first step where LID drop > 10% of total drop
    total_drop = lid0 - EXP34_REF["step4000"]["L0_LID"]
    print(f"\n  L0 LID first drop > 10% of total ({total_drop:.1f} units):")
    prev_lid = lid0
    for step in all_steps_ordered:
        if step in results:
            lid = results[step]['L0_LID']
        elif step in EXP34_REF:
            lid = EXP34_REF[step]["L0_LID"]
        else:
            continue
        drop_pct = 100 * (prev_lid - lid) / total_drop
        if drop_pct > 2:
            print(f"    {step:12s}  LID={lid:.2f}  step_drop={prev_lid-lid:.2f}  "
                  f"({drop_pct:.1f}% of total)")
        prev_lid = lid

    if not args.no_save:
        print(f"\nResults at → {out_file}")


if __name__ == '__main__':
    main()
