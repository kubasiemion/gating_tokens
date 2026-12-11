#!/usr/bin/env python3
"""
induction_score.py — Experiment 34: Induction Head Formation × LID Cliff

Measures induction head strength at each Pythia-70M training checkpoint, then
overlays against the Sub-H LID cliff to test whether upper-layer circuit formation
drives the L0 embedding consolidation.

Induction probe (Olsson et al. 2022 style):
  - Sample N random token sequences of length SEQ_LEN
  - Feed [seq] [seq] (duplicated) → measure loss on second copy = second_pass_loss
  - Feed [fresh_random_prefix] [seq] → measure loss on seq = first_pass_loss
  - Induction score = mean(first_pass_loss - second_pass_loss) per token
  - At random init: score ≈ 0. With induction heads: score > 0.

Sub-H LID reference (Pythia-70M):
  step0:      137.6    step64:   136.1
  step1000:    99.2    step4000:  40.9
  step143000:  40.6

Usage (from 34_induction_cliff/ directory):
    python induction_score.py
    python induction_score.py --device cuda
    python induction_score.py --n-seqs 200 --seq-len 50
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path(__file__).parent.parent / "32_strata_gates" / "checkpoints" / "pythia-70m"
OUT_DIR   = Path(__file__).parent / "results"

STEPS = ["step0", "step64", "step1000", "step4000", "step143000"]

# Sub-H LID reference for overlay
LID_REF = {
    "step0":      137.64,
    "step64":     136.13,
    "step1000":    99.18,
    "step4000":    40.87,
    "step143000":  40.58,
}

N_SEQS   = 500    # number of random sequences
SEQ_LEN  = 64     # length of each sequence (tokens)


def induction_score(model, tokenizer, n_seqs, seq_len, device, rng):
    """
    Returns mean induction score (first_pass_loss - second_pass_loss) per token.

    second_pass: loss on seq when model has just seen seq (positions SEQ_LEN onward)
    first_pass:  loss on seq when preceded by fresh random tokens (no repetition)
    """
    vocab = tokenizer.vocab_size
    scores = []

    model.eval()
    with torch.no_grad():
        for _ in range(n_seqs):
            seq = rng.integers(0, vocab, size=seq_len, dtype=np.int64)

            # ── Second pass: [seq][seq] ──────────────────────────────────────
            dup = np.concatenate([seq, seq])
            ids = torch.from_numpy(dup).unsqueeze(0).to(device)
            logits = model(ids).logits[0].float()  # (2*SEQ_LEN, V)
            lp     = F.log_softmax(logits, dim=-1)
            # Loss on second copy: positions SEQ_LEN-1 → 2*SEQ_LEN-2
            second_losses = []
            for t in range(seq_len - 1):
                pos    = seq_len - 1 + t          # position in full seq
                target = int(dup[pos + 1])
                second_losses.append(float(-lp[pos, target]))

            # ── First pass: [fresh_random_prefix][seq] ───────────────────────
            prefix = rng.integers(0, vocab, size=seq_len, dtype=np.int64)
            ctx    = np.concatenate([prefix, seq])
            ids2   = torch.from_numpy(ctx).unsqueeze(0).to(device)
            logits2 = model(ids2).logits[0].float()
            lp2     = F.log_softmax(logits2, dim=-1)
            first_losses = []
            for t in range(seq_len - 1):
                pos    = seq_len - 1 + t
                target = int(ctx[pos + 1])
                first_losses.append(float(-lp2[pos, target]))

            # Score for this sequence
            diff = np.mean(first_losses) - np.mean(second_losses)
            scores.append(diff)

    return float(np.mean(scores)), float(np.std(scores) / np.sqrt(len(scores)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',   default=None)
    parser.add_argument('--n-seqs',   type=int, default=N_SEQS)
    parser.add_argument('--seq-len',  type=int, default=SEQ_LEN)
    parser.add_argument('--steps',    nargs='+', default=STEPS)
    parser.add_argument('--no-save',  action='store_true')
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    print(f"Device: {device}  |  n_seqs={args.n_seqs}  seq_len={args.seq_len}",
          flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_BASE / "step143000"))
    rng       = np.random.default_rng(42)

    out_file = OUT_DIR / "induction_scores.json"

    # Load existing results for crash-resume
    if not args.no_save and out_file.exists():
        with open(out_file) as f:
            results = json.load(f)
        print(f"Resuming: {list(results.keys())} already done", flush=True)
    else:
        results = {}

    for step in args.steps:
        if step in results:
            print(f"  SKIP {step}: already in results", flush=True)
            continue

        ckpt = CKPT_BASE / step
        if not (ckpt / "model.safetensors").exists():
            print(f"  SKIP {step}: weights missing", flush=True)
            continue

        dtype = torch.float16 if 'cuda' in str(device) else torch.float32
        model = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt), torch_dtype=dtype, output_hidden_states=False
        ).eval().to(device)

        print(f"\n{step}  (measuring {args.n_seqs} sequences)...", flush=True)
        score, se = induction_score(model, tokenizer, args.n_seqs, args.seq_len,
                                    device, rng)
        lid = LID_REF.get(step, float('nan'))
        print(f"  induction_score = {score:+.4f} ± {se:.4f}  |  LID = {lid:.1f}",
              flush=True)

        results[step] = {'induction_score': score, 'se': se, 'LID': lid}

        del model
        if 'cuda' in str(device):
            torch.cuda.empty_cache()

        if not args.no_save:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            with open(out_file, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"  Saved → {out_file}", flush=True)

    # ── Overlay table ─────────────────────────────────────────────────────
    print(f"\n\n{'='*60}")
    print(f"Overlay: induction score vs L0 LID")
    print(f"\n  {'step':12s}  {'induction':>10s}  {'±':>6s}  {'LID':>8s}  "
          f"{'LID_drop%':>10s}")
    lid0 = LID_REF.get("step0", float('nan'))
    for step in args.steps:
        if step not in results:
            continue
        r   = results[step]
        lid = r['LID']
        drop = 100 * (lid0 - lid) / lid0 if lid0 > 0 else float('nan')
        print(f"  {step:12s}  {r['induction_score']:>+10.4f}  "
              f"{r['se']:>6.4f}  {lid:>8.1f}  {drop:>9.1f}%")

    # ── P2/P3 verdict ─────────────────────────────────────────────────────
    s0  = results.get('step0',       {}).get('induction_score', float('nan'))
    s64 = results.get('step64',      {}).get('induction_score', float('nan'))
    s1  = results.get('step1000',    {}).get('induction_score', float('nan'))
    s4  = results.get('step4000',    {}).get('induction_score', float('nan'))
    s14 = results.get('step143000',  {}).get('induction_score', float('nan'))

    print(f"\nP2/P3 analysis:")
    # Where is the major induction jump?
    windows = []
    for (a_step, a_score), (b_step, b_score) in [
            (('step0', s0), ('step64', s64)),
            (('step64', s64), ('step1000', s1)),
            (('step1000', s1), ('step4000', s4)),
            (('step4000', s4), ('step143000', s14))]:
        if a_score == a_score and b_score == b_score:
            windows.append((a_step, b_step, b_score - a_score))
    if windows:
        major_ind_window = max(windows, key=lambda x: x[2])
        print(f"  Largest induction jump: {major_ind_window[0]}→{major_ind_window[1]}"
              f"  Δ={major_ind_window[2]:+.4f}")

    # Where is the major LID cliff?
    lid_windows = [('step0→step64', 137.64-136.13),
                   ('step64→step1000', 136.13-99.18),
                   ('step1000→step4000', 99.18-40.87),
                   ('step4000→step143000', 40.87-40.58)]
    major_lid_window = max(lid_windows, key=lambda x: x[1])
    print(f"  Largest LID drop:        {major_lid_window[0]}  Δ={major_lid_window[1]:+.2f}")

    if major_ind_window and major_lid_window:
        ind_w = major_ind_window[0] + '→' + major_ind_window[1] \
                if major_ind_window else ''
        # Check ordering: does induction peak occur in an EARLIER window?
        step_order = ['step0', 'step64', 'step1000', 'step4000', 'step143000']
        ind_start  = step_order.index(major_ind_window[0])
        lid_start  = step_order.index(major_lid_window[0].split('→')[0])
        if ind_start < lid_start:
            print(f"\n  P3 CONFIRMED: induction rise precedes LID cliff")
            print(f"  → Upper-layer circuits (induction) form first;")
            print(f"     L0 crease consolidation follows (consistent with retro-adaptive cache)")
        elif ind_start == lid_start:
            print(f"\n  P2 CONFIRMED: induction rise and LID cliff coincide")
            print(f"  → Circuit formation and L0 consolidation happen simultaneously")
        else:
            print(f"\n  NEITHER P2 NOR P3: LID cliff precedes induction rise")
            print(f"  → L0 reorganises before upper-layer circuits form (unexpected)")

    if not args.no_save:
        print(f"\nResults at → {out_file}")


if __name__ == '__main__':
    main()
