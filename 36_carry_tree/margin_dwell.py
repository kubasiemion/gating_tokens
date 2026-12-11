#!/usr/bin/env python3
"""
margin_dwell.py — Exp 36 follow-up: logit margin × pre-carry coherence span

Question (revised from Fable's framing):
  Solved carries are compiled — nothing is dynamically dwelling. But at marginal
  carries (near the depth-2/3 crossover), we may see increased coherence span:
  the model needs more tokens of consistent context before synchronization fires.

  Observable: pre-carry H profile — does elevated H start earlier and build more
  gradually before a hard carry than a solved one? And does this span correlate
  with the logit margin (how close the correct token is to being the argmax)?

Measurements per structural carry:
  - logit_margin = log P(correct) - log P(argmax) at carry position
    (negative = correct not argmax; 0 = tie; positive = correct wins)
  - correct_rank = rank of correct token (1 = argmax)
  - H_profile: mean H in pre-carry windows [-3:-1], [-5:-3], [-10:-5], [-20:-10]
  - approach at multiple thresholds: 0.1, 0.3, 0.5 nats (vs. just 0.5)

Models: 70M and 160M (the depth-2/3 crossover sits between them for decimal depth-3)

Usage:
    python margin_dwell.py --device cuda
    python margin_dwell.py --device cuda --ckpt <path-to-160m>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_70M  = (Path(__file__).parent.parent /
             "32_strata_gates" / "checkpoints" / "pythia-70m" / "step143000")
CKPT_160M = (Path(__file__).parent.parent /
             "32_strata_gates" / "pythia_160m" / "checkpoints" /
             "pythia-160m" / "step143000")
OUT_DIR   = Path(__file__).parent / "results"

SEQUENCES = [
    {"name": "seqA", "start": 0,    "end": 150},
    {"name": "seqB", "start": 900,  "end": 1020},
    {"name": "seqC", "start": 9900, "end": 10020},
]

PRE_WINDOWS  = [(1, 3), (3, 5), (5, 10), (10, 20)]  # (lo, hi) tokens before carry
THRESHOLDS   = [0.1, 0.3, 0.5]


def count_text(start, end):
    return "\n".join(
        f"State is {n}. Incrementing to {n+1}." for n in range(start, end)
    ) + "\n"


def carry_type(n):
    if len(str(n)) < len(str(n + 1)): return 'structural'
    if n % 10 == 9:                    return 'minor'
    return 'plain'


def carry_depth(n):
    depth = 0
    s = str(n)
    for c in reversed(s):
        if c == '9': depth += 1
        else: break
    return depth


def build_positions(start, end, tokenizer):
    full_ids = tokenizer(count_text(start, end))['input_ids']
    carry_map = {}
    for n in range(start, end):
        ctype = carry_type(n)
        lines = [f"State is {i}. Incrementing to {i+1}." for i in range(start, n)]
        prefix = ("\n".join(lines) + "\n" if lines else "") + \
                 f"State is {n}. Incrementing to"
        pos    = len(tokenizer(prefix)['input_ids']) - 1
        n1_ids = tokenizer(f" {n+1}")['input_ids']
        if 0 <= pos < len(full_ids) - 1:
            carry_map[pos] = {'n': n, 'type': ctype, 'depth': carry_depth(n),
                              'n_toks': len(n1_ids), 'n1_ids': n1_ids}
    return full_ids, carry_map


@torch.no_grad()
def analyse(seq_cfg, model, tokenizer, device, model_tag):
    start, end, name = seq_cfg['start'], seq_cfg['end'], seq_cfg['name']
    print(f"\n{'='*60}", flush=True)
    print(f"{model_tag}  {name}  {start}→{end}", flush=True)

    full_ids, carry_map = build_positions(start, end, tokenizer)
    ids    = torch.from_numpy(np.array(full_ids, dtype=np.int64)).unsqueeze(0).to(device)
    logits = model(ids).logits[0].float()
    lp     = F.log_softmax(logits, dim=-1)
    T_len  = len(full_ids)

    H = np.array([float(-lp[t, full_ids[t+1]]) for t in range(T_len - 1)] + [0.0])

    records = []
    for pos, cm in sorted(carry_map.items()):
        if cm['type'] != 'structural':
            continue
        n      = cm['n']
        n1_ids = cm['n1_ids']
        correct_first = n1_ids[0]

        # Logit margin and rank at carry position
        lp_carry     = lp[pos].cpu().numpy()          # (V,)
        lp_correct   = float(lp_carry[correct_first])
        lp_argmax    = float(lp_carry.max())
        correct_rank = int((lp_carry > lp_carry[correct_first]).sum()) + 1
        margin       = lp_correct - lp_argmax          # ≤ 0; 0 = correct is argmax

        # Pre-carry H profile — mean H in each window
        h_windows = {}
        for lo, hi in PRE_WINDOWS:
            idxs = [pos - i for i in range(lo, hi) if pos - i >= 0]
            h_windows[f"H_pre_{lo}_{hi}"] = float(np.mean([H[i] for i in idxs])) \
                                             if idxs else float('nan')

        # Approach width at multiple thresholds
        approach = {}
        for θ in THRESHOLDS:
            w = sum(1 for i in range(max(0, pos - 20), pos) if H[i] > θ)
            approach[f"approach_{str(θ).replace('.','p')}"] = w

        # Committed run (teacher-forced, after correct token)
        committed = 0
        for i in range(pos + cm['n_toks'], min(pos + cm['n_toks'] + 30, T_len - 1)):
            if H[i] < 0.15: committed += 1
            else: break

        rec = {
            'model': model_tag, 'seq': name, 'n': n, 'depth': cm['depth'],
            'logit_margin': margin,
            'correct_rank': correct_rank,
            'lp_correct': lp_correct,
            'lp_argmax': lp_argmax,
            'H_at_carry': float(H[pos]),
            'committed_run': committed,
            **h_windows,
            **approach,
        }
        records.append(rec)

        print(f"\n  {n}→{n+1}  depth={cm['depth']}", flush=True)
        print(f"    margin={margin:+.3f}  rank={correct_rank}"
              f"  H={H[pos]:.3f}  committed={committed}", flush=True)
        print(f"    pre-carry H: " +
              "  ".join(f"[-{hi}:-{lo}]={h_windows[f'H_pre_{lo}_{hi}']:.3f}"
                        for lo, hi in PRE_WINDOWS), flush=True)
        print(f"    approach_w(θ=0.1/0.3/0.5): "
              f"{approach['approach_0p1']} / {approach['approach_0p3']} / "
              f"{approach['approach_0p5']}", flush=True)

    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default=None)
    parser.add_argument('--no-save', action='store_true')
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    print(f"Device: {device}", flush=True)

    all_records = []

    for ckpt_path, model_tag in [(CKPT_70M, "pythia-70m"), (CKPT_160M, "pythia-160m")]:
        if not ckpt_path.exists():
            print(f"SKIP {model_tag}: not found at {ckpt_path}", flush=True)
            continue

        print(f"\n{'#'*60}", flush=True)
        print(f"Model: {model_tag}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
        dtype = torch.float16 if 'cuda' in str(device) else torch.float32
        model = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt_path), torch_dtype=dtype
        ).eval().to(device)

        for seq_cfg in SEQUENCES:
            recs = analyse(seq_cfg, model, tokenizer, device, model_tag)
            all_records.extend(recs)

        del model
        if 'cuda' in str(device):
            torch.cuda.empty_cache()

    # Summary table
    print(f"\n\n{'='*75}")
    print(f"Summary — margin × coherence span")
    print(f"\n  {'model':12s}  {'N→N+1':>12s}  {'d':>2s}  {'margin':>8s}  "
          f"{'rank':>5s}  {'H[-3:-1]':>9s}  {'H[-10:-5]':>10s}  {'app(0.1)':>9s}")
    print(f"  {'-'*12}  {'-'*12}  {'-'*2}  {'-'*8}  {'-'*5}  {'-'*9}  {'-'*10}  {'-'*9}")
    for r in all_records:
        print(f"  {r['model']:12s}  {r['n']:6d}→{r['n']+1:<5d}  {r['depth']:>2d}"
              f"  {r['logit_margin']:>+8.3f}  {r['correct_rank']:>5d}"
              f"  {r['H_pre_1_3']:>9.4f}  {r['H_pre_5_10']:>10.4f}"
              f"  {r['approach_0p1']:>9d}")

    print(f"\nMargin interpretation: 0 = correct is argmax; "
          f"negative = correct is not argmax")
    print(f"Coherence span story: hard carries should show elevated H farther "
          f"back (H[-20:-10] elevated, not just H[-3:-1])")

    if not args.no_save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / "margin_dwell.json"
        with open(out, 'w') as f:
            json.dump(all_records, f, indent=2)
        print(f"\nSaved → {out}")


if __name__ == '__main__':
    main()
