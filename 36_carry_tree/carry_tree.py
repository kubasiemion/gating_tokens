#!/usr/bin/env python3
"""
carry_tree.py — Experiment 36: Carry tree to depth-4 + temperature sweep

Extends Exp 33 to cover all four structural decimal carries:
  depth-1: 9→10, depth-2: 99→100, depth-3: 999→1000, depth-4: 9999→10000

Each carry sits in its own sequence window (context fits Pythia 2048 limit):
  seqA: 0→150     depth-1, depth-2
  seqB: 900→1020  depth-3
  seqC: 9900→10020 depth-4

Part 1 — Teacher-forced H sweep (T-independent):
  H at each structural/minor/plain position, approach_width, committed_run.

Part 2 — Temperature sweep at each structural carry:
  For each structural carry N→N+1:
    - Build prefix = tokens up to "Incrementing to"
    - At T ∈ TEMPS: sample N_SEEDS continuations
    - Measure: P(correct first token of N+1), H_eff at carry position,
               committed_run (tokens until H < θ_low after carry token)

Pre-registered predictions:
  P36_1: H_structural depth-4 > depth-3 (amplitude scales with synchronization cost)
  P36_2: Approach_width at depth-4 ≥ depth-3 (wider approach for harder carry)
  P36_3: H_plain is near-zero in seqC (pure attractor confirmed at 4-digit scale)
  P36_4: P(correct) decreases with T at structural carries
  P36_5 (key): committed_run FLAT across T (token clock, falsifies SHN log(1/T))
           OR: committed_run grows with log(1/T) (SHN survives)

Usage:
    python carry_tree.py --device cuda
    python carry_tree.py --device cuda --no-sweep   # Part 1 only
    python carry_tree.py --device cuda --n-seeds 10  # fast test
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_DIR = (Path(__file__).parent.parent /
            "32_strata_gates" / "checkpoints" / "pythia-70m" / "step143000")
OUT_DIR  = Path(__file__).parent / "results"

SEQUENCES = [
    {"name": "seqA", "start": 0,    "end": 150},   # depth-1 (9→10) + depth-2 (99→100)
    {"name": "seqB", "start": 900,  "end": 1020},  # depth-3 (999→1000)
    {"name": "seqC", "start": 9900, "end": 10020}, # depth-4 (9999→10000)
]

# Hex sequences — each centred on one structural carry
# depth-1: F→10 (15→16),  depth-2: FF→100 (255→256),  depth-3: FFF→1000 (4095→4096)
SEQUENCES_HEX = [
    {"name": "hexA", "start": 0,    "end": 32},    # depth-1 (F→10)
    {"name": "hexB", "start": 240,  "end": 280},   # depth-2 (FF→100)
    {"name": "hexC", "start": 4080, "end": 4112},  # depth-3 (FFF→1000)
]

TEMPS    = [0.1, 0.5, 1.0, 2.0]
N_SEEDS  = 30
K_GEN    = 25   # tokens to generate after "Incrementing to"

THETA_APPROACH = 0.5    # H > this → in approach
THETA_LOW      = 0.15   # H < this → committed
APPROACH_WIN   = 10     # tokens before carry to measure approach


def fmt(n, base='decimal'):
    if base == 'hex': return hex(n)[2:].upper()
    return str(n)


def count_text(start, end, base='decimal'):
    return "\n".join(
        f"State is {fmt(n,base)}. Incrementing to {fmt(n+1,base)}."
        for n in range(start, end)
    ) + "\n"


def carry_type(n, base='decimal'):
    if base == 'hex':
        if len(hex(n)) < len(hex(n + 1)):  return 'structural'
        if n % 16 == 15:                    return 'minor'
        return 'plain'
    if len(str(n)) < len(str(n + 1)):   return 'structural'
    if n % 10 == 9:                      return 'minor'
    return 'plain'


def carry_depth(n, base='decimal'):
    """Number of digit automata that must synchronize at n→n+1."""
    if base == 'hex':
        depth = 0
        m = n
        while m % 16 == 15:
            depth += 1
            m //= 16
        return depth
    s = str(n)
    depth = 0
    for c in reversed(s):
        if c == '9':
            depth += 1
        else:
            break
    return depth


def build_positions(start, end, tokenizer, base='decimal'):
    """
    Returns: (input_ids, carry_map)
    carry_map: pos → {'n': N, 'type': str, 'depth': int, 'n_toks': int}
    pos = index of token just before first token of N+1
          (H[pos] = surprisal at first token of N+1)
    """
    full_text = count_text(start, end, base)
    full_ids  = tokenizer(full_text)['input_ids']
    carry_map = {}

    for n in range(start, end):
        ctype = carry_type(n, base)
        lines = [f"State is {fmt(i,base)}. Incrementing to {fmt(i+1,base)}."
                 for i in range(start, n)]
        prefix = ("\n".join(lines) + "\n" if lines else "") + \
                 f"State is {fmt(n,base)}. Incrementing to"
        pre_ids  = tokenizer(prefix)['input_ids']
        pos      = len(pre_ids) - 1
        n1_ids   = tokenizer(f" {fmt(n+1,base)}")['input_ids']
        n_toks   = len(n1_ids)
        if 0 <= pos < len(full_ids) - 1:
            carry_map[pos] = {'n': n, 'type': ctype, 'depth': carry_depth(n, base),
                              'n_toks': n_toks, 'n1_ids': n1_ids}

    return full_ids, carry_map


# ── Part 1: teacher-forced H sweep ────────────────────────────────────────────

@torch.no_grad()
def run_teacher_forced(seq_cfg, model, tokenizer, device, base='decimal'):
    start, end, name = seq_cfg['start'], seq_cfg['end'], seq_cfg['name']
    print(f"\n{'='*60}", flush=True)
    print(f"Teacher-forced: {name}  {fmt(start,base)}→{fmt(end,base)}  ({base})", flush=True)

    full_ids, carry_map = build_positions(start, end, tokenizer, base)

    ids    = torch.from_numpy(np.array(full_ids, dtype=np.int64)).unsqueeze(0).to(device)
    logits = model(ids).logits[0].float()
    lp     = F.log_softmax(logits, dim=-1)
    T_len  = len(full_ids)

    H = np.zeros(T_len)
    for t in range(T_len - 1):
        H[t] = float(-lp[t, full_ids[t + 1]])

    # Collect H by carry type; approach_width and committed_run at each carry
    h_by_type = {'structural': [], 'minor': [], 'plain': []}
    carry_details = []

    for pos, cm in sorted(carry_map.items()):
        ctype = cm['type']
        n_toks = cm['n_toks']

        h_total = float(sum(H[pos + i] for i in range(n_toks) if pos + i < T_len - 1))
        h_first = float(H[pos]) if pos < T_len - 1 else float('nan')

        if ctype in h_by_type:
            h_by_type[ctype].append(h_total)

        # Approach_width: tokens in [pos-APPROACH_WIN, pos) with H > THETA_APPROACH
        approach_w = sum(1 for i in range(max(0, pos - APPROACH_WIN), pos)
                         if H[i] > THETA_APPROACH)

        # Committed_run: consecutive tokens in [pos+n_toks, pos+n_toks+20) with H < THETA_LOW
        committed = 0
        for i in range(pos + n_toks, min(pos + n_toks + 30, T_len - 1)):
            if H[i] < THETA_LOW:
                committed += 1
            else:
                break

        carry_details.append({
            'n': cm['n'], 'type': ctype, 'depth': cm['depth'],
            'n_toks': n_toks, 'H_first': h_first, 'H_total': h_total,
            'approach_width': approach_w, 'committed_run': committed,
        })

    # Plain baseline: all non-carry positions
    carry_positions = set()
    for pos, cm in carry_map.items():
        for i in range(cm['n_toks']):
            carry_positions.add(pos + i)
    for t in range(T_len - 1):
        if t not in carry_positions:
            h_by_type['plain'].append(float(H[t]))

    print(f"\n  H by carry type:")
    for ct in ['structural', 'minor', 'plain']:
        vals = h_by_type[ct]
        if vals:
            print(f"    {ct:12s}  n={len(vals):5d}  "
                  f"median={np.median(vals):.4f}  mean={np.mean(vals):.4f}  "
                  f"max={np.max(vals):.4f}", flush=True)

    print(f"\n  Structural carries:")
    for d in sorted(carry_details, key=lambda x: x['n']):
        if d['type'] == 'structural':
            print(f"    {fmt(d['n'],base):>8}→{fmt(d['n']+1,base):<8}  depth={d['depth']}"
                  f"  H_first={d['H_first']:.4f}  H_total={d['H_total']:.4f}"
                  f"  approach_w={d['approach_width']}  committed={d['committed_run']}",
                  flush=True)

    # MW test: structural > plain
    pval = float('nan')
    if h_by_type['structural'] and h_by_type['plain']:
        _, pval = stats.mannwhitneyu(h_by_type['structural'], h_by_type['plain'],
                                     alternative='greater')
    print(f"\n  structural > plain: p={pval:.4f}", flush=True)

    return {
        'name': name, 'base': base, 'start': start, 'end': end,
        'H': H.tolist(),
        'h_stats': {ct: {
            'n': len(v),
            'median': float(np.median(v)) if v else float('nan'),
            'mean': float(np.mean(v)) if v else float('nan'),
            'max': float(np.max(v)) if v else float('nan'),
        } for ct, v in h_by_type.items()},
        'carry_details': carry_details,
        'mw_structural_vs_plain_p': pval,
    }


# ── Part 2: temperature sweep ──────────────────────────────────────────────────

@torch.no_grad()
def temp_sweep_at_carry(n, seq_cfg, model, tokenizer, device, n_seeds, temps,
                        base='decimal'):
    """
    For structural carry N→N+1 in seq_cfg:
    Build prefix up to "Incrementing to", then sample K_GEN tokens at each T.
    Measures: P(correct), H_eff at carry position, committed_run.
    """
    start = seq_cfg['start']
    lines = [f"State is {fmt(i,base)}. Incrementing to {fmt(i+1,base)}."
             for i in range(start, n)]
    prefix = ("\n".join(lines) + "\n" if lines else "") + \
             f"State is {fmt(n,base)}. Incrementing to"
    prefix_ids = tokenizer(prefix)['input_ids']
    correct_ids = tokenizer(f" {fmt(n+1,base)}")['input_ids']
    correct_first = correct_ids[0]

    prefix_tensor = torch.from_numpy(np.array(prefix_ids, dtype=np.int64)).unsqueeze(0).to(device)

    results_by_T = {}
    for T in temps:
        p_correct_list   = []
        h_eff_list       = []   # H(softmax(logits/T)) at carry position
        committed_list   = []   # consecutive tokens with H < θ after carry

        rng = np.random.default_rng(42)
        for seed in range(n_seeds):
            torch.manual_seed(int(rng.integers(0, 2**31)))

            # Get logits at carry position (temperature-independent)
            logits_at_carry = model(prefix_tensor).logits[0, -1, :].float()

            # Effective entropy under temperature T
            scaled = logits_at_carry / T
            log_probs_T = F.log_softmax(scaled, dim=-1)
            probs_T     = log_probs_T.exp()
            h_eff       = float(-(probs_T * log_probs_T).sum())
            h_eff_list.append(h_eff)

            # Sample a full continuation at temperature T
            with torch.no_grad():
                gen = model.generate(
                    prefix_tensor,
                    max_new_tokens=K_GEN,
                    do_sample=True if T > 0.01 else False,
                    temperature=T,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generated = gen[0, len(prefix_ids):].cpu().tolist()

            # P(correct first token)
            p_correct_list.append(int(generated[0] == correct_first) if generated else 0)

            # Committed_run: after first token of N+1, consecutive tokens with H < θ
            # Use teacher-forced H on the generated continuation
            if len(generated) > 1:
                gen_context = gen[0].unsqueeze(0)
                gen_logits  = model(gen_context).logits[0].float()
                gen_lp      = F.log_softmax(gen_logits, dim=-1)
                gen_ids     = gen[0].cpu().tolist()
                gen_H       = [float(-gen_lp[t, gen_ids[t+1]])
                               for t in range(len(prefix_ids), len(gen_ids) - 1)]
                committed = 0
                for h in gen_H[1:]:   # skip carry token itself
                    if h < THETA_LOW:
                        committed += 1
                    else:
                        break
                committed_list.append(committed)

        results_by_T[T] = {
            'p_correct': float(np.mean(p_correct_list)),
            'h_eff_mean': float(np.mean(h_eff_list)),
            'committed_run_mean': float(np.mean(committed_list)) if committed_list else float('nan'),
            'committed_run_std':  float(np.std(committed_list))  if committed_list else float('nan'),
        }
        print(f"    T={T:.1f}  P(correct)={results_by_T[T]['p_correct']:.2f}"
              f"  H_eff={results_by_T[T]['h_eff_mean']:.3f}"
              f"  committed={results_by_T[T]['committed_run_mean']:.2f}", flush=True)

    return results_by_T


def run_temp_sweep(seq_cfg, model, tokenizer, device, n_seeds, temps, base='decimal'):
    start, end, name = seq_cfg['start'], seq_cfg['end'], seq_cfg['name']
    print(f"\n{'='*60}", flush=True)
    print(f"Temperature sweep: {name}  {fmt(start,base)}→{fmt(end,base)}  ({base})", flush=True)

    _, carry_map = build_positions(start, end, tokenizer, base)
    structural = [(pos, cm) for pos, cm in sorted(carry_map.items())
                  if cm['type'] == 'structural']

    sweep_results = {}
    for pos, cm in structural:
        n = cm['n']
        print(f"\n  {fmt(n,base)}→{fmt(n+1,base)}  depth={cm['depth']}:", flush=True)
        r = temp_sweep_at_carry(n, seq_cfg, model, tokenizer, device, n_seeds, temps, base)
        sweep_results[n] = {'depth': cm['depth'], 'temps': r}

    return {'name': name, 'structural_sweeps': sweep_results}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',   default=None)
    parser.add_argument('--no-sweep', action='store_true',
                        help='Skip Part 2 temperature sweep')
    parser.add_argument('--n-seeds',  type=int, default=N_SEEDS)
    parser.add_argument('--no-save',  action='store_true')
    parser.add_argument('--ckpt',     default=None,
                        help='Override checkpoint directory')
    parser.add_argument('--seqs',     nargs='+', default=None,
                        help='Sequence names to run, e.g. seqB seqC hexB hexC')
    parser.add_argument('--base',     default='decimal',
                        choices=['decimal', 'hex'],
                        help='Number base for counting sequences')
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    print(f"Device: {device}  n_seeds={args.n_seeds}", flush=True)

    ckpt_path = Path(args.ckpt) if args.ckpt else CKPT_DIR
    model_tag = ckpt_path.parent.name  # e.g. "pythia-70m" or "pythia-160m"
    print(f"Checkpoint: {ckpt_path}  ({model_tag})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
    dtype     = torch.float16 if 'cuda' in str(device) else torch.float32
    model     = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt_path), torch_dtype=dtype
    ).eval().to(device)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_seqs = SEQUENCES_HEX if args.base == 'hex' else SEQUENCES
    seqs_to_run = [s for s in all_seqs if args.seqs is None or s['name'] in args.seqs]

    tf_results    = {}
    sweep_results = {}

    for seq_cfg in seqs_to_run:
        # Part 1: teacher-forced
        tf = run_teacher_forced(seq_cfg, model, tokenizer, device, base=args.base)
        tf_results[seq_cfg['name']] = tf
        if not args.no_save:
            out = OUT_DIR / f"tf_{seq_cfg['name']}_{model_tag}.json"
            with open(out, 'w') as f:
                json.dump(tf, f, indent=2)
            print(f"  Saved → {out}", flush=True)

        # Part 2: temperature sweep
        if not args.no_sweep:
            sw = run_temp_sweep(seq_cfg, model, tokenizer, device, args.n_seeds, TEMPS,
                                base=args.base)
            sweep_results[seq_cfg['name']] = sw
            if not args.no_save:
                out = OUT_DIR / f"sweep_{seq_cfg['name']}_{model_tag}.json"
                with open(out, 'w') as f:
                    json.dump(sw, f, indent=2)
                print(f"  Saved → {out}", flush=True)

    # ── Summary ───────────────────────────────────────────────────────────────

    print(f"\n\n{'='*70}")
    print("SUMMARY — Structural carries across all sequences")
    print(f"\n  {'N→N+1':>12s}  {'depth':>5s}  {'H_first':>8s}  "
          f"{'approach_w':>10s}  {'committed':>9s}")
    print(f"  {'-'*12}  {'-'*5}  {'-'*8}  {'-'*10}  {'-'*9}")
    for name, tf in tf_results.items():
        b = tf.get('base', 'decimal')
        for d in sorted(tf['carry_details'], key=lambda x: x['n']):
            if d['type'] == 'structural':
                print(f"  {fmt(d['n'],b):>8}→{fmt(d['n']+1,b):<7}  {d['depth']:>5d}  "
                      f"{d['H_first']:>8.4f}  {d['approach_width']:>10d}  "
                      f"{d['committed_run']:>9d}")

    print(f"\nPlain background H (median):")
    for name, tf in tf_results.items():
        bg = tf['h_stats']['plain']['median']
        print(f"  {name}: {bg:.5f}")

    if sweep_results:
        print(f"\n\nTEMPERATURE SWEEP — committed_run by T (P36_5 test)")
        print(f"  {'N→N+1':>12s}  {'depth':>5s}" +
              "".join(f"  T={T:.1f}" for T in TEMPS))
        print(f"  {'-'*12}  {'-'*5}" + "  ------" * len(TEMPS))
        for name, sw in sweep_results.items():
            for n_str, sr in sw['structural_sweeps'].items():
                n = int(n_str)
                row = f"  {fmt(n,args.base):>8}→{fmt(n+1,args.base):<7}  {sr['depth']:>5d}"
                for T in TEMPS:
                    cr = sr['temps'].get(T, {}).get('committed_run_mean', float('nan'))
                    row += f"  {cr:>6.2f}"
                print(row)

        print(f"\n  P36_5: flat → token clock; grows with log(1/T) → SHN")
        print(f"  log(1/T) values: " +
              "  ".join(f"T={T:.1f}:{np.log(1/T):.2f}" for T in TEMPS))

    if not args.no_save:
        combined = OUT_DIR / f"carry_tree_combined_{model_tag}.json"
        with open(combined, 'w') as f:
            json.dump({'tf': tf_results, 'sweep': sweep_results}, f, indent=2)
        print(f"\nCombined → {combined}")


if __name__ == '__main__':
    main()
