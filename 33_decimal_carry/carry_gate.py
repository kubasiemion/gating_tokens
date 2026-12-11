#!/usr/bin/env python3
"""
carry_gate.py — Experiment 33: Decimal/Binary Carry as Gate Event

Teacher-forcing a counting sequence through Pythia-70M. Measures surprisal H
at every token position.

Decimal mode (default): spikes at 9→10, 99→100, 999→1000.
Binary mode (--base binary): counts in binary numerals; carry depth = number of
  trailing 1-bits in N. Structural carry at N=2^k-1 (all bits flip simultaneously).
  7→8 (111→1000): depth-3; 15→16 (1111→10000): depth-4, etc.

Usage (from 33_decimal_carry/ directory):
    python carry_gate.py
    python carry_gate.py --base binary --device cuda
    python carry_gate.py --no-save   # print only
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.neighbors import NearestNeighbors
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_DIR = Path(__file__).parent.parent / "32_strata_gates" / "checkpoints" / "pythia-70m" / "step143000"
OUT_DIR  = Path(__file__).parent / "results"

TWONN_K  = 4
N_MAX_VEC = 500   # residual vectors per carry type per layer

# ── Sequences ─────────────────────────────────────────────────────────────────

SEQUENCES_DECIMAL = [
    {"name": "seqA", "start": 0,   "end": 150},   # captures 9→10 and 99→100
    {"name": "seqB", "start": 900, "end": 1020},  # captures 999→1000
]

# Binary: 0→64 captures depth-1 through depth-6 carries (63→64 = 111111→1000000)
SEQUENCES_BINARY = [
    {"name": "binA", "start": 0, "end": 64},
]

# Octal: 0→64 captures depth-1 (×7→×0) and depth-2 (77→100 = decimal 63→64)
#        440→520 captures depth-3 (777→1000 = decimal 511→512)
SEQUENCES_OCTAL = [
    {"name": "octA", "start": 0,   "end": 64},   # depth-1 and depth-2
    {"name": "octB", "start": 440, "end": 520},  # depth-3 (511→512)
]

# Roman: 1→101 captures I through XCIX→C; 900→1001 captures CM through CMXCIX→M
SEQUENCES_ROMAN = [
    {"name": "romA", "start": 1,   "end": 101},
    {"name": "romB", "start": 900, "end": 1001},
]


def roman(n):
    vals = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),
            (50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]
    r = ''
    for v, s in vals:
        while n >= v: r += s; n -= v
    return r


def fmt(n, base):
    if base == 'binary': return bin(n)[2:]
    if base == 'octal':  return oct(n)[2:]
    if base == 'roman':  return roman(n)
    return str(n)


def count_text(start, end, base='decimal'):
    lines = [f"State is {fmt(n,base)}. Incrementing to {fmt(n+1,base)}."
             for n in range(start, end)]
    return "\n".join(lines) + "\n"


def carry_depth_binary(n):
    """Trailing 1-bits in n."""
    depth = 0
    while n & 1:
        depth += 1
        n >>= 1
    return depth


def carry_depth_octal(n):
    """Trailing 7-digits in the octal representation of n."""
    depth = 0
    while n % 8 == 7:
        depth += 1
        n //= 8
    return depth


def carry_type(n, base='decimal'):
    """Classify the carry at transition N → N+1."""
    if base == 'binary':
        d = carry_depth_binary(n)
        return 'plain' if d == 0 else f'depth-{d}'
    if base == 'octal':
        d = carry_depth_octal(n)
        return 'plain' if d == 0 else f'depth-{d}'
    if base == 'roman':
        # Classify by change in Roman numeral string length.
        # Positive Δlen = representation SHRINKS = harder transition.
        delta = len(roman(n)) - len(roman(n + 1))
        if delta < 0:  return 'grow'    # representation grows (I→II etc.)
        if delta == 0: return 'same'    # same length, different chars
        return f'shrink-{delta}'        # shrink-1 through shrink-6
    # decimal
    if len(str(n)) < len(str(n + 1)):
        return 'structural'
    if n % 10 == 9:
        return 'minor'
    return 'plain'


# ── Position identification ────────────────────────────────────────────────────

def build_carry_map(start, end, tokenizer, base='decimal'):
    full_text  = count_text(start, end, base)
    full_toks  = tokenizer(full_text)['input_ids']

    # carry_map: h_idx → (N, carry_type, n_toks_of_N_plus_1)
    # h_idx is the position of "to" — H[h_idx] is surprise of first token of N+1.
    # n_toks is how many tokens N+1 occupies; H_total = sum(H[h_idx..h_idx+n_toks-1]).
    carry_map    = {}
    token_labels = ['plain'] * len(full_toks)

    for n in range(start, end):
        ctype = carry_type(n, base)
        lines_before = [f"State is {fmt(i,base)}. Incrementing to {fmt(i+1,base)}."
                        for i in range(start, n)]
        prefix = "\n".join(lines_before)
        if lines_before:
            prefix += "\n"
        prefix += f"State is {fmt(n,base)}. Incrementing to"
        prefix_len = len(tokenizer(prefix)['input_ids'])
        h_idx  = prefix_len - 1
        n_toks = len(tokenizer(f" {fmt(n + 1, base)}")['input_ids'])
        if 0 <= h_idx < len(full_toks) - 1:
            carry_map[h_idx] = (n, ctype, n_toks)
            # Label ALL tokens of N+1 as the carry type so they are excluded from plain
            for i in range(n_toks):
                if h_idx + i < len(token_labels):
                    token_labels[h_idx + i] = ctype

    return full_toks, token_labels, carry_map


# ── TwoNN ─────────────────────────────────────────────────────────────────────

def twonn_lid(X: np.ndarray) -> float:
    n = len(X)
    if n < 10:
        return float('nan')
    k = min(TWONN_K, n - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric='euclidean',
                          algorithm='auto', n_jobs=-1).fit(X)
    dists, _ = nn.kneighbors(X)
    r1, r2 = dists[:, 1], dists[:, 2]
    valid = (r1 > 1e-10) & (r2 > r1)
    if valid.sum() < 5:
        return float('nan')
    return float(valid.sum() / np.sum(np.log(r2[valid] / r1[valid])))


# ── Forward pass ──────────────────────────────────────────────────────────────

@torch.no_grad()
def run_sequence(seq_cfg, model, tokenizer, device, base='decimal'):
    start, end, name = seq_cfg['start'], seq_cfg['end'], seq_cfg['name']
    print(f"\n{'='*60}", flush=True)
    print(f"Sequence {name} ({base}): {start}→{end}", flush=True)

    full_toks, token_labels, carry_map = build_carry_map(start, end, tokenizer, base)
    carry_types_present = sorted(set(c for _, c, _ in carry_map.values()))
    type_counts = {ct: sum(1 for _, c, _ in carry_map.values() if c == ct)
                   for ct in carry_types_present}
    print(f"  Tokens: {len(full_toks)}  |  " +
          "  ".join(f"{ct}:{n}" for ct, n in type_counts.items()) +
          f"  plain:{sum(1 for l in token_labels if l=='plain')}", flush=True)

    # Forward pass
    ids = torch.tensor([full_toks], dtype=torch.long, device=device)
    out = model(ids, output_hidden_states=True)

    logits = out.logits[0].float()          # (T, V)
    lp     = F.log_softmax(logits, dim=-1)
    T      = len(full_toks)

    H = np.zeros(T)
    for t in range(T - 1):
        H[t] = float(-lp[t, full_toks[t + 1]])

    # H_total per carry = sum across all tokens of N+1 (correct observable)
    # Plain H = per-token for all positions not part of any carry span
    all_ctypes = sorted(set(token_labels))
    h_by_type  = {ct: [] for ct in all_ctypes}

    for h_idx, (n, ctype, n_toks) in carry_map.items():
        h_total = sum(H[h_idx + i] for i in range(n_toks) if h_idx + i < T - 1)
        h_by_type[ctype].append(h_total)

    for t, label in enumerate(token_labels[:-1]):
        if label == 'plain':
            h_by_type['plain'].append(H[t])

    carry_details = []
    for h_idx, (n, ctype, n_toks) in sorted(carry_map.items()):
        if h_idx < T - 1:
            h_first = float(H[h_idx])
            h_total = float(sum(H[h_idx + i] for i in range(n_toks) if h_idx + i < T - 1))
            carry_details.append({
                'N': n, 'N_repr': fmt(n, base),
                'N_plus_1': n + 1, 'N_plus_1_repr': fmt(n + 1, base),
                'carry_type': ctype,
                'n_toks': n_toks,
                'H_first': h_first,
                'H_total': h_total,
                'h_idx': h_idx,
                'token': tokenizer.decode([full_toks[h_idx + 1]]),
            })

    # Residual stream collection
    hidden   = [h[0].float().cpu().numpy() for h in out.hidden_states]
    n_layers = len(hidden) - 1

    res_by_type = {ct: {L: [] for L in range(len(hidden))} for ct in all_ctypes}
    for t, label in enumerate(token_labels):
        for L, h_arr in enumerate(hidden):
            res_by_type[label][L].append(h_arr[t])

    # Whitened TwoNN LID per layer
    rng = np.random.default_rng(42)
    lid_results = {}
    for L in range(len(hidden)):
        all_vecs = []
        for ct in all_ctypes:
            all_vecs.extend(res_by_type[ct][L])
        if len(all_vecs) < 20:
            continue
        arr = np.stack(all_vecs)
        mu  = arr.mean(axis=0, keepdims=True)
        sd  = np.maximum(arr.std(axis=0, keepdims=True), 1e-8)
        lid_row = {}
        for ct in all_ctypes:
            vecs = res_by_type[ct][L]
            if len(vecs) < 5:
                lid_row[ct] = float('nan')
                continue
            X = (np.stack(vecs) - mu) / sd
            if len(X) > N_MAX_VEC:
                idx = rng.choice(len(X), N_MAX_VEC, replace=False)
                X   = X[idx]
            lid_row[ct] = twonn_lid(X)
        lid_results[L] = lid_row

    # Print H_total by carry type (one entry per carry; plain is per-token)
    print(f"\n  H_total by carry type:", flush=True)
    for ct in sorted(all_ctypes, key=lambda x: (x == 'plain', x)):
        vals = h_by_type[ct]
        if vals:
            print(f"    {ct:12s}  n={len(vals):5d}  "
                  f"mean={np.mean(vals):.4f}  median={np.median(vals):.4f}  "
                  f"max={np.max(vals):.4f}", flush=True)

    print(f"\n  All carry H_total values (sorted by depth):", flush=True)
    for d in sorted(carry_details, key=lambda x: x['carry_type']):
        if d['carry_type'] != 'plain':
            flag = '' if d['n_toks'] == 1 else f" [{d['n_toks']}tok]"
            print(f"    {d['N_repr']:>10s}→{d['N_plus_1_repr']:<10s}  "
                  f"{d['carry_type']:12s}  H_total={d['H_total']:.4f}"
                  f"  H_first={d['H_first']:.4f}{flag}", flush=True)

    print(f"\n  LID at L{n_layers} by carry type:", flush=True)
    if n_layers in lid_results:
        for ct in sorted(all_ctypes, key=lambda x: (x == 'plain', x)):
            v = lid_results[n_layers].get(ct, float('nan'))
            n_vecs = len(res_by_type[ct][n_layers])
            print(f"    {ct:12s}  LID={v:.2f}  (n={n_vecs})", flush=True)

    # Prediction verdicts: each non-plain type vs plain
    p_vals = h_by_type.get('plain', [])
    print(f"\n  Carry H vs plain (MW, one-tailed):", flush=True)
    for ct in sorted(all_ctypes):
        if ct == 'plain':
            continue
        ct_vals = h_by_type[ct]
        if ct_vals and p_vals:
            _, pval = stats.mannwhitneyu(ct_vals, p_vals, alternative='greater')
            v = 'CONFIRMED' if pval < 0.05 else 'n.s.'
            print(f"    {ct:12s} > plain: {v}  p={pval:.4f}", flush=True)

    return {
        'name': name, 'base': base, 'start': start, 'end': end,
        'n_tokens': T,
        'H': H.tolist(),
        'token_labels': token_labels,
        'carry_details': carry_details,
        'h_stats': {ct: {
            'n': len(v), 'mean': float(np.mean(v)) if v else float('nan'),
            'median': float(np.median(v)) if v else float('nan'),
            'max': float(np.max(v)) if v else float('nan'),
            'p95': float(np.percentile(v, 95)) if v else float('nan'),
        } for ct, v in h_by_type.items()},
        'lid': {str(L): lid_results[L] for L in lid_results},
    }


# ── Attention + logit-lens analysis ──────────────────────────────────────────

@torch.no_grad()
def analyse_attention(seq_cfg, model_attn, tokenizer, device, base='binary'):
    """
    Second forward pass (eager attention + hidden states) for a single sequence.

    For each carry position h_idx we extract:
      (a) Per-layer mean-over-heads attention on N's token(s).
      (b) Per-head attention on N's token(s) at the final layer.
      (c) Logit lens: rank of the correct carry target at each layer,
          using final_layer_norm → embed_out applied to each hidden state.

    Attention on N measures: does the model look back at the bits it must carry?
    Logit lens measures: at which layer does the correct answer crystallise?
    """
    start, end = seq_cfg['start'], seq_cfg['end']
    full_toks, _, carry_map = build_carry_map(start, end, tokenizer, base)
    T = len(full_toks)
    n_layers = model_attn.config.num_hidden_layers  # 6
    n_heads  = model_attn.config.num_attention_heads  # 8

    ids = torch.tensor([full_toks], dtype=torch.long, device=device)
    out = model_attn(ids, output_hidden_states=True, output_attentions=True)

    # attentions: tuple of (1, n_heads, T, T) per layer
    attn = np.stack([a[0].float().cpu().numpy() for a in out.attentions])
    # hidden_states: tuple of (1, T, d_model), one per layer + embedding
    hiddens = [h[0].float().cpu() for h in out.hidden_states]  # list of (T, d_model)

    # Precompute logit-lens predictions at every layer for every position
    # lm_logits[l][pos] = log-prob over vocab at layer l, position pos
    def logit_lens_layer(l):
        h = hiddens[l].to(device)  # (T, d_model)
        return model_attn.embed_out(
            model_attn.gpt_neox.final_layer_norm(h)
        ).cpu().float().numpy()  # (T, vocab_size)

    results = []
    for h_idx, (n, ctype, n_toks_target) in sorted(carry_map.items()):
        if ctype == 'plain' or h_idx >= T - 1:
            continue

        # --- Token span of N in the sequence ---
        lines_before = [f"State is {fmt(i,base)}. Incrementing to {fmt(i+1,base)}."
                        for i in range(start, n)]
        prefix = "\n".join(lines_before)
        if lines_before:
            prefix += "\n"
        prefix += "State is"
        n_start = len(tokenizer(prefix)['input_ids'])
        n_repr_ids = tokenizer(f" {fmt(n, base)}")['input_ids']
        n_end   = n_start + len(n_repr_ids)

        # --- Attention on N's tokens: shape (n_layers, n_heads) ---
        a_row = attn[:, :, h_idx, :]          # (n_layers, n_heads, T)
        attn_on_N = a_row[:, :, n_start:n_end].sum(-1)  # (n_layers, n_heads)

        # --- Logit lens: rank of target at each layer ---
        target_ids = tokenizer(f" {fmt(n + 1, base)}")['input_ids']
        target_tok = target_ids[0]  # first (and for carries, often only) token

        ranks = []
        target_probs = []
        for l in range(n_layers + 1):
            logits_l = logit_lens_layer(l)  # (T, V)
            row = logits_l[h_idx]           # (V,)
            rank = int((row > row[target_tok]).sum()) + 1   # 1-based rank
            probs = np.exp(row - row.max())
            probs /= probs.sum()
            ranks.append(rank)
            target_probs.append(float(probs[target_tok]))

        depth = int(ctype.split('-')[1]) if '-' in ctype else 0
        is_structural = (n > 0 and (n & (n + 1)) == 0)

        results.append({
            'n': n, 'repr': fmt(n, base),
            'ctype': ctype, 'depth': depth,
            'is_structural': is_structural,
            'h_idx': h_idx,
            'n_repr_toks': [tokenizer.decode([t]) for t in n_repr_ids],
            'target_tok': tokenizer.decode([target_tok]),
            'attn_on_N_mean_per_layer': attn_on_N.mean(1).tolist(),
            'attn_on_N_per_head_final': attn_on_N[-1].tolist(),
            'logit_lens_rank': ranks,          # 1-based rank of target at each layer
            'logit_lens_prob': target_probs,   # P(target) at each layer
        })

    # ── Print results ─────────────────────────────────────────────────────────

    print(f"\n{'='*65}", flush=True)
    print(f"Attention analysis  ({base}, {seq_cfg['name']})", flush=True)

    # 1. Attention on N by depth × layer
    by_depth = {}
    for r in results:
        by_depth.setdefault(r['depth'], []).append(r)

    print(f"\n  Mean attention on N's token(s) at carry position, by depth × layer")
    hdr = f"  {'carry':>10}  {'n':>3}" + "".join(f"  L{l}" for l in range(n_layers))
    print(hdr)
    for d in sorted(by_depth):
        arr = np.mean([r['attn_on_N_mean_per_layer'] for r in by_depth[d]], axis=0)
        row = f"  {'depth-'+str(d):>10}  {len(by_depth[d]):>3}" + \
              "".join(f"  {v:.2f}" for v in arr)
        print(row)

    # 2. Logit-lens: when does target first hit rank-1?
    print(f"\n  Logit lens — rank of carry target at each layer (structural carries):")
    hdr2 = f"  {'N→N+1':>18}  {'depth':>7}" + \
           "".join(f" L{l:1d}(r)" for l in range(n_layers + 1))
    print(hdr2)
    for r in results:
        if not r['is_structural']:
            continue
        ranks = r['logit_lens_rank']
        row = f"  {r['repr']:>8}→{fmt(r['n']+1,base):<8}  {r['ctype']:>7}" + \
              "".join(f" {rk:5d}" for rk in ranks)
        print(row)

    # 3. Per-head attention at final layer for structural carries
    print(f"\n  Per-head attention on N at L{n_layers} (structural carries):")
    print(f"  {'N':>10}  {'depth':>7}" +
          "".join(f"  h{h}" for h in range(n_heads)))
    for r in results:
        if not r['is_structural']:
            continue
        heads = r['attn_on_N_per_head_final']
        row = (f"  {r['repr']:>10}  {r['ctype']:>7}" +
               "".join(f"  {v:.2f}" for v in heads))
        print(row)

    # 4. Top attended tokens at L{n_layers} for each structural carry
    print(f"\n  Top-5 attended tokens at L{n_layers} (mean over heads) — structural carries:")
    for r in results:
        if not r['is_structural']:
            continue
        row_attn = attn[n_layers - 1, :, r['h_idx'], :].mean(0)  # (T,)
        top_idx  = np.argsort(row_attn)[::-1][:6]
        top_toks = [(tokenizer.decode([full_toks[i]]), float(row_attn[i]), i)
                    for i in top_idx if i != r['h_idx']][:5]
        print(f"\n  {r['repr']:>8}→{fmt(r['n']+1,base):<8}  {r['ctype']:>7}  "
              f"N_toks={r['n_repr_toks']}")
        for tok_str, attn_v, pos in top_toks:
            print(f"    pos={pos:4d}  {attn_v:.3f}  '{tok_str}'")

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',    default=None)
    parser.add_argument('--base',      default='decimal',
                        choices=['decimal', 'binary', 'octal', 'roman'])
    parser.add_argument('--attention', action='store_true',
                        help='Run attention + logit-lens analysis after main pass')
    parser.add_argument('--ckpt',      default=None,
                        help='Override checkpoint directory (default: pythia-70m step143000)')
    parser.add_argument('--no-save',   action='store_true')
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    print(f"Device: {device}  base: {args.base}", flush=True)

    if not CKPT_DIR.exists():
        print(f"ERROR: checkpoint not found at {CKPT_DIR}")
        sys.exit(1)

    ckpt_path = Path(args.ckpt) if args.ckpt else CKPT_DIR
    if not ckpt_path.exists():
        print(f"ERROR: checkpoint not found at {ckpt_path}")
        sys.exit(1)
    print(f"Loading model from {ckpt_path}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
    dtype     = torch.float16 if 'cuda' in str(device) else torch.float32
    model     = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt_path), torch_dtype=dtype, output_hidden_states=False
    ).eval().to(device)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sequences = {'binary':  SEQUENCES_BINARY,
                 'octal':   SEQUENCES_OCTAL,
                 'decimal': SEQUENCES_DECIMAL,
                 'roman':   SEQUENCES_ROMAN}[args.base]
    all_results = {}

    for seq_cfg in sequences:
        res = run_sequence(seq_cfg, model, tokenizer, device, base=args.base)
        all_results[seq_cfg['name']] = res
        if not args.no_save:
            tag = f"_{args.base}" if args.base != 'decimal' else ''
            out = OUT_DIR / f"carry_gate_{seq_cfg['name']}{tag}.json"
            with open(out, 'w') as f:
                json.dump(res, f, indent=2)
            print(f"  Saved → {out}", flush=True)

    # Summary: all carry H_total values sorted by depth
    print(f"\n{'='*60}")
    print(f"All carry H_total values ({args.base}):")
    for name, res in all_results.items():
        for d in sorted(res['carry_details'],
                        key=lambda x: (x['carry_type'] == 'plain', x['carry_type'], x['N'])):
            if d['carry_type'] != 'plain':
                flag = '' if d['n_toks'] == 1 else f" [{d['n_toks']}tok]"
                print(f"  {d['N_repr']:>10s}→{d['N_plus_1_repr']:<10s}  "
                      f"{d['carry_type']:12s}  H_total={d['H_total']:.4f}"
                      f"  H_first={d['H_first']:.4f}{flag}")

    if not args.no_save:
        tag      = f"_{args.base}" if args.base != 'decimal' else ''
        combined = OUT_DIR / f"carry_gate_combined{tag}.json"
        with open(combined, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\nCombined → {combined}")

    # ── Attention + logit-lens analysis ───────────────────────────────────────
    if args.attention:
        print(f"\nLoading model with eager attention for analysis...", flush=True)
        del model
        if 'cuda' in str(device):
            torch.cuda.empty_cache()
        model_attn = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt_path),
            torch_dtype=torch.float32,
            attn_implementation='eager',
            output_hidden_states=False,
        ).eval().to(device)

        attn_all = {}
        for seq_cfg in sequences:
            attn_res = analyse_attention(seq_cfg, model_attn, tokenizer, device,
                                         base=args.base)
            attn_all[seq_cfg['name']] = [
                {k: v for k, v in r.items()} for r in attn_res
            ]

        if not args.no_save:
            base_tag  = f"_{args.base}" if args.base != 'decimal' else ''
            model_tag = f"_{Path(ckpt_path).parent.name}"  # e.g. _pythia-70m
            attn_out  = OUT_DIR / f"carry_gate_attention{base_tag}{model_tag}.json"
            with open(attn_out, 'w') as f:
                json.dump(attn_all, f, indent=2)
            print(f"\nAttention results → {attn_out}")


if __name__ == '__main__':
    main()
