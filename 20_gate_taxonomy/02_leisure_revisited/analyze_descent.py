#!/usr/bin/env python3
"""
Analyze within-response tight→leisure transitions via gate token taxonomy.

For each response:
  - Compute H(t), dH/dt, Otsu θ
  - Locate transition token (keyword search in text)
  - Compute gate statistics (fraction, mean H, T1/T2/T3) pre vs post transition
  - For Type 1 (soft saddles): plateau width, alternative gap distribution
  - For Type 2 (hard commits): gap to second alternative pre vs post
  - Print comparison table

Usage:
    cd classifier
    python experiments/20_gate_taxonomy/02_leisure_revisited/analyze_descent.py
"""

import json, math
import numpy as np
import tiktoken
from pathlib import Path

DATA = Path(__file__).parent / 'bullshit_descent.json'
ENC  = tiktoken.encoding_for_model('gpt-4o')

# ── thresholds (same as classify_saddles.py) ─────────────────────────────────
DH_PLATEAU = 0.05
DH_SLOPE   = 0.35

# transition markers: first match found after token 30 defines the split
TRANSITION_MARKERS = {
    0: ['Wittgenstein', 'dismissal', 'wrong', 'right to'],   # Gödel prompt
    1: ['however', 'However', 'But', 'but', 'safe', 'cook',  # sausage prompt
        'recommend', 'though', 'challenge', 'result'],
}

# ── signal functions ──────────────────────────────────────────────────────────
def entropy(lps):
    if not lps: return 0.0
    a = np.array(lps, dtype=float)
    lse = a[0] + math.log(sum(math.exp(x - a[0]) for x in a))
    ps  = np.exp(a - lse)
    return float(-np.sum(ps * np.log(ps + 1e-12)))

def otsu(h):
    counts, edges = np.histogram(h, bins=256)
    c  = (edges[:-1] + edges[1:]) / 2
    w  = counts / counts.sum()
    wc = np.cumsum(w); mc = np.cumsum(w * c); mt = mc[-1]
    w0 = wc[:-1]; w1 = 1 - w0
    m0 = np.where(w0 > 1e-9, mc[:-1] / w0, 0)
    m1 = np.where(w1 > 1e-9, (mt - mc[:-1]) / w1, 0)
    return float(c[np.argmax(w0 * w1 * (m0 - m1)**2)])

def classify_event(h_val, dh_val):
    adh = abs(dh_val)
    if   adh < DH_PLATEAU: return 1
    elif adh < DH_SLOPE:   return 2
    else:                   return 3

def alt_gap(lps):
    """Log-prob gap between chosen token and best alternative."""
    if len(lps) < 2: return 0.0
    return float(lps[1] - lps[0])   # negative: larger gap = more certain

def plateau_width(gate_mask, dH, i):
    """How many consecutive gate tokens surround position i with |dH|<DH_PLATEAU."""
    n = len(gate_mask)
    w = 0
    j = i
    while j >= 0 and gate_mask[j] and abs(dH[j]) < DH_PLATEAU:
        w += 1; j -= 1
    j = i + 1
    while j < n and gate_mask[j] and abs(dH[j]) < DH_PLATEAU:
        w += 1; j += 1
    return w

# ── stats for a window ────────────────────────────────────────────────────────
def window_stats(H, dH, top_lps, gate, strs, label):
    n = len(H)
    if n == 0:
        return {'label': label, 'n': 0}

    gate_idx = np.where(gate)[0]
    types = {1:[], 2:[], 3:[]}
    for i in gate_idx:
        t = classify_event(H[i], dH[i])
        types[t].append(i)

    # Type 1: plateau widths and alt gaps
    t1_widths = [plateau_width(gate, dH, i) for i in types[1]]
    t1_gaps   = [alt_gap(top_lps[i]) for i in types[1]]

    # Type 2: alt gaps (hard commit depth)
    t2_gaps   = [alt_gap(top_lps[i]) for i in types[2]]

    # notable tokens (top H per type), gpt4o only (strs may be empty)
    notable = {}
    for tp, idxs in types.items():
        if idxs:
            best = max(idxs, key=lambda i: H[i])
            tok  = strs[best] if strs else '?'
            notable[tp] = (best, round(H[best], 3), round(dH[best], 3), repr(tok))

    return {
        'label'       : label,
        'n'           : n,
        'gate_frac'   : round(gate.sum() / n * 100, 1),
        'H_mean'      : round(H.mean(), 3),
        'H_max'       : round(H.max(), 3),
        't1'          : len(types[1]),
        't2'          : len(types[2]),
        't3'          : len(types[3]),
        't1_width_mean': round(np.mean(t1_widths), 2) if t1_widths else 0,
        't1_gap_mean' : round(np.mean(t1_gaps), 3)   if t1_gaps   else 0,
        't2_gap_mean' : round(np.mean(t2_gaps), 3)   if t2_gaps   else 0,
        'notable'     : notable,
    }

def print_stats(s):
    if s['n'] == 0:
        print(f"    {s['label']}: empty window")
        return
    print(f"    {s['label']} ({s['n']} tokens)")
    print(f"      gate_frac={s['gate_frac']}%  H_mean={s['H_mean']}  H_max={s['H_max']}")
    print(f"      T1={s['t1']}  T2={s['t2']}  T3={s['t3']}")
    print(f"      T1 plateau_width_mean={s['t1_width_mean']}  T1 alt_gap_mean={s['t1_gap_mean']}")
    print(f"      T2 alt_gap_mean={s['t2_gap_mean']}")
    for tp, (pos, h, dh, tok) in sorted(s.get('notable', {}).items()):
        print(f"      best T{tp}: t={pos} H={h} dH={dh:+.3f} {tok}")

# ── main ─────────────────────────────────────────────────────────────────────
with open(DATA) as f:
    data = json.load(f)

for pi, item in enumerate(data):
    print()
    print('=' * 70)
    print(f"PROMPT {pi}: {item['prompt'][:80]}")
    print('=' * 70)

    markers = TRANSITION_MARKERS.get(pi, [])

    for model, resp in item['responses'].items():
        text    = resp['text']
        top_lps = resp['top_logprobs']
        n       = len(top_lps)

        H     = np.array([entropy(lps) for lps in top_lps])
        dH    = np.gradient(H)
        theta = otsu(H)
        gate  = H > theta

        # token strings (gpt4o only — alignment check)
        strs = []
        try:
            toks = ENC.encode(text)
            if len(toks) == n:
                strs = [ENC.decode_single_token_bytes(t).decode('utf-8', 'replace')
                        for t in toks]
        except Exception:
            pass

        # find transition position
        split = None
        joined = ''.join(strs) if strs else text
        for marker in markers:
            pos = joined.find(marker)
            if pos > 0:
                # convert char pos to token pos
                if strs:
                    cum = 0
                    for ti, s in enumerate(strs):
                        cum += len(s)
                        if cum >= pos and ti > 20:
                            split = ti
                            break
                else:
                    # rough char→token estimate
                    split = max(20, int(pos / len(text) * n))
                if split:
                    break

        if split is None:
            split = n // 2   # fallback: midpoint

        print()
        print(f"  ── {model}  n={n}  θ={theta:.3f}  split@t={split} "
              f"({'aligned' if strs else 'no token strings'})")
        if strs and split < len(strs):
            ctx = ''.join(strs[max(0,split-4):split+4])
            print(f"     split context: {repr(ctx)}")

        pre_slice  = slice(0, split)
        post_slice = slice(split, n)

        s_pre  = window_stats(H[pre_slice],  dH[pre_slice],
                              top_lps[pre_slice.start:split],
                              gate[pre_slice],
                              strs[pre_slice] if strs else [],
                              'PRE  (tight)')
        s_post = window_stats(H[post_slice], dH[post_slice],
                              top_lps[split:],
                              gate[post_slice],
                              strs[post_slice] if strs else [],
                              'POST (leisure)')

        print_stats(s_pre)
        print_stats(s_post)

        # delta summary
        if s_pre['n'] > 0 and s_post['n'] > 0:
            dgate = s_post['gate_frac']  - s_pre['gate_frac']
            dHm   = s_post['H_mean']     - s_pre['H_mean']
            dw    = s_post['t1_width_mean'] - s_pre['t1_width_mean']
            dg1   = s_post['t1_gap_mean']   - s_pre['t1_gap_mean']
            dg2   = s_post['t2_gap_mean']   - s_pre['t2_gap_mean']
            print(f"      Δ gate_frac={dgate:+.1f}%  Δ H_mean={dHm:+.3f}  "
                  f"Δ T1_width={dw:+.2f}  Δ T1_gap={dg1:+.3f}  Δ T2_gap={dg2:+.3f}")
            print(f"      {'CONFIRMS' if dgate > 2 else 'WEAK/FLAT'} leisure rise  |  "
                  f"T1 plateaus {'WIDER' if dw > 0.3 else 'similar'}  |  "
                  f"T2 commits {'SHALLOWER' if dg2 > 0.5 else 'similar'}")
