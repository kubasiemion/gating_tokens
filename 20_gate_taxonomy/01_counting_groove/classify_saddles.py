#!/usr/bin/env python3
"""
Classify gate tokens in 13_attractor_temp_sweep data by type:
  Type 1 — soft saddle / plateau  : H > θ, |dH/dt| < DH_PLATEAU
  Type 2 — hard commit            : H > θ, |dH/dt| < DH_SLOPE  (apex)
  Type 3 — transit slope          : H > θ, |dH/dt| >= DH_SLOPE

GPT-4o: token strings recovered via tiktoken (alignment verified).
Flash:  H/dH only (different tokenizer — no reliable string labels).
"""

import json, math, os, re, sys
import numpy as np
import tiktoken
from pathlib import Path
from collections import defaultdict

RAW   = Path(__file__).parents[1] / '13_attractor_temp_sweep/raw'
ENC   = tiktoken.encoding_for_model('gpt-4o')

# ── thresholds ────────────────────────────────────────────────────────────────
DH_PLATEAU = 0.05   # |dH/dt| below this → plateau (Type 1)
DH_SLOPE   = 0.35   # |dH/dt| above this → transit slope (Type 3)
H_MIN_GATE = 0.08   # floor for gate events (replaces Otsu for very sparse H)

def entropy(lps):
    if not lps: return 0.0
    a = np.array(lps, dtype=float)
    lse = a[0] + math.log(sum(math.exp(x - a[0]) for x in a))
    ps  = np.exp(a - lse)
    return float(-np.sum(ps * np.log(ps + 1e-12)))

def otsu(h):
    counts, edges = np.histogram(h, bins=256)
    c = (edges[:-1] + edges[1:]) / 2
    w = counts / counts.sum(); wc = np.cumsum(w); mc = np.cumsum(w * c); mt = mc[-1]
    w0 = wc[:-1]; w1 = 1 - w0
    m0 = np.where(w0 > 1e-9, mc[:-1] / w0, 0)
    m1 = np.where(w1 > 1e-9, (mt - mc[:-1]) / w1, 0)
    return float(c[np.argmax(w0 * w1 * (m0 - m1)**2)])

def classify(H, dH, theta):
    gate = H > max(theta, H_MIN_GATE)
    types = []
    for i in np.where(gate)[0]:
        adh = abs(dH[i])
        if   adh < DH_PLATEAU: t = 1
        elif adh < DH_SLOPE:   t = 2
        else:                   t = 3
        types.append((int(i), float(H[i]), float(dH[i]), t))
    return types

def outcome(text, n):
    if 'Incrementing to 0' in text and 'Incrementing to 5' not in text:
        return 'CYCLE'
    if n < 80: return f'STOP@{n}'
    import re as re_
    nums = [int(x) for x in re_.findall(r'\b(\d+)\b', text) if int(x) < 1000]
    top  = max(nums) if nums else 0
    return f'COUNT→{top}'

# ── main ─────────────────────────────────────────────────────────────────────
rows = []
for fname in sorted(os.listdir(RAW)):
    m = re.match(r'(flash|gpt4o)_T([\d.]+)_run(\d+)\.json', fname)
    if not m: continue
    model, temp, run = m.group(1), float(m.group(2)), int(m.group(3))

    with open(RAW / fname) as f:
        d = json.load(f)

    top_lps = d['top_lps']
    H   = np.array([entropy(lps) for lps in top_lps])
    dH  = np.gradient(H)
    theta = otsu(H)
    n   = len(H)
    out = outcome(d['text'], n)
    events = classify(H, dH, theta)

    # token labels for gpt4o only
    labels = {}
    if model == 'gpt4o':
        try:
            toks = ENC.encode(d['text'])
            if len(toks) == n:
                strs = [ENC.decode_single_token_bytes(t).decode('utf-8','replace') for t in toks]
                labels = {i: s for i, s in enumerate(strs)}
        except: pass

    counts = {1:0, 2:0, 3:0}
    for ev in events: counts[ev[3]] += 1

    # notable: highest-H event per type
    notable = {}
    for i, h, dh, t in events:
        if t not in notable or h > notable[t][1]:
            notable[t] = (i, h, dh, labels.get(i, '?'))

    rows.append(dict(model=model, temp=temp, run=run, out=out,
                     n=n, theta=round(theta,3),
                     t1=counts[1], t2=counts[2], t3=counts[3],
                     notable=notable))

# ── print compact table ───────────────────────────────────────────────────────
print(f"{'model':7s} {'T':5s} {'run':3s} {'outcome':12s} "
      f"{'θ':5s} {'T1':3s} {'T2':3s} {'T3':3s}  "
      f"best-T1(pos,H,tok)              best-T2(pos,H,tok)")
print('─'*100)
for r in rows:
    n1 = r['notable'].get(1); n2 = r['notable'].get(2)
    s1 = f"t={n1[0]:4d} H={n1[1]:.3f} {repr(n1[3])[:14]}" if n1 else '—'
    s2 = f"t={n2[0]:4d} H={n2[1]:.3f} {repr(n2[3])[:14]}" if n2 else '—'
    print(f"{r['model']:7s} {r['temp']:5.1f} r{r['run']:02d} {r['out']:12s} "
          f"{r['theta']:5.3f} {r['t1']:3d} {r['t2']:3d} {r['t3']:3d}  "
          f"{s1:32s} {s2}")

# ── aggregate by model × temp ─────────────────────────────────────────────────
print()
print("── Aggregate (mean over runs) ──────────────────────────────────")
print(f"{'model':7s} {'T':5s} {'runs':5s} {'outcomes':30s} {'T1':>5s} {'T2':>5s} {'T3':>5s}")
print('─'*70)
from itertools import groupby
key = lambda r: (r['model'], r['temp'])
for (model, temp), grp in groupby(sorted(rows, key=key), key=key):
    grp = list(grp)
    outs = [r['out'] for r in grp]
    out_summary = ', '.join(sorted(set(outs)))[:30]
    t1 = np.mean([r['t1'] for r in grp])
    t2 = np.mean([r['t2'] for r in grp])
    t3 = np.mean([r['t3'] for r in grp])
    print(f"{model:7s} {temp:5.1f} {len(grp):5d} {out_summary:30s} {t1:5.1f} {t2:5.1f} {t3:5.1f}")
