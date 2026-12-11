#!/usr/bin/env python3
"""
Blind profiler: combs the JSONL harvest and classifies each response by its
H(t) trajectory shape and gate-event texture — no token strings used.

Profile types
─────────────
Shape (H trajectory over time):
  DESCENT       H_post / H_pre > 1.40  (tight → leisure)
  ASCENT        H_pre  / H_post > 1.40 (leisure → tight, commitment builds)
  GROOVE        H_mean < 0.08          (near-zero throughout, rare spikes)
  FLAT_HIGH     H_mean > 0.70, H_cv < 0.50  (uniformly high, bullshit)
  SINGLE_SPIKE  one isolated peak: H_max > 5× H_trimmed_mean, n_gate < 8

Texture (gate event character):
  SPIKE_DOM     T2/(T1+T2) > 0.65 and T2_rate > 4 per 100t
  PLATEAU_DOM   T1/(T1+T2) > 0.55 and T1 >= 6
  OSCILLATING   H_autocorr_lag10 > 0.30 (periodic structure)

A response gets all matching labels (can be multiple).
'UNCLASSIFIED' if nothing fires.

Usage:
    cd classifier
    python experiments/20_gate_taxonomy/profile_harvest.py [--top N] [--profile PROFILE]
"""

import json, math, argparse
import numpy as np
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).parents[2]   # classifier/

SOURCES = [
    ROOT / 'data/responses_consolidated.jsonl',
    ROOT / 'experiments/01_carrier_freq/09_n78_orbit/responses_n78.jsonl',
    ROOT / 'classify_orbital_flash_log.jsonl',
    ROOT / 'classify_orbital_log.jsonl',
    ROOT / 'classify_crossing_log.jsonl',
]

DH_PLATEAU = 0.05
DH_SLOPE   = 0.35

# ── signal ────────────────────────────────────────────────────────────────────
def entropy(lps):
    if not lps: return 0.0
    a = np.array(lps, dtype=float)
    lse = a[0] + math.log(sum(math.exp(x - a[0]) for x in a))
    ps  = np.exp(a - lse)
    return float(-np.sum(ps * np.log(ps + 1e-12)))

def otsu(h):
    counts, edges = np.histogram(h, bins=256)
    c = (edges[:-1] + edges[1:]) / 2
    w = counts / counts.sum()
    wc = np.cumsum(w); mc = np.cumsum(w * c); mt = mc[-1]
    w0 = wc[:-1]; w1 = 1 - w0
    m0 = np.where(w0 > 1e-9, mc[:-1] / w0, 0)
    m1 = np.where(w1 > 1e-9, (mt - mc[:-1]) / w1, 0)
    return float(c[np.argmax(w0 * w1 * (m0 - m1)**2)])

def alt_gap(lps):
    return float(lps[1] - lps[0]) if len(lps) >= 2 else 0.0

# ── feature extraction ────────────────────────────────────────────────────────
def extract_features(top_lps_list):
    n = len(top_lps_list)
    if n < 40:
        return None

    H   = np.array([entropy(lps) for lps in top_lps_list])
    dH  = np.gradient(H)
    theta = otsu(H)
    gate  = H > theta

    # half-split
    mid   = n // 2
    H_pre  = H[:mid].mean()
    H_post = H[mid:].mean()

    # gate events
    gate_idx = np.where(gate)[0]
    types = {1: [], 2: [], 3: []}
    gaps  = {1: [], 2: []}
    for i in gate_idx:
        adh = abs(dH[i])
        t   = 1 if adh < DH_PLATEAU else (2 if adh < DH_SLOPE else 3)
        types[t].append(i)
        if t in gaps:
            gaps[t].append(alt_gap(top_lps_list[i]))

    t1, t2, t3 = len(types[1]), len(types[2]), len(types[3])
    n_gate = t1 + t2 + t3

    # autocorrelation at lag 10 (oscillation detector)
    H_c = H - H.mean()
    ac  = 0.0
    if H_c.std() > 1e-6 and n > 20:
        lag = min(10, n // 4)
        ac = float(np.corrcoef(H_c[:-lag], H_c[lag:])[0, 1])

    # trimmed mean (ignore top 5%)
    H_trim = np.percentile(H, 95)
    H_tmean = H[H < H_trim].mean() if (H < H_trim).any() else H.mean()

    return dict(
        n          = n,
        H_mean     = float(H.mean()),
        H_std      = float(H.std()),
        H_max      = float(H.max()),
        H_cv       = float(H.std() / H.mean()) if H.mean() > 1e-6 else 0.0,
        H_pre      = float(H_pre),
        H_post     = float(H_post),
        H_slope    = float(np.polyfit(np.arange(n), H, 1)[0]),
        H_tmean    = float(H_tmean),
        gate_frac  = float(gate.mean()),
        theta      = float(theta),
        n_gate     = n_gate,
        t1=t1, t2=t2, t3=t3,
        t2_rate    = t2 / n * 100,
        t1_frac    = t1 / n_gate if n_gate > 0 else 0.0,
        t2_frac    = t2 / n_gate if n_gate > 0 else 0.0,
        t1_gap_mean= float(np.mean(gaps[1])) if gaps[1] else 0.0,
        t2_gap_mean= float(np.mean(gaps[2])) if gaps[2] else 0.0,
        ac_lag10   = float(ac),
    )

# ── profile classifier ────────────────────────────────────────────────────────
def classify_profile(f):
    labels = []

    # shape
    if f['H_mean'] < 0.08:
        labels.append('GROOVE')
    elif (f['H_mean'] > 0.70 and f['H_cv'] < 0.50):
        labels.append('FLAT_HIGH')
    elif (f['H_max'] > 5 * max(f['H_tmean'], 1e-6) and f['n_gate'] < 8):
        labels.append('SINGLE_SPIKE')
    elif f['H_pre'] > 1e-6 and f['H_post'] / f['H_pre'] > 1.40:
        labels.append('DESCENT')
    elif f['H_post'] > 1e-6 and f['H_pre'] / f['H_post'] > 1.40:
        labels.append('ASCENT')

    # texture (only if enough gate events)
    if f['n_gate'] >= 8:
        if f['t2_frac'] > 0.65 and f['t2_rate'] > 4:
            labels.append('SPIKE_DOM')
        if f['t1_frac'] > 0.55 and f['t1'] >= 6:
            labels.append('PLATEAU_DOM')

    if f['ac_lag10'] > 0.30:
        labels.append('OSCILLATING')

    return labels if labels else ['UNCLASSIFIED']

# ── loader ────────────────────────────────────────────────────────────────────
def load_all():
    records = []
    for path in SOURCES:
        if not path.exists():
            continue
        with open(path) as fp:
            for line in fp:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                # normalise lp key
                if 'top_logprobs' in d:
                    lps = d['top_logprobs']
                elif 'top_lps' in d:
                    lps = d['top_lps']
                else:
                    continue
                if not lps or not isinstance(lps[0], list):
                    continue
                uid    = d.get('uid', d.get('ts', '?'))
                model  = d.get('model', '?')
                prompt = d.get('prompt', '?')
                lang   = d.get('language', '?')
                temp   = d.get('temperature', '?')
                regime = d.get('regime', d.get('full_synth_label', '?'))
                records.append(dict(uid=uid, model=model, prompt=prompt,
                                    lang=lang, temp=temp, regime=regime,
                                    lps=lps, source=path.name))
    return records

# ── main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top',     type=int, default=5,
                    help='top N examples to show per profile')
    ap.add_argument('--profile', default=None,
                    help='show only this profile (e.g. DESCENT)')
    args = ap.parse_args()

    print('Loading harvest…')
    records = load_all()
    print(f'  {len(records)} responses with top_logprobs')

    print('Extracting features…')
    results = []
    for rec in records:
        f = extract_features(rec['lps'])
        if f is None:
            continue
        labels = classify_profile(f)
        results.append({**rec, **f, 'labels': labels})

    # ── summary table ─────────────────────────────────────────────────────────
    from collections import Counter
    label_counts = Counter()
    for r in results:
        for l in r['labels']:
            label_counts[l] += 1

    print(f'\n{"─"*60}')
    print(f'PROFILE DISTRIBUTION  (n={len(results)} responses)')
    print(f'{"─"*60}')
    for label, count in label_counts.most_common():
        pct = count / len(results) * 100
        print(f'  {label:20s} {count:5d}  ({pct:.1f}%)')

    # ── per-profile top examples ──────────────────────────────────────────────
    profile_filter = [args.profile] if args.profile else label_counts.keys()

    sort_key = {
        'DESCENT'     : lambda r: r['H_post'] / max(r['H_pre'], 1e-6),
        'ASCENT'      : lambda r: r['H_pre']  / max(r['H_post'], 1e-6),
        'GROOVE'      : lambda r: -r['H_mean'],
        'FLAT_HIGH'   : lambda r: r['H_mean'],
        'SINGLE_SPIKE': lambda r: r['H_max'] / max(r['H_tmean'], 1e-6),
        'SPIKE_DOM'   : lambda r: r['t2_rate'],
        'PLATEAU_DOM' : lambda r: r['t1_frac'],
        'OSCILLATING' : lambda r: r['ac_lag10'],
        'UNCLASSIFIED': lambda r: r['H_mean'],
    }

    for label in profile_filter:
        members = [r for r in results if label in r['labels']]
        if not members:
            continue
        members.sort(key=sort_key.get(label, lambda r: r['H_mean']), reverse=True)
        print(f'\n{"═"*60}')
        print(f'  {label}  ({len(members)} responses)')
        print(f'{"═"*60}')
        for r in members[:args.top]:
            prompt_snip = repr(r['prompt'][:70])
            ratio = (r['H_post']/max(r['H_pre'],1e-6) if label=='DESCENT'
                     else r['H_pre']/max(r['H_post'],1e-6) if label=='ASCENT'
                     else None)
            print(f"  [{r['source']}]  model={r['model'][:12]}  "
                  f"T={r['temp']}  regime={str(r['regime'])[:18]}")
            print(f"  prompt: {prompt_snip}")
            print(f"  H_mean={r['H_mean']:.3f}  H_pre={r['H_pre']:.3f}  "
                  f"H_post={r['H_post']:.3f}"
                  + (f"  ratio={ratio:.2f}" if ratio else ""))
            print(f"  gate={r['gate_frac']*100:.1f}%  "
                  f"T1={r['t1']} T2={r['t2']} T3={r['t3']}  "
                  f"ac={r['ac_lag10']:.3f}  "
                  f"t2_gap={r['t2_gap_mean']:.3f}  t1_gap={r['t1_gap_mean']:.3f}")
            print()

if __name__ == '__main__':
    main()
