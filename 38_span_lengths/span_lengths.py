#!/usr/bin/env python3
"""
span_lengths.py — Experiment 38: span-length distributions at two scales.

Coarse spans: bounded by θ=0.50 gh-crossings (Exp 10 scale, min_run=15).
Micro spans:  bounded by lib32 gate peaks (H>0.5, prominence>0.3).

Both measured on classify_compare_log.jsonl (GPT-4o, labelled reasoning/bullshit).
No new API calls needed.

Usage (from 38_span_lengths/):
    python span_lengths.py
    python span_lengths.py --no-save
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).parent.parent / "31_tooling_overhaul"))
import lib32

LOG_FILE = Path(__file__).parent.parent.parent / "classify_compare_log.jsonl"
OUT_DIR  = Path(__file__).parent / "results"

THETA_CROSS  = 0.50    # coarse: gh crossing threshold (Exp 10)
SIGMA_H      = 4.0     # H smoothing (same as Exp 10)
SIGMA_GH     = 16.65   # gh smoothing: T_c/2 (same as Exp 10)
MIN_RUN      = 15      # coarse: minimum crossing run length (Exp 10)
MIN_TOKENS   = 80


# ── Coarse span detection (Exp 10 crossing logic) ─────────────────────────────

def token_H(top_k):
    lps = np.array(top_k, dtype=float)
    lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())


def coarse_spans(top_lps, theta=THETA_CROSS, min_run=MIN_RUN):
    """
    Compute gh(t) = smooth(smooth(H, σ=4), σ=16.65), detect crossings,
    return list of span lengths (consecutive runs on each side of theta).
    Each crossing ends one span and begins another.
    """
    H_raw = np.array([token_H(t) for t in top_lps])
    H_s   = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    gh    = gaussian_filter1d(H_s,   sigma=SIGMA_GH)
    T     = len(gh)

    # Committed = gh < theta, uncommitted = gh >= theta
    committed = (gh < theta).astype(int)

    # Find run-length encoded segments
    spans = []
    if T == 0:
        return spans, gh

    seg_start = 0
    seg_val   = committed[0]
    for t in range(1, T):
        if committed[t] != seg_val:
            length = t - seg_start
            spans.append({'start': seg_start, 'end': t,
                           'length': length,
                           'committed': bool(seg_val),
                           'gh_mean': float(gh[seg_start:t].mean())})
            seg_start = t
            seg_val   = committed[t]
    # last segment
    spans.append({'start': seg_start, 'end': T,
                  'length': T - seg_start,
                  'committed': bool(seg_val),
                  'gh_mean': float(gh[seg_start:T].mean())})

    # Apply min_run filter (same as Exp 10: suppress sub-carrier noise)
    # Keep only spans >= min_run tokens
    filtered = [s for s in spans if s['length'] >= min_run]

    return filtered, gh


# ── Micro span detection (lib32 detect_gates) ─────────────────────────────────

def micro_spans(top_lps):
    """
    Detect gate peaks with lib32.detect_gates (H>0.5, prominence>0.3).
    Micro spans = inter-gate intervals.
    """
    H_raw = np.array([token_H(t) for t in top_lps])
    margin_arr = np.array([
        (lps[0] - lps[1]) if len(lps) > 1 else 0.0
        for lps in top_lps
    ])
    # varentropy from top-5
    sig = lib32.raw_signals(top_lps)
    gates = lib32.detect_gates(H_raw, margin=margin_arr,
                                varentropy=sig['varentropy'])
    sp = lib32.span_stats(gates, len(H_raw))
    return gates, sp, H_raw


# ── Per-response analysis ──────────────────────────────────────────────────────

def analyse_response(record):
    resp    = record['responses'].get('gpt-4o', {})
    label   = resp.get('full_synth_label', '?')
    tlp     = resp.get('top_logprobs', [])
    n_tok   = len(tlp)

    if n_tok < MIN_TOKENS:
        return None

    # Coarse spans
    c_spans, gh = coarse_spans(tlp)
    c_lengths   = [s['length'] for s in c_spans]
    c_committed = [s['length'] for s in c_spans if s['committed']]
    c_uncommit  = [s['length'] for s in c_spans if not s['committed']]

    # Micro spans
    gates, micro_sp, H_raw = micro_spans(tlp)
    m_lengths = micro_sp.get('spans', [])

    return {
        'label':   label,
        'n_tokens': n_tok,
        # coarse
        'coarse_n_spans':    len(c_spans),
        'coarse_lengths':    c_lengths,
        'coarse_committed':  c_committed,
        'coarse_uncommit':   c_uncommit,
        # micro
        'micro_n_gates':     len(gates),
        'micro_lengths':     m_lengths,
        'micro_gate_density': micro_sp.get('gate_density', float('nan')),
        'micro_clock_frac':  micro_sp.get('token_clock_frac', float('nan')),
        'micro_long_frac':   micro_sp.get('long_span_frac', float('nan')),
        # gate quality
        'deadlock_frac': lib32.gate_summary(gates, n_tok).get('deadlock_frac', float('nan')),
        'decided_frac':  lib32.gate_summary(gates, n_tok).get('decided_frac',  float('nan')),
    }


# ── Aggregate statistics ───────────────────────────────────────────────────────

def pool_stats(lengths_list):
    """Aggregate per-token span length statistics across responses."""
    all_lengths = [l for ls in lengths_list for l in ls]
    if not all_lengths:
        return {}
    a = np.array(all_lengths, dtype=float)
    return {
        'n': len(a),
        'mean': float(a.mean()),
        'median': float(np.median(a)),
        'p25': float(np.percentile(a, 25)),
        'p75': float(np.percentile(a, 75)),
        'p95': float(np.percentile(a, 95)),
        'p99': float(np.percentile(a, 99)),
        'max': float(a.max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-save', action='store_true')
    args = parser.parse_args()

    if not LOG_FILE.exists():
        print(f"ERROR: {LOG_FILE} not found"); return

    records = []
    with open(LOG_FILE) as f:
        for line in f:
            records.append(json.loads(line))

    results = []
    for r in records:
        res = analyse_response(r)
        if res:
            results.append(res)

    print(f"Analysed {len(results)} responses "
          f"({sum(1 for r in results if r['label']=='reasoning')} reasoning, "
          f"{sum(1 for r in results if r['label']=='bullshit')} bullshit)")

    # Split by label
    reasoning = [r for r in results if r['label'] == 'reasoning']
    bullshit  = [r for r in results if r['label'] == 'bullshit']

    # ── Coarse span statistics ─────────────────────────────────────────────────

    print(f"\n{'='*65}")
    print("COARSE SPANS (θ=0.50 gh-crossings, min_run=15)")

    for label, grp in [('reasoning', reasoning), ('bullshit', bullshit)]:
        all_spans      = [r['coarse_lengths']   for r in grp]
        committed_spans = [r['coarse_committed'] for r in grp]
        uncommit_spans  = [r['coarse_uncommit']  for r in grp]

        st  = pool_stats(all_spans)
        stc = pool_stats(committed_spans)
        stu = pool_stats(uncommit_spans)

        n_spans_per = np.mean([len(r['coarse_lengths']) for r in grp])
        print(f"\n  {label.upper()}  (n={len(grp)} responses)")
        print(f"    spans/response:  mean={n_spans_per:.1f}")
        print(f"    ALL spans:       n={st.get('n',0):5d}  "
              f"median={st.get('median',float('nan')):7.1f}  "
              f"p95={st.get('p95',float('nan')):7.1f}  "
              f"max={st.get('max',float('nan')):7.1f}")
        print(f"    committed spans: n={stc.get('n',0):5d}  "
              f"median={stc.get('median',float('nan')):7.1f}  "
              f"p95={stc.get('p95',float('nan')):7.1f}")
        print(f"    uncommit spans:  n={stu.get('n',0):5d}  "
              f"median={stu.get('median',float('nan')):7.1f}  "
              f"p95={stu.get('p95',float('nan')):7.1f}")

    # MW tests on all coarse spans
    r_coarse = [l for r in reasoning for l in r['coarse_lengths']]
    b_coarse = [l for r in bullshit  for l in r['coarse_lengths']]
    _, p_coarse = stats.mannwhitneyu(r_coarse, b_coarse, alternative='greater')
    print(f"\n  P38_1: reasoning coarse median > bullshit coarse median")
    print(f"    reasoning={np.median(r_coarse):.1f}  bullshit={np.median(b_coarse):.1f}"
          f"  MW p={p_coarse:.4f}  "
          f"{'CONFIRMED' if p_coarse < 0.05 else 'NOT CONFIRMED'}")

    r_p95 = np.percentile(r_coarse, 95) if r_coarse else float('nan')
    b_p95 = np.percentile(b_coarse, 95) if b_coarse else float('nan')
    ratio_c = r_p95 / b_p95 if b_p95 > 0 else float('nan')
    print(f"  P38_2: reasoning p95 > 2× bullshit p95")
    print(f"    reasoning p95={r_p95:.1f}  bullshit p95={b_p95:.1f}"
          f"  ratio={ratio_c:.2f}  "
          f"{'CONFIRMED' if ratio_c > 2 else 'NOT CONFIRMED'}")

    # ── Micro span statistics ──────────────────────────────────────────────────

    print(f"\n{'='*65}")
    print("MICRO SPANS (lib32 gate peaks, H>0.5 prom>0.3)")

    for label, grp in [('reasoning', reasoning), ('bullshit', bullshit)]:
        all_micro = [r['micro_lengths'] for r in grp]
        st = pool_stats(all_micro)
        density = np.mean([r['micro_gate_density'] for r in grp])
        clock   = np.mean([r['micro_clock_frac']   for r in grp
                           if np.isfinite(r['micro_clock_frac'])])
        deadlock = np.mean([r['deadlock_frac'] for r in grp
                            if np.isfinite(r['deadlock_frac'])])
        decided  = np.mean([r['decided_frac']  for r in grp
                            if np.isfinite(r['decided_frac'])])
        print(f"\n  {label.upper()}  (n={len(grp)} responses)")
        print(f"    gate density:    {density:.2f} gates/100tok")
        print(f"    micro spans:     n={st.get('n',0):5d}  "
              f"median={st.get('median',float('nan')):6.1f}  "
              f"p95={st.get('p95',float('nan')):6.1f}  "
              f"max={st.get('max',float('nan')):6.1f}")
        print(f"    clock frac (≤5): {clock:.3f}  "
              f"long frac (≥20): {np.mean([r['micro_long_frac'] for r in grp if np.isfinite(r['micro_long_frac'])]):.3f}")
        print(f"    deadlock_frac:   {deadlock:.3f}  decided_frac: {decided:.3f}")

    r_micro = [l for r in reasoning for l in r['micro_lengths']]
    b_micro = [l for r in bullshit  for l in r['micro_lengths']]
    _, p_micro = stats.mannwhitneyu(r_micro, b_micro, alternative='greater')
    print(f"\n  P38_3: reasoning micro median > bullshit micro median")
    print(f"    reasoning={np.median(r_micro):.1f}  bullshit={np.median(b_micro):.1f}"
          f"  MW p={p_micro:.4f}  "
          f"{'CONFIRMED' if p_micro < 0.05 else 'NOT CONFIRMED'}")

    r_m95 = np.percentile(r_micro, 95) if r_micro else float('nan')
    b_m95 = np.percentile(b_micro, 95) if b_micro else float('nan')
    _, p_micro_p95 = stats.mannwhitneyu(
        [l for r in reasoning for l in r['micro_lengths'] if l >= np.percentile(r_micro, 75)],
        [l for r in bullshit  for l in r['micro_lengths'] if l >= np.percentile(b_micro, 75)],
        alternative='greater') if r_micro and b_micro else (None, float('nan'))
    print(f"  P38_4: reasoning micro p95 > bullshit micro p95")
    print(f"    reasoning p95={r_m95:.1f}  bullshit p95={b_m95:.1f}  "
          f"{'CONFIRMED' if r_m95 > b_m95 else 'NOT CONFIRMED'}")

    # ── P38_5: both scales agree ───────────────────────────────────────────────

    coarse_direction = np.median(r_coarse) > np.median(b_coarse)
    micro_direction  = np.median(r_micro)  > np.median(b_micro)
    print(f"\n  P38_5: both scales agree (reasoning > bullshit)")
    print(f"    coarse: {'reasoning > bullshit' if coarse_direction else 'reasoning ≤ bullshit'}")
    print(f"    micro:  {'reasoning > bullshit' if micro_direction  else 'reasoning ≤ bullshit'}")
    print(f"    {'CONFIRMED' if coarse_direction and micro_direction else 'NOT CONFIRMED'}")

    # ── Gap distribution at micro scale ───────────────────────────────────────

    print(f"\n{'='*65}")
    print("MICRO SPAN GAP DISTRIBUTION (gap = tokens between consecutive gates)")
    from collections import Counter
    for label, grp in [('reasoning', reasoning), ('bullshit', bullshit)]:
        all_gaps = [l for r in grp for l in r['micro_lengths']]
        ctr = Counter(min(g, 20) for g in all_gaps)
        total = sum(ctr.values())
        print(f"\n  {label.upper()}:")
        for g in range(2, 16):
            n_g = ctr.get(g, 0)
            bar = '█' * min(40, int(n_g / max(total, 1) * 400))
            print(f"    gap={g:2d}: {n_g:5d} ({100*n_g/max(total,1):4.1f}%)  {bar}")
        print(f"    gap≥16: {sum(ctr.get(g,0) for g in range(16,21)):5d}")

    # ── Save ──────────────────────────────────────────────────────────────────

    summary = {
        'n_responses': len(results),
        'coarse': {
            'reasoning': pool_stats([r['coarse_lengths'] for r in reasoning]),
            'bullshit':  pool_stats([r['coarse_lengths'] for r in bullshit]),
            'mw_p': float(p_coarse),
            'p95_ratio': float(ratio_c),
        },
        'micro': {
            'reasoning': pool_stats([r['micro_lengths'] for r in reasoning]),
            'bullshit':  pool_stats([r['micro_lengths'] for r in bullshit]),
            'mw_p': float(p_micro),
        },
    }

    if not args.no_save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / "span_lengths.json"
        with open(out, 'w') as f:
            json.dump({'summary': summary, 'per_response': results}, f, indent=2)
        print(f"\nSaved → {out}")


if __name__ == '__main__':
    main()
