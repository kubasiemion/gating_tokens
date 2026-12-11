#!/usr/bin/env python3
"""
burst_order.py — Experiment 40: burst order × carry depth × model size.

Tests the gate-doubling conjecture: deep carries (depth-3/4) should produce
gate bursts (order ≥ 2) while solved carries (depth-1/2) produce no gate.
Smaller models should show higher or equal burst orders vs larger models.

Data: Exp 36 teacher-forced H traces (tf_seq*.json). No GPU needed.
Instrument: lib32 detect_gates + detect_bursts.

Mechanism (discovered from H trace inspection before pre-registration):
  The template "...Incrementing to N+1.\\nState is N+1..." contains the
  new number TWICE. Both evaluations are high-entropy when the carry
  automaton is absent/partial — producing a doublet:
    Gate 1: surprisal at N+1 in "Incrementing to N+1"
    Gap:    5 tokens  (".", "\\n", "State", " is")
    Gate 2: surprisal at N+1 in "State is N+1"
  When the carry is solved (depth-1/2 or 160M depth-3), H at both positions
  is near-zero → no gates detected.

Pre-registered predictions:
  P40_1: depth-1/2 at 70M → no gate (H_first < THETA_GATE; solved carry)
  P40_2: depth-3 at 14M/31M/70M → burst order=2, is_valid=True, gap≤CLOCK_WINDOW
          (two high-H evaluations of the same unresolved number)
  P40_3: depth-3 at 160M → burst order=1 (second evaluation falls below threshold;
          160M partially resolves the carry — rank-2, margin=-0.500 from Exp 36)
  P40_4: intra-burst gap ≤ CLOCK_WINDOW (6 tokens) at valid doublings
          (gap=5 predicted from template structure)
  P40_5: depth-4 burst order ≥ depth-3 order at same model
          (larger number → more uncertain evaluations)

Usage (from 40_burst_order/):
    python3 burst_order.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).parent.parent / "31_tooling_overhaul"))
from lib32 import detect_gates, detect_bursts, THETA_GATE, THETA_PROM, BURST_WINDOW, CLOCK_WINDOW

DATA_DIR = Path(__file__).parent.parent / "36_carry_tree" / "results"
OUT_DIR  = Path(__file__).parent / "results"

PRE_WIN  = 15   # tokens before carry peak to include in window
POST_WIN = 20   # tokens after carry peak to include in window


# ── Position finding ──────────────────────────────────────────────────────────

def find_carry_pos(H: np.ndarray, h_first: float) -> int:
    """
    Locate the structural carry peak in the H trace.

    The sequence-start tokens (positions 0–20) have very high H because
    the model has almost no context, so we skip the first 40% of the trace.
    Then we find the peak in the remaining trace closest in value to h_first.

    For all seqB/seqC files, the structural carry is the dominant peak in the
    latter half of the trace and h_first is distinctive (≥1.24 nats vs background
    of ~0.005 for non-carry tokens and ~0.1 for minor depth-1 carries).
    """
    n = len(H)
    skip = max(20, int(n * 0.4))
    H_sub = H[skip:]
    peaks, _ = find_peaks(H_sub, height=0.2, prominence=0.1)
    if len(peaks) == 0:
        return skip + int(np.argmax(H_sub))
    best = peaks[np.argmin(np.abs(H_sub[peaks] - h_first))]
    pos = best + skip
    # Sanity check: peak value should be close to h_first
    if abs(H[pos] - h_first) > 1.0:
        print(f"  WARNING: peak mismatch — found H={H[pos]:.3f} at pos={pos}, "
              f"expected h_first={h_first:.3f}")
    return pos


# ── Window analysis ───────────────────────────────────────────────────────────

def analyse_window(H_full: np.ndarray, carry_pos: int) -> dict:
    """
    Run detect_gates + detect_bursts on a window around the structural carry.

    Returns a dict with burst order, validity, gap sizes, and gate details.
    No margin/varentropy data available from teacher-forced H traces, so gate
    quality classification is 'unknown' — burst structure only.
    """
    n = len(H_full)
    win_start = max(0, carry_pos - PRE_WIN)
    win_end   = min(n, carry_pos + POST_WIN)
    h_win = H_full[win_start:win_end]
    carry_local = carry_pos - win_start

    gates = detect_gates(h_win, margin=None, varentropy=None,
                         theta_gate=THETA_GATE, theta_prom=THETA_PROM)
    n_gates = len(gates)
    bursts = detect_bursts(gates, h_win)
    valid_bursts = [b for b in bursts if b.is_valid]

    gate_offsets = [g.t - carry_local for g in gates]
    gate_H_peaks = [round(g.H_peak, 4) for g in gates]

    if n_gates == 0:
        return dict(n_gates=0, burst_order=0, status='no_gate',
                    is_valid=None, is_clock_spaced=None,
                    gaps=[], trough_H=[], gate_offsets=[], gate_H_peaks=[],
                    n_valid_bursts=0, n_total_bursts=0)

    if not valid_bursts:
        # Gates present but no valid burst (ragged or singleton)
        if n_gates == 1:
            status = 'single_gate'
        else:
            status = 'ragged_burst'
        return dict(n_gates=n_gates, burst_order=1, status=status,
                    is_valid=False, is_clock_spaced=None,
                    gaps=[b.gaps for b in bursts][0] if bursts else [],
                    trough_H=[round(h, 4) for h in bursts[0].trough_H] if bursts else [],
                    gate_offsets=gate_offsets, gate_H_peaks=gate_H_peaks,
                    n_valid_bursts=0, n_total_bursts=len(bursts))

    # Pick the valid burst with highest order (most gates)
    best = max(valid_bursts, key=lambda b: b.order)
    return dict(
        n_gates=n_gates,
        burst_order=best.order,
        status='burst',
        is_valid=True,
        is_clock_spaced=best.is_clock_spaced,
        gaps=best.gaps,
        trough_H=[round(h, 4) for h in best.trough_H],
        gate_offsets=gate_offsets,
        gate_H_peaks=gate_H_peaks,
        n_valid_bursts=len(valid_bursts),
        n_total_bursts=len(bursts),
    )


# ── File parsing ──────────────────────────────────────────────────────────────

def parse_model(fname: str) -> str:
    """Extract model tag; files without explicit tag are the legacy 70M run."""
    stem = Path(fname).stem
    for part in stem.split('_'):
        if part.startswith('pythia'):
            return part
    return 'pythia-70m'


def parse_seq(fname: str) -> str:
    stem = Path(fname).stem
    for part in stem.split('_'):
        if part.startswith('seq') or part.startswith('hex'):
            return part
    return 'unknown'


MODEL_ORDER = ['pythia-14m', 'pythia-31m', 'pythia-70m', 'pythia-160m']


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    tf_files = sorted(DATA_DIR.glob('tf_seq*.json'))
    if not tf_files:
        print(f"ERROR: no tf_seq*.json files found in {DATA_DIR}")
        return

    print(f"Processing {len(tf_files)} teacher-forced H trace files\n")

    records = []

    for fpath in tf_files:
        model = parse_model(fpath.name)
        seq   = parse_seq(fpath.name)

        with open(fpath) as f:
            tf = json.load(f)

        H = np.array(tf['H'], dtype=float)
        structural = [c for c in tf['carry_details'] if c['type'] == 'structural']

        for carry in structural:
            depth   = carry['depth']
            h_first = carry['H_first']
            n_val   = carry['n']

            if h_first < THETA_GATE:
                rec = dict(
                    model=model, seq=seq, n=n_val, depth=depth, H_first=h_first,
                    n_gates=0, burst_order=0, status='below_threshold',
                    is_valid=None, is_clock_spaced=None,
                    gaps=[], trough_H=[], gate_offsets=[], gate_H_peaks=[],
                    n_valid_bursts=0, n_total_bursts=0,
                )
            else:
                carry_pos = find_carry_pos(H, h_first)
                analysis  = analyse_window(H, carry_pos)
                rec = dict(model=model, seq=seq, n=n_val, depth=depth,
                           H_first=h_first, **analysis)

            records.append(rec)

    # ── Print per-record detail ───────────────────────────────────────────────

    print(f"{'model':14s}  {'seq':6s}  {'n':>6s}  d  {'H_first':>8s}  "
          f"{'gates':>5s}  {'order':>5s}  {'valid':>5s}  {'gaps':>12s}  {'clock':>5s}")
    print('-' * 88)
    for r in sorted(records, key=lambda x: (x['depth'], MODEL_ORDER.index(x['model'])
                                             if x['model'] in MODEL_ORDER else 99)):
        valid_s = str(r['is_valid']) if r['is_valid'] is not None else '—'
        clock_s = str(r['is_clock_spaced']) if r['is_clock_spaced'] is not None else '—'
        gaps_s  = str(r['gaps']) if r['gaps'] else '—'
        print(f"{r['model']:14s}  {r['seq']:6s}  {r['n']:>6d}  {r['depth']}  "
              f"{r['H_first']:>8.3f}  {r['n_gates']:>5d}  {r['burst_order']:>5d}  "
              f"{valid_s:>5s}  {gaps_s:>12s}  {clock_s:>5s}")
        if r['gate_offsets']:
            print(f"  offsets={r['gate_offsets']}  H_peaks={r['gate_H_peaks']}")
        if r['trough_H']:
            print(f"  trough_H={r['trough_H']}")

    # ── Summary table ─────────────────────────────────────────────────────────

    print(f"\n{'='*70}")
    print("BURST ORDER TABLE  (model × carry depth)")
    print(f"\n{'model':14s}  {'depth':>5s}  {'H_first':>8s}  {'order':>5s}  "
          f"{'valid':>5s}  {'gaps':>12s}  {'clock':>5s}  status")
    print('-' * 75)
    for model in MODEL_ORDER:
        for depth in [1, 2, 3, 4]:
            recs = [r for r in records if r['model'] == model and r['depth'] == depth]
            for r in recs:
                valid_s = str(r['is_valid']) if r['is_valid'] is not None else '—'
                clock_s = str(r['is_clock_spaced']) if r['is_clock_spaced'] is not None else '—'
                gaps_s  = str(r['gaps']) if r['gaps'] else '—'
                print(f"{model:14s}  {depth:>5d}  {r['H_first']:>8.3f}  "
                      f"{r['burst_order']:>5d}  {valid_s:>5s}  {gaps_s:>12s}  "
                      f"{clock_s:>5s}  {r['status']}")

    # ── P40 verdicts ──────────────────────────────────────────────────────────

    print(f"\n{'='*70}")
    print("PREDICTION VERDICTS")

    def get(model, depth):
        recs = [r for r in records if r['model'] == model and r['depth'] == depth]
        return recs[0] if recs else None

    # P40_1: depth-1/2 at 70M → no gate
    r1 = get('pythia-70m', 1)
    r2 = get('pythia-70m', 2)
    conf_1 = all(r is None or r['status'] == 'below_threshold' for r in [r1, r2])
    print(f"\nP40_1: depth-1/2 at 70M → no gate (below_threshold)")
    for lbl, r in [('depth-1', r1), ('depth-2', r2)]:
        if r:
            print(f"  {lbl}: H_first={r['H_first']:.4f}  status={r['status']}")
        else:
            print(f"  {lbl}: no data")
    print(f"  {'CONFIRMED' if conf_1 else 'NOT CONFIRMED'}")

    # P40_2: depth-3 at 14M/31M/70M → burst order=2, is_valid=True
    conf_2 = True
    print(f"\nP40_2: depth-3 at 14M/31M/70M → order=2, is_valid=True")
    for m in ['pythia-14m', 'pythia-31m', 'pythia-70m']:
        r = get(m, 3)
        if r:
            ok = r['burst_order'] == 2 and r['is_valid']
            conf_2 = conf_2 and ok
            print(f"  {m}: order={r['burst_order']}  valid={r['is_valid']}  "
                  f"gaps={r['gaps']}  {'✓' if ok else '✗'}")
        else:
            print(f"  {m}: no data")
            conf_2 = False
    print(f"  {'CONFIRMED' if conf_2 else 'NOT CONFIRMED'}")

    # P40_3: depth-3 at 160M → burst order=1 (partially solved)
    r3_160 = get('pythia-160m', 3)
    conf_3 = r3_160 is not None and r3_160['burst_order'] == 1
    print(f"\nP40_3: depth-3 at 160M → order=1 (second gate below threshold)")
    if r3_160:
        print(f"  160M: order={r3_160['burst_order']}  valid={r3_160['is_valid']}  "
              f"gaps={r3_160['gaps']}  status={r3_160['status']}")
        print(f"  (160M rank-2 at depth-3 from Exp 36 — partial carry automaton)")
    print(f"  {'CONFIRMED' if conf_3 else 'NOT CONFIRMED'}")

    # P40_4: gaps ≤ CLOCK_WINDOW at valid bursts
    all_valid_gaps = [g for r in records if r['is_valid'] for g in r['gaps']]
    clock_gaps     = [g for g in all_valid_gaps if g <= CLOCK_WINDOW]
    conf_4 = bool(clock_gaps)
    print(f"\nP40_4: intra-burst gaps ≤ CLOCK_WINDOW={CLOCK_WINDOW} at valid bursts")
    if all_valid_gaps:
        print(f"  all valid gaps: {sorted(all_valid_gaps)}")
        print(f"  clock-spaced (≤{CLOCK_WINDOW}): {clock_gaps}  "
              f"frac={len(clock_gaps)/len(all_valid_gaps):.2f}")
    else:
        print("  no valid bursts found")
    print(f"  {'CONFIRMED' if conf_4 else 'NOT CONFIRMED'}")

    # P40_5: depth-4 order ≥ depth-3 order
    print(f"\nP40_5: depth-4 burst order ≥ depth-3 at same model")
    conf_5 = True
    for m in ['pythia-70m', 'pythia-160m']:
        r3 = get(m, 3)
        r4 = get(m, 4)
        if r3 and r4:
            ok = r4['burst_order'] >= r3['burst_order']
            conf_5 = conf_5 and ok
            print(f"  {m}: depth-3 order={r3['burst_order']}  "
                  f"depth-4 order={r4['burst_order']}  {'✓' if ok else '✗'}")
        else:
            print(f"  {m}: depth-3={'no data' if not r3 else r3['burst_order']}  "
                  f"depth-4={'no data' if not r4 else r4['burst_order']}")
    print(f"  {'CONFIRMED' if conf_5 else 'NOT CONFIRMED'}")

    # ── Save ──────────────────────────────────────────────────────────────────

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "burst_order.json"

    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj

    with open(out, 'w') as f:
        json.dump(clean({'records': records,
                         'meta': {'THETA_GATE': THETA_GATE, 'THETA_PROM': THETA_PROM,
                                  'BURST_WINDOW': BURST_WINDOW, 'CLOCK_WINDOW': CLOCK_WINDOW,
                                  'PRE_WIN': PRE_WIN, 'POST_WIN': POST_WIN}}),
                  f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == '__main__':
    main()
