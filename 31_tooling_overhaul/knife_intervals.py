#!/usr/bin/env python3
"""
knife_intervals.py — Methodological knife: are C0/C1 unclear gates
fragments of a single long approach detected as multiple gate events?

Signal: if the gate detector is firing on oscillation troughs of an
unresolved approach, unclear gates in the same response should cluster
at short rhythmic inter-gate intervals. Typed gates should not.

Tests:
  1. Inter-gate interval distributions: unclear→unclear vs typed→typed
  2. Rhythmicity: std/mean (CV) of unclear→unclear intervals per response
  3. Short-range clustering: fraction of unclear gates with another unclear
     gate within 5, 10, 20 tokens in the same response
  4. Interval histogram printed to console

Usage: python knife_intervals.py [--verbose]
"""
import sys, json, collections, statistics
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lib31 import raw_signals, partition
from lib31_ext import gate_events_extended, gate_sequence
from gate_proto.proto_gate import PrototypeClassifier, THRESHOLD

VERBOSE = "--verbose" in sys.argv

CLASSIFIER_DIR = Path(__file__).parent.parent.parent

clf = PrototypeClassifier()


# ── Loaders (copied from scan_proto.py) ───────────────────────────────────────

def iter_all_4o():
    for path in sorted(CLASSIFIER_DIR.glob("*.jsonl")):
        with open(path) as f:
            for i, raw in enumerate(f, 1):
                try:
                    entry = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if entry.get("model") == "gpt-4o":
                    lps = entry.get("top_lps") or []
                    if lps:
                        yield path, i, entry.get("prompt", ""), lps
                elif isinstance(entry.get("responses"), dict):
                    r = entry["responses"].get("gpt-4o", {})
                    lps = r.get("top_logprobs") or r.get("top_lps") or []
                    if lps:
                        yield path, i, entry.get("prompt", ""), lps


# ── Gate classification ────────────────────────────────────────────────────────

def is_unclear(gate):
    result = clf.classify(gate)
    return result["d_min"] >= THRESHOLD, result["d_min"], result["nearest"][0]


# ── Interval analysis ──────────────────────────────────────────────────────────

# For each pair (prev_unclear, curr_unclear) record:
#   interval, both types (True=unclear, False=typed)
intervals_uu = []   # unclear → unclear
intervals_ut = []   # unclear → typed
intervals_tu = []   # typed   → unclear
intervals_tt = []   # typed   → typed

# Per-response unclear gate positions (for rhythmicity check)
per_response_unclear_positions = []

# Short-range clustering counts
SHORT_WINDOWS = [5, 10, 20]
unclear_with_neighbor = {w: 0 for w in SHORT_WINDOWS}
unclear_total = 0

n_responses = 0
n_gates_total = 0

for path, line_num, prompt, top_lps in iter_all_4o():
    if len(top_lps) < 10:
        continue

    sig = raw_signals(top_lps)
    h, mg, tl = sig["h"], sig["margin"], sig["tail"]
    bp = partition(h)
    if bp.n_bands < 2:
        continue

    gates = gate_sequence(gate_events_extended(h, mg, bp.labels, tl, fd=sig["fold_depth"]))
    if not gates:
        continue

    n_responses += 1
    n_gates_total += len(gates)

    # Classify all gates in this response
    gate_info = []
    for g in gates:
        unclear, dmin, nearest = is_unclear(g)
        gate_info.append((g["t"], unclear, dmin, nearest))

    # Collect unclear positions for this response
    unclear_pos = [t for t, unclear, _, _ in gate_info if unclear]
    if len(unclear_pos) >= 2:
        per_response_unclear_positions.append(unclear_pos)

    # Short-range neighbor check
    unclear_total += len(unclear_pos)
    unclear_set = set(unclear_pos)
    for t in unclear_pos:
        for w in SHORT_WINDOWS:
            neighbors = [tp for tp in unclear_set if tp != t and abs(tp - t) <= w]
            if neighbors:
                unclear_with_neighbor[w] += 1
                break  # count gate once per window

    # Inter-gate intervals
    for i in range(1, len(gate_info)):
        t_prev, unc_prev, _, _ = gate_info[i - 1]
        t_curr, unc_curr, _, _ = gate_info[i]
        interval = t_curr - t_prev
        if interval <= 0:
            continue
        if unc_prev and unc_curr:
            intervals_uu.append(interval)
        elif unc_prev and not unc_curr:
            intervals_ut.append(interval)
        elif not unc_prev and unc_curr:
            intervals_tu.append(interval)
        else:
            intervals_tt.append(interval)


# ── Report ─────────────────────────────────────────────────────────────────────

def stats(vals):
    if not vals:
        return "  (no data)"
    a = sorted(vals)
    mean = statistics.mean(a)
    med  = statistics.median(a)
    sd   = statistics.stdev(a) if len(a) > 1 else 0.0
    cv   = sd / mean if mean > 0 else 0.0
    p10  = a[max(0, len(a) // 10)]
    p90  = a[min(len(a) - 1, 9 * len(a) // 10)]
    return (f"  n={len(a):5d}  mean={mean:6.1f}  med={med:5.1f}  sd={sd:5.1f}"
            f"  CV={cv:.2f}  p10={p10:5.1f}  p90={p90:5.1f}")


print(f"\n{'='*70}")
print(f"  Knife: inter-gate interval analysis")
print(f"  {n_responses} responses  {n_gates_total} gates  unclear_total={unclear_total}")
print(f"{'='*70}\n")

print("Inter-gate intervals by transition type:")
print(f"  unclear→unclear (uu): {stats(intervals_uu)}")
print(f"  unclear→typed   (ut): {stats(intervals_ut)}")
print(f"  typed  →unclear (tu): {stats(intervals_tu)}")
print(f"  typed  →typed   (tt): {stats(intervals_tt)}")

print("\nShort-range unclear clustering:")
for w in SHORT_WINDOWS:
    frac = unclear_with_neighbor[w] / max(1, unclear_total)
    print(f"  unclear gates with another unclear gate within {w:2d} tokens: "
          f"{unclear_with_neighbor[w]}/{unclear_total} = {frac:.1%}")

# Rhythmicity per response (CV of unclear intervals within same response)
cv_vals = []
for positions in per_response_unclear_positions:
    sorted_pos = sorted(positions)
    ivals = [sorted_pos[i+1] - sorted_pos[i] for i in range(len(sorted_pos)-1)]
    if len(ivals) >= 2:
        mean_i = statistics.mean(ivals)
        sd_i   = statistics.stdev(ivals)
        cv_vals.append(sd_i / mean_i if mean_i > 0 else 0.0)

if cv_vals:
    print(f"\nRhythmicity (CV of unclear→unclear intervals per response):")
    print(f"  responses with ≥2 unclear gates: {len(per_response_unclear_positions)}")
    print(f"  responses with ≥2 unclear intervals for CV: {len(cv_vals)}")
    print(f"  median CV={statistics.median(cv_vals):.2f}  mean CV={statistics.mean(cv_vals):.2f}")
    print(f"  (CV≈0 = perfectly rhythmic; CV≈1 = as variable as a Poisson process)")

# Histogram of uu intervals
if intervals_uu:
    print(f"\nHistogram of unclear→unclear intervals (tokens):")
    bins = [0, 5, 10, 15, 20, 30, 50, 100, 200, 9999]
    labels = ["1-5", "6-10", "11-15", "16-20", "21-30", "31-50", "51-100", "101-200", "201+"]
    counts = [0] * len(labels)
    for v in intervals_uu:
        for j, b in enumerate(bins[:-1]):
            if bins[j] < v <= bins[j+1]:
                counts[j] += 1
                break
    total = len(intervals_uu)
    for lbl, cnt in zip(labels, counts):
        bar = "█" * (cnt * 40 // max(1, total))
        print(f"  {lbl:>8}  {cnt:5d}  {bar}")

if VERBOSE and intervals_uu:
    print(f"\nSmallest 20 uu intervals: {sorted(intervals_uu)[:20]}")
    print(f"Largest  20 uu intervals: {sorted(intervals_uu)[-20:]}")
