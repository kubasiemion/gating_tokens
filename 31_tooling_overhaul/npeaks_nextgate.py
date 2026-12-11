#!/usr/bin/env python3
"""
npeaks_nextgate.py — Test P11/P12/P13 pre-registered in gate_proto/README.md.

Within Type W gates (unclear, post≤2, dwell≥5, pre_fd≥2.0):
does approach_n_peaks predict the character of the next gate in the same response?

P11 (null):    n_peaks has no predictive power over next-gate outcomes.
P12 (persist): high n_peaks → next gate more likely also Type W.
P13 (depth):   high n_peaks → next gate has higher approach_peak_fd.
"""
import sys, json, collections, statistics
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lib31 import raw_signals, partition
from lib31_ext import gate_events_extended, gate_sequence
from gate_proto.proto_gate import PrototypeClassifier, THRESHOLD

CLASSIFIER_DIR = Path(__file__).parent.parent.parent
clf = PrototypeClassifier()

# Type W filter (operational definition)
MIN_DWELL  = 5
MIN_PRE_FD = 2.0
MAX_POST   = 2


def is_type_w(gate, result):
    return (result["d_min"] >= THRESHOLD
            and gate.get("post_committed", 0) <= MAX_POST
            and gate["dwell_before"] >= MIN_DWELL
            and gate["pre_fold_depth"] >= MIN_PRE_FD)


def iter_all_4o():
    for path in sorted(CLASSIFIER_DIR.glob("*.jsonl")):
        with open(path) as f:
            for i, raw_line in enumerate(f, 1):
                try:
                    entry = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                if entry.get("model") == "gpt-4o":
                    lps = entry.get("top_lps") or []
                    if lps:
                        yield lps
                elif isinstance(entry.get("responses"), dict):
                    r = entry["responses"].get("gpt-4o", {})
                    lps = r.get("top_logprobs") or r.get("top_lps") or []
                    if lps:
                        yield lps


# ── Collect pairs (W gate, next gate) ────────────────────────────────────────

# Each record: (w_n_peaks, w_ap_peak, w_dwell,
#               next_label, next_ap_peak, next_post, next_n_peaks, next_interval)
pairs = []

n_responses = 0
n_w_gates   = 0
n_no_next   = 0

for top_lps in iter_all_4o():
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

    # Classify all gates up front
    classified = [(g, clf.classify(g)) for g in gates]

    for i, (gate, result) in enumerate(classified):
        if not is_type_w(gate, result):
            continue
        n_w_gates += 1

        if i + 1 >= len(classified):
            n_no_next += 1
            continue

        next_gate, next_result = classified[i + 1]

        w_n_peaks  = int(gate.get("approach_n_peaks", 0))
        w_ap_peak  = float(gate.get("approach_peak_fd", gate.get("pre_fold_depth", 0.0)))
        w_dwell    = int(gate["dwell_before"])

        next_unclear = next_result["d_min"] >= THRESHOLD
        next_label   = "W" if (next_unclear
                               and next_gate.get("post_committed", 0) <= MAX_POST
                               and next_gate["dwell_before"] >= MIN_DWELL) else (
                        "unclear" if next_unclear else next_result["label"])
        next_ap      = float(next_gate.get("approach_peak_fd",
                                           next_gate.get("pre_fold_depth", 0.0)))
        next_post    = int(next_gate.get("post_committed", 0))
        next_npeaks  = int(next_gate.get("approach_n_peaks", 0))
        next_interval = int(next_gate["t"]) - int(gate["t"])

        pairs.append((w_n_peaks, w_ap_peak, w_dwell,
                      next_label, next_ap, next_post, next_npeaks, next_interval))


# ── Report ────────────────────────────────────────────────────────────────────

def stats_list(vals):
    if not vals:
        return "n=0"
    return (f"n={len(vals):3d}  med={statistics.median(vals):.2f}"
            f"  mean={statistics.mean(vals):.2f}")

def frac_w(records):
    if not records:
        return float("nan")
    return sum(1 for r in records if r[3] == "W") / len(records)

print(f"\n{'='*70}")
print(f"  n_peaks → next-gate character  (Type W gates)")
print(f"  {n_responses} responses  {n_w_gates} Type-W gates  {n_no_next} had no next gate")
print(f"  pairs collected: {len(pairs)}")
print(f"{'='*70}\n")

# Bin by n_peaks
bins = {k: [] for k in [0, 1, 2, 3, 4, "5+"]}
for rec in pairs:
    k = rec[0] if rec[0] <= 4 else "5+"
    bins[k].append(rec)

print("By n_peaks of Type W gate:\n")
print(f"  {'n_peaks':>7}  {'n_pairs':>7}  {'frac_next_W':>11}  "
      f"{'next_ap_peak (med)':>18}  {'next_post (med)':>15}  {'next_npeaks (med)':>17}")
print(f"  {'─'*7}  {'─'*7}  {'─'*11}  {'─'*18}  {'─'*15}  {'─'*17}")

for k in [0, 1, 2, 3, 4, "5+"]:
    recs = bins[k]
    if not recs:
        print(f"  {str(k):>7}  {'0':>7}")
        continue
    fw   = frac_w(recs)
    naps = [r[4] for r in recs]
    npos = [r[5] for r in recs]
    nnp  = [r[6] for r in recs]
    print(f"  {str(k):>7}  {len(recs):>7}  {fw:>10.1%}  "
          f"  {statistics.median(naps):>16.2f}  "
          f"  {statistics.median(npos):>13.1f}  "
          f"  {statistics.median(nnp):>15.1f}")

# Next-gate label breakdown by n_peaks
print(f"\nNext-gate label by n_peaks (row = n_peaks, col = next label):")
all_labels = sorted(set(r[3] for r in pairs))
header = f"  {'n_peaks':>7}  " + "  ".join(f"{l:>10}" for l in all_labels)
print(header)
print("  " + "─" * (len(header) - 2))
for k in [0, 1, 2, 3, 4, "5+"]:
    recs = bins[k]
    if not recs:
        continue
    counts = collections.Counter(r[3] for r in recs)
    row = f"  {str(k):>7}  "
    row += "  ".join(f"{counts.get(l, 0):>10}" for l in all_labels)
    row += f"   total={len(recs)}"
    print(row)

# P12: high (n_peaks>=3) vs low (n_peaks<=1) frac_next_W
high = [r for r in pairs if r[0] >= 3]
low  = [r for r in pairs if r[0] <= 1]
print(f"\nP12 check — frac next=W:")
print(f"  n_peaks >= 3: {frac_w(high):.1%}  (n={len(high)})")
print(f"  n_peaks <= 1: {frac_w(low):.1%}   (n={len(low)})")
if high and low:
    diff = frac_w(high) - frac_w(low)
    print(f"  difference: {diff:+.1%}  "
          f"({'P12 supported' if diff > 0.05 else 'P12 not supported'})")

# P13: next_ap_peak by n_peaks group
high_ap = [r[4] for r in high]
low_ap  = [r[4] for r in low]
print(f"\nP13 check — next gate approach_peak_fd:")
print(f"  n_peaks >= 3: med={statistics.median(high_ap):.2f}  mean={statistics.mean(high_ap):.2f}  (n={len(high_ap)})")
print(f"  n_peaks <= 1: med={statistics.median(low_ap):.2f}  mean={statistics.mean(low_ap):.2f}  (n={len(low_ap)})")
if high_ap and low_ap:
    diff = statistics.median(high_ap) - statistics.median(low_ap)
    print(f"  difference: {diff:+.2f}  "
          f"({'P13 supported' if diff > 0.3 else 'P13 not supported'})")

# Next-gate interval
print(f"\nNext-gate interval (tokens) by n_peaks:")
for k in [0, 1, 2, 3, 4, "5+"]:
    recs = bins[k]
    if not recs:
        continue
    ivals = [r[7] for r in recs]
    print(f"  n_peaks={str(k):>2}  {stats_list(ivals)}")

# Overall next-gate label distribution
print(f"\nOverall next-gate label distribution:")
all_counts = collections.Counter(r[3] for r in pairs)
for label, cnt in all_counts.most_common():
    print(f"  {label:>10}  {cnt:5d}  {cnt/len(pairs):.1%}")
