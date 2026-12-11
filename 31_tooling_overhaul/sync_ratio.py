#!/usr/bin/env python3
"""
sync_ratio.py — Test P8/P9/P10 pre-registered in gate_proto/README.md.

sync_ratio = post_committed / (approach_peak_fd + 1e-6)

P8: typed median sync_ratio > 0.5; unclear median < 0.1
P9: within typed gates, sync_ratio correlates with arc order (Type7 highest, Type3b≈0)
P10: sync_ratio as replacement for post + ap_peak reduces unclear rate in Run 3

This script runs P8 and P9. P10 requires a Run 3 (separate step).
"""
import sys, json, collections, statistics
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lib31 import raw_signals, partition
from lib31_ext import gate_events_extended, gate_sequence
from gate_proto.proto_gate import PrototypeClassifier, THRESHOLD, AMBIGUITY_RATIO

CLASSIFIER_DIR = Path(__file__).parent.parent.parent
clf = PrototypeClassifier()

MIN_DWELL    = 3
MIN_PRE_FD   = 2.0


def sync_ratio(gate):
    ap = gate.get("approach_peak_fd", gate.get("pre_fold_depth", 0.0)) or 0.0
    post = gate.get("post_committed", 0) or 0
    return post / (ap + 1e-6)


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
                        yield path, i, lps
                elif isinstance(entry.get("responses"), dict):
                    r = entry["responses"].get("gpt-4o", {})
                    lps = r.get("top_logprobs") or r.get("top_lps") or []
                    if lps:
                        yield path, i, lps


# ── Collect ────────────────────────────────────────────────────────────────────

# per-type: list of (sync_ratio, post, ap_peak, dmin)
by_type   = collections.defaultdict(list)
unclear   = []   # (sync_ratio, post, ap_peak, dmin, nearest)

n_responses = 0
n_gates_total = 0
n_filtered = 0

for path, line_num, top_lps in iter_all_4o():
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

    for gate in gates:
        n_gates_total += 1
        if gate["dwell_before"] < MIN_DWELL or gate["pre_fold_depth"] < MIN_PRE_FD:
            n_filtered += 1
            continue

        result = clf.classify(gate)
        sr = sync_ratio(gate)
        post = gate.get("post_committed", 0) or 0
        ap   = gate.get("approach_peak_fd", gate.get("pre_fold_depth", 0.0)) or 0.0
        dmin = result["d_min"]
        near = result["nearest"][0]

        if result["d_min"] < THRESHOLD:
            by_type[result["label"]].append((sr, post, ap, dmin))
        else:
            unclear.append((sr, post, ap, dmin, near))


# ── Report ─────────────────────────────────────────────────────────────────────

def pct(vals, p):
    a = sorted(vals)
    idx = int(len(a) * p / 100)
    return a[min(idx, len(a)-1)]

def row(label, vals):
    if not vals:
        return f"  {label:<12}  n=    0  (no data)"
    srs = sorted(vals)
    med = statistics.median(srs)
    mn  = statistics.mean(srs)
    p10 = pct(srs, 10)
    p90 = pct(srs, 90)
    frac_zero = sum(1 for v in srs if v < 0.05) / len(srs)
    return (f"  {label:<12}  n={len(srs):5d}"
            f"  med={med:.3f}  mean={mn:.3f}"
            f"  p10={p10:.3f}  p90={p90:.3f}"
            f"  frac<0.05={frac_zero:.1%}")

print(f"\n{'='*72}")
print(f"  sync_ratio analysis")
print(f"  {n_responses} responses  {n_gates_total} total gates"
      f"  {n_filtered} filtered (dwell<{MIN_DWELL} or pre_fd<{MIN_PRE_FD})")
print(f"{'='*72}\n")

# Typed gates by type
print("sync_ratio by type  (post_committed / approach_peak_fd):")
typed_all = []
type_order = ["Type7", "Type1", "Type6", "Type2", "Type4", "Type3", "Type3b"]
for t in type_order:
    vals = [sr for sr, *_ in by_type[t]]
    typed_all.extend(vals)
    print(row(t, vals))

# Any types not in order
for t in sorted(by_type):
    if t not in type_order:
        vals = [sr for sr, *_ in by_type[t]]
        typed_all.extend(vals)
        print(row(t, vals))

print()
print(row("TYPED (all)", typed_all))
print(row("UNCLEAR",    [sr for sr, *_ in unclear]))

# P8 verdict
typed_med   = statistics.median(typed_all) if typed_all else 0
unclear_med = statistics.median([sr for sr, *_ in unclear]) if unclear else 0
print(f"\nP8 check: typed median={typed_med:.3f}  unclear median={unclear_med:.3f}")
p8 = typed_med > 0.5 and unclear_med < 0.1
print(f"P8 {'CONFIRMED' if p8 else 'FALSIFIED'}"
      f"  (predicted: typed>0.5, unclear<0.1)")

# P9: within typed, sync_ratio correlates with arc order (Type7 highest, Type3b≈0)
print(f"\nP9 check: per-type median sync_ratio ranking:")
type_meds = {}
for t in type_order:
    vals = [sr for sr, *_ in by_type[t]]
    if vals:
        type_meds[t] = statistics.median(vals)
        print(f"  {t:<8}  med_sr={type_meds[t]:.3f}")
# Type7 should be highest; Type3b should be near 0
t7  = type_meds.get("Type7", 0)
t3b = type_meds.get("Type3b", 1)
p9 = t7 == max(type_meds.values()) and t3b < 0.1
print(f"P9 {'CONFIRMED' if p9 else 'FALSIFIED'}"
      f"  (predicted: Type7 highest, Type3b<0.1)")

# Scatter-style: show what the unclear gates look like
print(f"\nUnclear gate sync_ratio detail (sample — nearest type):")
near_breakdown = collections.Counter(near for _, _, _, _, near in unclear)
print(f"  Nearest type distribution: {dict(near_breakdown.most_common())}")

by_near = collections.defaultdict(list)
for sr, post, ap, dmin, near in unclear:
    by_near[near].append((sr, post, ap))
for near, entries in sorted(by_near.items(), key=lambda x: -len(x[1])):
    srs  = [sr for sr, _, _ in entries]
    posts = [p for _, p, _ in entries]
    aps   = [a for _, _, a in entries]
    med_sr  = statistics.median(srs)
    med_post = statistics.median(posts)
    med_ap   = statistics.median(aps)
    print(f"  near={near:<8}  n={len(entries):4d}"
          f"  med_sr={med_sr:.3f}  med_post={med_post:.1f}  med_ap={med_ap:.2f}")

# Histogram of sync_ratio for typed vs unclear
def hist(vals, label, bins=None, blabels=None):
    if bins is None:
        bins    = [0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 9999]
        blabels = ["0–0.05","0.05–0.1","0.1–0.2","0.2–0.5","0.5–1","1–2","2–5","5+"]
    counts = [0]*len(blabels)
    for v in vals:
        for j in range(len(bins)-1):
            if bins[j] <= v < bins[j+1]:
                counts[j] += 1
                break
    total = max(1, len(vals))
    print(f"\n  {label}  (n={total}):")
    for lbl, cnt in zip(blabels, counts):
        bar = "█" * (cnt * 36 // total)
        print(f"    {lbl:>10}  {cnt:5d}  {cnt*100//total:3d}%  {bar}")

_blabels = ["0–0.05","0.05–0.1","0.1–0.2","0.2–0.5","0.5–1","1–2","2–5","5+"]
_bins    = [0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 9999]

print(f"\nsync_ratio histograms:")
hist(typed_all, "TYPED", _bins, _blabels)
hist([sr for sr, *_ in unclear], "UNCLEAR", _bins, _blabels)

# Extra: committed-run types vs unclear, restricted to same approach depth range
committed_types = ["Type1", "Type3", "Type7"]
committed_sr = [sr for t in committed_types for sr, *_ in by_type[t]]
# unclear gates with ap_peak in same range as committed types (ap >= 4)
unclear_deep = [sr for sr, post, ap, dmin, near in unclear if ap >= 4.0]
print(f"\nRestricted comparison (approach_peak_fd >= 4.0):")
print(f"  committed-run types (Type1/3/7):  {row('committed', committed_sr)}")
print(f"  unclear (ap>=4):                  {row('unclear_deep', unclear_deep)}")

# What fraction of unclear gates have ANY committed run at all?
unclear_with_post = [(sr, post, ap) for sr, post, ap, *_ in unclear if post > 0]
print(f"\nUnclear gates with post_committed > 0: {len(unclear_with_post)} / {len(unclear)}"
      f" = {len(unclear_with_post)/max(1,len(unclear)):.1%}")
if unclear_with_post:
    srs = [sr for sr, _, _ in unclear_with_post]
    posts = [p for _, p, _ in unclear_with_post]
    print(f"  their sync_ratios: med={statistics.median(srs):.3f}"
          f"  posts: {sorted(posts)}")
