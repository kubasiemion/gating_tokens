#!/usr/bin/env python3
"""
regime_survey.py — Validate lib31 signal features against regime labels
in data/responses_consolidated.jsonl.

For each gpt-4o corpus entry, compute:
  n_bands, mean_fd, fd_gradient (Q4/Q1), gate_density, type_w_frac,
  contested_frac, max_fd

Group by regime label and report distributions.
Also write a feature table (features_by_uid.jsonl) for SFT use.

Labels were assigned by LLMs writing prompts — treat as noisy, not ground truth.
Look for what sticks out.
"""
import sys, json, statistics
from pathlib import Path
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lib31 import raw_signals, partition
from lib31_ext import gate_events_extended, gate_sequence
from gate_proto.proto_gate import PrototypeClassifier, THRESHOLD

DATA_FILE = Path(__file__).parent.parent.parent / "data" / "responses_consolidated.jsonl"
OUT_FILE  = Path(__file__).parent / "features_by_uid.jsonl"

clf = PrototypeClassifier()

MIN_DWELL  = 3
MIN_PRE_FD = 2.0

# ── Per-entry feature extraction ───────────────────────────────────────────────

def extract_features(lps, uid="?"):
    if len(lps) < 20:
        return None
    sig = raw_signals(lps)
    h   = sig["h"]
    mg  = sig["margin"]
    tl  = sig["tail"]
    fd  = sig["fold_depth"]
    n   = len(fd)

    bp = partition(h)
    n_bands   = bp.n_bands
    mean_fd   = float(np.mean(fd))
    max_fd    = float(np.max(fd))
    contested = float(np.mean(h > 0.5))

    # Temporal quarters
    q = max(1, n // 4)
    q_means = [float(np.mean(fd[i*q : min((i+1)*q, n)])) for i in range(4)]
    fd_grad = q_means[3] / q_means[0] if q_means[0] > 1e-6 else float("nan")

    feat = dict(
        n_tokens    = n,
        n_bands     = n_bands,
        mean_fd     = round(mean_fd, 4),
        max_fd      = round(max_fd, 4),
        contested   = round(contested, 4),
        fd_q1       = round(q_means[0], 4),
        fd_q2       = round(q_means[1], 4),
        fd_q3       = round(q_means[2], 4),
        fd_q4       = round(q_means[3], 4),
        fd_gradient = round(fd_grad, 4) if not (fd_grad != fd_grad) else None,
    )

    if bp.n_bands >= 2:
        gates = gate_sequence(gate_events_extended(h, mg, bp.labels, tl, fd=fd))
        filtered = [g for g in gates
                    if g["pre_fold_depth"] >= MIN_PRE_FD and g["dwell_before"] >= MIN_DWELL]
        n_gates = len(filtered)
        n_w = 0
        for g in filtered:
            res = clf.classify(g)
            if (res["d_min"] >= THRESHOLD
                    and g.get("post_committed", 0) <= 2
                    and g["dwell_before"] >= 5):
                n_w += 1
        feat["n_gates"]     = n_gates
        feat["gate_density"]= round(n_gates / n, 5)
        feat["type_w_frac"] = round(n_w / n_gates, 4) if n_gates > 0 else None
    else:
        feat["n_gates"]     = 0
        feat["gate_density"]= 0.0
        feat["type_w_frac"] = None

    return feat


# ── Scan corpus ────────────────────────────────────────────────────────────────

by_regime  = defaultdict(list)   # regime → list of feat dicts
all_records = []
n_total = n_skipped = 0

print(f"Scanning {DATA_FILE.name} ...", flush=True)

with open(DATA_FILE) as f:
    for line in f:
        entry = json.loads(line)
        if entry.get("model") != "gpt-4o":
            continue
        if entry.get("kind") != "corpus":
            continue
        lps = entry.get("top_logprobs") or entry.get("top_lps") or []
        if not lps:
            continue
        n_total += 1
        regime = entry.get("regime") or "none"
        uid    = entry.get("uid", f"row{n_total}")

        feat = extract_features(lps, uid)
        if feat is None:
            n_skipped += 1
            continue

        feat["uid"]    = uid
        feat["regime"] = regime
        feat["prompt"] = entry.get("prompt", "")[:60]
        by_regime[regime].append(feat)
        all_records.append(feat)

print(f"  {n_total} gpt-4o corpus entries  {n_skipped} skipped  {len(all_records)} analysed")
print()


# ── Report ─────────────────────────────────────────────────────────────────────

def med(vals):
    v = [x for x in vals if x is not None]
    return statistics.median(v) if v else float("nan")

def pct(vals, p):
    v = sorted(x for x in vals if x is not None)
    if not v: return float("nan")
    return v[int(len(v)*p/100)]

REGIMES = ["reasoning", "filler", "bullshit", "none"]

fields = [
    ("mean_fd",     "mean_fd"),
    ("fd_q1",       "fd_Q1"),
    ("fd_q4",       "fd_Q4"),
    ("fd_gradient", "fd_grad(Q4/Q1)"),
    ("contested",   "contested%"),
    ("max_fd",      "max_fd"),
    ("gate_density","gate/tok"),
    ("type_w_frac", "typeW_frac"),
]

print(f"{'metric':>16}  " + "  ".join(f"{r:>12}" for r in REGIMES))
print("─" * (18 + 16 * len(REGIMES)))
for fkey, fname in fields:
    row = f"  {fname:>14}"
    for r in REGIMES:
        vals = [rec[fkey] for rec in by_regime.get(r, [])]
        row += f"  {med(vals):>12.3f}"
    print(row)

print()
print(f"{'n_bands=1%':>16}  " + "  ".join(
    f"  {100*sum(1 for r in by_regime.get(rg,[]) if r['n_bands']<2)/max(1,len(by_regime.get(rg,[]))):>10.1f}%"
    for rg in REGIMES))

print()
print("n per regime:", {r: len(by_regime[r]) for r in REGIMES})

# Histogram: fd_gradient by regime
print()
print("fd_gradient distribution (Q4 mean_fd / Q1 mean_fd):")
bins   = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 9999]
blbls  = ["<0.5","0.5-1","1-1.5","1.5-2","2-3","3-5","5+"]
for r in REGIMES:
    vals = [rec["fd_gradient"] for rec in by_regime.get(r, []) if rec["fd_gradient"] is not None]
    if not vals: continue
    counts = [0]*len(blbls)
    for v in vals:
        for j in range(len(bins)-1):
            if bins[j] <= v < bins[j+1]:
                counts[j] += 1; break
    total = len(vals)
    bar_strs = [f"{blbls[j]}:{counts[j]}" for j in range(len(blbls)) if counts[j]>0]
    print(f"  {r:>10} (n={total:3d})  med={med(vals):.2f}  [{', '.join(bar_strs)}]")

# ── Write feature table for SFT ────────────────────────────────────────────────
print()
with open(OUT_FILE, "w") as f:
    for rec in all_records:
        f.write(json.dumps(rec) + "\n")
print(f"Feature table written → {OUT_FILE.name}  ({len(all_records)} rows)")
