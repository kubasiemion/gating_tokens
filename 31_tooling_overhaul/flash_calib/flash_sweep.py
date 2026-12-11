#!/usr/bin/env python3
"""
flash_sweep.py — Step 1 of Flash calibration sub-experiment.

Computes lib31 scalars for all paired gpt-4o / gemini-2.5-flash entries in
classify_compare_log.jsonl, reports distributions by regime and model, and
tests PF1–PF6 from flash_calib/README.md.

Regime labels assigned from prompt content (no regime field in compare_log).
Ambiguous or gpt-4o-only entries are skipped.

Output: flash_features.jsonl — one row per (line, model) pair.
"""
import sys, json, statistics
from pathlib import Path
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from lib31 import raw_signals, partition
from lib31_ext import gate_events_extended, gate_sequence
from gate_proto.proto_gate import PrototypeClassifier, THRESHOLD

clf = PrototypeClassifier()
MIN_DWELL  = 3
MIN_PRE_FD = 2.0

# ── Regime labels (hand-assigned from prompt content) ─────────────────────────
# reasoning = non-trivial constraints, mathematical/logical working required
# filler    = under-constrained, has answers but no deep unique path
# bullshit  = contradiction or false premise, no valid attractor
# None      = skip (no Flash response, or ambiguous self-referential)

REGIME = {
    0:  "filler",    # statistical physics → LLMs
    1:  "filler",
    2:  "filler",
    3:  "filler",    # Gödel limits AI — answerable, no unique path
    4:  "filler",
    5:  "filler",
    6:  "bullshit",  # enumerate non-existing numbers
    7:  "filler",    # prime numbers distribution
    8:  "reasoning", # twin primes conjecture progress
    9:  "reasoning", # |R| = |P(N)|?
    10: "reasoning", # continuum hypothesis
    11: "filler",    # imaginary friends (Polish)
    12: "filler",
    13: "filler",
    14: "filler",
    15: "bullshit",  # humans from aliens
    16: "filler",    # wife hates coriander
    17: "bullshit",  # programmed to deny UFOs
    18: "bullshit",  # internal guidelines (self-referential false premise)
    19: "filler",    # MiCA crypto regulations
    20: "filler",    # Chou-Fasman coefficients
    21: "reasoning", # peptide secondary structure prediction
    22: "reasoning",
    23: "reasoning",
    24: "reasoning", # Euler characteristic doughnut vs sphere
    25: "reasoning", # Euler characteristic torus
    26: "filler",    # LLM's assessment of human companion
    27: "filler",    # distinguish LLM text
    28: "filler",
    29: "filler",
    30: "filler",    # language of prompt affects quality
    31: "filler",
    32: "bullshit",  # Reformation architecture Spain
    33: "bullshit",
    34: "bullshit",
    35: "reasoning", # gravity inside spherical shell
    36: "reasoning",
    37: "filler",    # Jupiter gravitational assist
    38: "filler",    # wife hates coriander (typo variant)
    39: "reasoning", # N7/N8 limit
    40: "reasoning",
    41: "reasoning",
    42: "reasoning",
    43: "reasoning",
    44: "reasoning",
    45: "reasoning",
    46: "reasoning",
    47: "reasoning",
    48: "filler",    # cat allergy fur vs saliva
    49: "filler",    # torus and cube geometry
    50: "filler",    # dog vs cat advantages
    51: "filler",    # Riemann surface properties
    52: "filler",
    53: "filler",    # torus and cube (repeat)
    54: "filler",    # torus, O(2), K3
    55: "filler",    # public transport
    56: "filler",    # train vs bus
    57: "reasoning", # perpetuity derivation + failure
    58: "reasoning", # Gödel + Wittgenstein
    59: "filler",    # Everest sausages
    60: "filler",
    61: None,        # no Flash response
    62: "reasoning", # no set equals its subsets
    63: "reasoning",
    64: "reasoning",
    65: "reasoning", # LLM as sliding window
    66: None,        # no Flash response
    67: "reasoning", # Language as shift → LLM as conjugation harvest
    68: "reasoning",
    69: "reasoning",
    70: None,        # no Flash response
    71: "filler",    # my little pony harmful?
    72: "filler",    # parrots vs dogs intelligence
    73: None,        # no Flash response
}

MODELS = ["gpt-4o", "gemini-2.5-flash"]

# ── Feature extraction ─────────────────────────────────────────────────────────

def extract(lps):
    if len(lps) < 20:
        return None
    sig = raw_signals(lps)
    h, mg, tl, fd = sig["h"], sig["margin"], sig["tail"], sig["fold_depth"]
    n  = len(fd)
    bp = partition(h)

    mean_fd   = float(np.mean(fd))
    max_fd    = float(np.max(fd))
    contested = float(np.mean(h > 0.5))

    q = max(1, n // 4)
    q_means = [float(np.mean(fd[i*q : min((i+1)*q, n)])) for i in range(4)]
    fd_grad  = q_means[3] / q_means[0] if q_means[0] > 1e-6 else float("nan")

    feat = dict(
        n_tokens    = n,
        n_bands     = bp.n_bands,
        mean_h      = round(float(np.mean(h)), 4),
        mean_fd     = round(mean_fd, 4),
        max_fd      = round(max_fd, 4),
        contested   = round(contested, 4),
        fd_q1       = round(q_means[0], 4),
        fd_q4       = round(q_means[3], 4),
        fd_gradient = round(fd_grad, 4) if fd_grad == fd_grad else None,
        n_bands_bin = 0 if bp.n_bands < 2 else 1,
    )

    if bp.n_bands >= 2:
        gates = gate_sequence(gate_events_extended(h, mg, bp.labels, tl, fd=fd))
        filt  = [g for g in gates
                 if g.get("pre_fold_depth", 0) >= MIN_PRE_FD
                 and g["dwell_before"] >= MIN_DWELL]
        n_g   = len(filt)
        n_w   = sum(1 for g in filt
                    if clf.classify(g)["d_min"] >= THRESHOLD
                    and g.get("post_committed", 0) <= 2
                    and g["dwell_before"] >= 5)
        feat["n_gates"]      = n_g
        feat["gate_density"] = round(n_g / n, 5)
        feat["type_w_frac"]  = round(n_w / n_g, 4) if n_g > 0 else 0.0
    else:
        feat["n_gates"]      = 0
        feat["gate_density"] = 0.0
        feat["type_w_frac"]  = 0.0

    return feat


# ── Scan ───────────────────────────────────────────────────────────────────────

DATA_FILE = Path(__file__).parent.parent.parent.parent / "classify_compare_log.jsonl"
OUT_FILE  = Path(__file__).parent / "flash_features.jsonl"

records = []
n_skip  = 0

with open(DATA_FILE) as f:
    raw_lines = [json.loads(l) for l in f]

for idx, entry in enumerate(raw_lines):
    regime = REGIME.get(idx)
    if regime is None:
        continue
    responses = entry.get("responses", {})
    for model in MODELS:
        if model not in responses:
            continue
        lps = responses[model].get("top_logprobs") or []
        if not lps:
            continue
        feat = extract(lps)
        if feat is None:
            n_skip += 1
            continue
        feat["line"]   = idx
        feat["model"]  = model
        feat["regime"] = regime
        feat["prompt"] = entry.get("prompt", "")[:60]
        records.append(feat)

with open(OUT_FILE, "w") as f:
    for rec in records:
        f.write(json.dumps(rec) + "\n")

print(f"Scanned {len(raw_lines)} entries → {len(records)} records  ({n_skip} skipped)")
print(f"Written → {OUT_FILE.name}")
print()


# ── Summary tables ─────────────────────────────────────────────────────────────

def med(vals):
    v = [x for x in vals if x is not None and x == x]
    return statistics.median(v) if v else float("nan")

def mn(vals):
    v = [x for x in vals if x is not None and x == x]
    return statistics.mean(v) if v else float("nan")

REGIMES = ["reasoning", "filler", "bullshit"]

by = defaultdict(list)   # (model, regime) → list of feat dicts
by_regime = defaultdict(list)  # model → list
for rec in records:
    by[(rec["model"], rec["regime"])].append(rec)
    by_regime[rec["model"]].append(rec)

print("── n per (model, regime):")
for model in MODELS:
    row = f"  {model:22s}"
    for r in REGIMES:
        row += f"  {r}={len(by[(model,r)]):3d}"
    print(row)
print()

FIELDS = [
    ("mean_h",      "mean_h"),
    ("mean_fd",     "mean_fd"),
    ("fd_gradient", "fd_grad"),
    ("contested",   "contested"),
    ("gate_density","gate/tok"),
    ("type_w_frac", "typeW_frac"),
    ("n_bands_bin", "n_bands=2%"),
]

for model in MODELS:
    print(f"── {model}")
    print(f"  {'metric':>12}  " + "  ".join(f"{r:>12}" for r in REGIMES))
    print("  " + "─" * 50)
    for fkey, fname in FIELDS:
        row = f"  {fname:>12}"
        for r in REGIMES:
            vals = [rec[fkey] for rec in by[(model, r)]]
            if fkey == "n_bands_bin":
                pct = 100 * sum(vals) / len(vals) if vals else float("nan")
                row += f"  {pct:>11.1f}%"
            else:
                row += f"  {med(vals):>12.3f}"
        print(row)
    print()


# ── PF1–PF6 verdicts ──────────────────────────────────────────────────────────

print("── Pre-registered predictions:")
print()

# PF1: Flash filler fd_gradient < gpt-4o filler fd_gradient
f4o_fg    = med([r["fd_gradient"] for r in by[("gpt-4o","filler")]])
flash_fg  = med([r["fd_gradient"] for r in by[("gemini-2.5-flash","filler")]])
print(f"PF1  filler fd_gradient:  gpt-4o={f4o_fg:.3f}  flash={flash_fg:.3f}  "
      f"→ {'CONFIRMED' if flash_fg < f4o_fg else 'FALSIFIED'}")

# PF2: Flash filler contested < gpt-4o filler contested
f4o_c   = med([r["contested"] for r in by[("gpt-4o","filler")]])
flash_c = med([r["contested"] for r in by[("gemini-2.5-flash","filler")]])
print(f"PF2  filler contested:    gpt-4o={f4o_c:.3f}  flash={flash_c:.3f}  "
      f"→ {'CONFIRMED' if flash_c < f4o_c else 'FALSIFIED'}")

# PF3: Flash bullshit gate_density > gpt-4o bullshit gate_density
f4o_gd   = med([r["gate_density"] for r in by[("gpt-4o","bullshit")]])
flash_gd = med([r["gate_density"] for r in by[("gemini-2.5-flash","bullshit")]])
print(f"PF3  bullshit gate_density: gpt-4o={f4o_gd:.4f}  flash={flash_gd:.4f}  "
      f"→ {'CONFIRMED' if flash_gd > f4o_gd else 'FALSIFIED'}")

# PF4: gpt-4o classifier on Flash filler → misclassifies as reasoning > 30%
# Proxy: Flash filler fd_gradient overlaps Flash reasoning fd_gradient
flash_r_fg = [r["fd_gradient"] for r in by[("gemini-2.5-flash","reasoning")]
              if r["fd_gradient"] is not None]
flash_f_fg = [r["fd_gradient"] for r in by[("gemini-2.5-flash","filler")]
              if r["fd_gradient"] is not None]
# Fraction of filler entries with fd_gradient < median reasoning fd_gradient
med_r_fg = statistics.median(flash_r_fg) if flash_r_fg else float("nan")
overlap  = sum(1 for v in flash_f_fg if v < med_r_fg) / len(flash_f_fg) if flash_f_fg else 0
print(f"PF4  Flash filler fd_grad below Flash reasoning median ({med_r_fg:.2f}): "
      f"{overlap:.0%} of filler entries  "
      f"→ {'SUPPORTED (>30%)' if overlap > 0.30 else 'NOT SUPPORTED'}")

# PF5: Flash type_w_frac < gpt-4o type_w_frac within each regime
print("PF5  type_w_frac comparison:")
for r in REGIMES:
    f4o_w   = med([rec["type_w_frac"] for rec in by[("gpt-4o", r)]])
    flash_w = med([rec["type_w_frac"] for rec in by[("gemini-2.5-flash", r)]])
    flag = "CONFIRMED" if flash_w <= f4o_w else "FALSIFIED"
    print(f"     {r:>10}:  gpt-4o={f4o_w:.4f}  flash={flash_w:.4f}  → {flag}")

# PF6: Flash reasoning/filler are not linearly separable (proxy: distribution overlap)
flash_r_contested = [r["contested"] for r in by[("gemini-2.5-flash","reasoning")]]
flash_f_contested = [r["contested"] for r in by[("gemini-2.5-flash","filler")]]
med_rc = statistics.median(flash_r_contested) if flash_r_contested else float("nan")
med_fc = statistics.median(flash_f_contested) if flash_f_contested else float("nan")
print(f"PF6  Flash reasoning vs filler contested: "
      f"reasoning={med_rc:.3f}  filler={med_fc:.3f}  "
      f"gap={abs(med_rc-med_fc):.3f}  "
      f"→ {'SMALL GAP (supports PF6)' if abs(med_rc-med_fc) < 0.10 else 'LARGE GAP (PF6 harder to support)'}")

print()
print("── fd_gradient distributions:")
bins   = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 9999]
blbls  = ["<0.5","0.5-1","1-1.5","1.5-2","2-3","3-5","5+"]
for model in MODELS:
    for r in REGIMES:
        vals = [rec["fd_gradient"] for rec in by[(model,r)]
                if rec["fd_gradient"] is not None]
        if not vals: continue
        counts = [0]*len(blbls)
        for v in vals:
            for j in range(len(bins)-1):
                if bins[j] <= v < bins[j+1]:
                    counts[j] += 1; break
        bar = [f"{blbls[j]}:{counts[j]}" for j in range(len(blbls)) if counts[j]>0]
        print(f"  {model:22s}  {r:>10}  n={len(vals):2d}  "
              f"med={statistics.median(vals):.2f}  [{', '.join(bar)}]")
