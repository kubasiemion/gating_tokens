"""
Pre-test: H baseline shift around gate tokens.

Compare mean H in [gate-15, gate-8] vs [gate+8, gate+15].
These windows are outside the spike (W_flank=5 in Stage 1a).

Prediction: pre_window_H > post_window_H for committed responses.
Key test: is (pre-post) larger in high-cf than low-cf?

Small sample: first 40 usable responses from JSONL logs.
No surrogate — just a look at the raw effect size.
"""

import json
import numpy as np
from pathlib import Path
from scipy.stats import mannwhitneyu

REPO = Path(__file__).resolve().parents[2]
LOGS = [
    REPO / "classify_compare_log.jsonl",
    REPO / "classify_orbital_flash_log.jsonl",
]
MAX_RESPONSES = 40
MIN_TOKENS    = 80
W_OUT         = 8   # how far outside the spike to start the window
W_IN          = 15  # inner edge of window (so window is [gate-W_IN, gate-W_OUT])

# ── helpers ──────────────────────────────────────────────────────────────────

def compute_H(top_lps):
    lps = np.array(top_lps)
    probs = np.exp(lps)
    probs /= probs.sum(axis=1, keepdims=True)
    return -(probs * np.log(probs + 1e-12)).sum(axis=1)

def otsu_threshold(H):
    hist, edges = np.histogram(H, bins=50)
    centers = (edges[:-1] + edges[1:]) / 2
    total = hist.sum()
    best_theta, best_var = centers[0], -1.0
    w0 = 0
    for i, h in enumerate(hist):
        w0 += h
        w1 = total - w0
        if w0 == 0 or w1 == 0:
            continue
        mu0 = (hist[:i+1] * centers[:i+1]).sum() / w0
        mu1 = (hist[i+1:] * centers[i+1:]).sum() / w1 if w1 > 0 else 0
        var = w0 * w1 * (mu0 - mu1) ** 2
        if var > best_var:
            best_var, best_theta = var, centers[i]
    return best_theta

# ── load ─────────────────────────────────────────────────────────────────────

records = []
for log_path in LOGS:
    if not log_path.exists():
        continue
    with open(log_path) as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            for model, resp in entry.get("responses", {}).items():
                lps = resp.get("top_logprobs")
                if not lps or len(lps) < MIN_TOKENS:
                    continue
                records.append({
                    "source": log_path.stem,
                    "model": model,
                    "top_lps": lps,
                })
            if len(records) >= MAX_RESPONSES:
                break
    if len(records) >= MAX_RESPONSES:
        break

print(f"Loaded {len(records)} responses")

# ── per-response analysis ─────────────────────────────────────────────────────

rows = []  # (committed_frac, pre_H, post_H, gate_pos, source, model)

for rec in records:
    H = compute_H(rec["top_lps"])
    T = len(H)
    theta = otsu_threshold(H)
    gate_positions = np.where(H > theta)[0]
    if len(gate_positions) < 5:
        continue

    committed_frac = np.mean(H <= theta)

    for g in gate_positions:
        # windows must fit within the response
        pre_start  = g - W_IN
        pre_end    = g - W_OUT      # inclusive
        post_start = g + W_OUT
        post_end   = g + W_IN       # inclusive

        if pre_start < 0 or post_end >= T:
            continue

        pre_H  = H[pre_start : pre_end + 1].mean()
        post_H = H[post_start : post_end + 1].mean()

        rows.append({
            "source": rec["source"],
            "model": rec["model"],
            "committed_frac": committed_frac,
            "gate_pos": g,
            "pre_H": pre_H,
            "post_H": post_H,
            "shift": pre_H - post_H,  # positive = pre higher than post
        })

print(f"Gate tokens with valid windows: {len(rows)}")

if not rows:
    print("No valid windows — check parameters.")
    raise SystemExit

# ── regime split ──────────────────────────────────────────────────────────────

cfs = np.array([r["committed_frac"] for r in rows])
t33, t67 = np.percentile(cfs, 33), np.percentile(cfs, 67)

high_cf = [r for r in rows if r["committed_frac"] >= t67]
mid_cf  = [r for r in rows if t33 <= r["committed_frac"] < t67]
low_cf  = [r for r in rows if r["committed_frac"] < t33]

def describe(label, subset):
    if not subset:
        print(f"{label}: empty")
        return
    shifts = np.array([r["shift"] for r in subset])
    pre_H  = np.array([r["pre_H"]  for r in subset])
    post_H = np.array([r["post_H"] for r in subset])
    n = len(shifts)
    print(f"\n{label}  n={n}")
    print(f"  mean pre_H   = {pre_H.mean():.4f}")
    print(f"  mean post_H  = {post_H.mean():.4f}")
    print(f"  mean shift   = {shifts.mean():.4f}  (pre - post)")
    print(f"  median shift = {np.median(shifts):.4f}")
    print(f"  shift >0 frac = {(shifts > 0).mean():.3f}")
    # test shift vs 0
    stat, p = mannwhitneyu(shifts, np.zeros(n), alternative='greater')
    print(f"  MW shift>0: p={p:.4f}")

print("\n── H baseline shift: pre=[gate-15,gate-8] vs post=[gate+8,gate+15] ──")
describe("ALL   ", rows)
describe("high-cf (committed)", high_cf)
describe("mid-cf              ", mid_cf)
describe("low-cf  (leisure)   ", low_cf)

# ── regime interaction ────────────────────────────────────────────────────────
if high_cf and low_cf:
    h_shifts = np.array([r["shift"] for r in high_cf])
    l_shifts = np.array([r["shift"] for r in low_cf])
    stat, p = mannwhitneyu(h_shifts, l_shifts, alternative='greater')
    print(f"\nRegime interaction (high-cf shift > low-cf shift): p={p:.4f}")
    print(f"  high-cf mean shift = {h_shifts.mean():.4f}")
    print(f"  low-cf  mean shift = {l_shifts.mean():.4f}")
    print(f"  difference         = {h_shifts.mean() - l_shifts.mean():.4f}")
