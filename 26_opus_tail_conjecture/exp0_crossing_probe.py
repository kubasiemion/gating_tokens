"""
Exp 0 crossing probe — single-entry pilot analysis.

Sample: entry index 53 (line 54, 1-indexed) from
classifier/classify_orbital_flash_log.jsonl.

Prompt: "Is a donut shape fundamentally different form a shape of a ball?
         Would that be an easy question for [a mathematician]?"
Model:  gpt-4o  |  T=0.7  |  n_tokens=250  |  committed_fraction=0.74

Goal: find the leisure↔commitment crossing tokens using the notebook's
gh-based classifier, measure the tail-mass profile in the approach window
at each crossing, and check whether lock-in and lock-out have different
sharpness (hysteresis signature).

Classification method: identical to classify_orbital_flash.ipynb.
  gh(t) = gaussian_filter(gaussian_filter(H_raw, σ=4), σ=16.65)
  THETA = 0.50, MIN_RUN = 15
  Crossing: change in (gh >= THETA) sustained for >= MIN_RUN tokens.
  C→U = committed→leisure (lock-out)
  U→C = uncommitted→committed (lock-in)
"""

import json
import numpy as np
from scipy.ndimage import gaussian_filter1d

# ── parameters ────────────────────────────────────────────────────────────────
ENTRY_IDX    = 53          # 0-indexed; = line 54 in the file
LOG_PATH     = "classifier/classify_orbital_flash_log.jsonl"

# Notebook constants (do not change — must match classify_orbital_flash)
SIGMA_H      = 4
SIGMA_GH     = 16.65
THETA        = 0.50
MIN_RUN      = 15

# Tail analysis
TAIL_SIGMA   = 4           # gaussian smoothing for tail signal
APPROACH     = 40          # tokens before crossing to inspect
LEAD_MULT    = 1.5         # tail elevated if > LEAD_MULT × committed baseline
BASELINE_LEN = 40          # tokens to average for committed baseline
BASELINE_GAP = 10          # gap between crossing and baseline window start

# ── load ──────────────────────────────────────────────────────────────────────
with open(LOG_PATH) as f:
    entries = [json.loads(l) for l in f]

entry = entries[ENTRY_IDX]
print(f"Entry {ENTRY_IDX} (line {ENTRY_IDX+1})")
print(f"Model:     {entry['model']}")
print(f"n_tokens:  {entry['n_tokens']}")
print(f"committed: {entry['committed_fraction']:.2f}")
print(f"Prompt:    {entry['prompt'][:120]}")
print()

# ── signals ───────────────────────────────────────────────────────────────────
H_raw, tail_raw = [], []
for lps in entry['top_lps']:
    probs = np.exp(lps)
    H_raw.append(-np.sum(probs * lps))
    tail_raw.append(max(0.0, 1.0 - np.sum(probs)))
H_raw    = np.array(H_raw)
tail_raw = np.array(tail_raw)
tail_s   = gaussian_filter1d(tail_raw, sigma=TAIL_SIGMA)
H_s      = gaussian_filter1d(H_raw, sigma=SIGMA_H)
gh       = gaussian_filter1d(H_s,   sigma=SIGMA_GH)
N        = len(H_raw)

print(f"gh: min={gh.min():.3f}  max={gh.max():.3f}  mean={gh.mean():.3f}  THETA={THETA}")
print()

# ── crossing detection (notebook method) ──────────────────────────────────────
def _rle(binary):
    runs, v, s = [], binary[0], 0
    for i in range(1, len(binary)):
        if binary[i] != v:
            runs.append((v, s, i)); v, s = binary[i], i
    runs.append((v, s, len(binary)))
    return runs

def _merge_short(runs, min_run):
    changed = True
    while changed:
        changed = False; merged = []; i = 0
        while i < len(runs):
            val, s, e = runs[i]
            if (e-s) < min_run and merged:
                pv, ps, pe = merged[-1]; merged[-1] = (pv, ps, e); changed = True
            elif (e-s) < min_run and i+1 < len(runs):
                nv, ns, ne = runs[i+1]; runs[i+1] = (val, s, ne); changed = True
            else:
                merged.append((val, s, e))
            i += 1
        runs = merged
    return runs

binary   = (gh >= THETA).astype(int)
runs     = _merge_short(_rle(binary), MIN_RUN)
crossings = []
for i in range(1, len(runs)):
    pv, ps, pe = runs[i-1]; cv, cs, ce = runs[i]
    direction = 'C→U' if pv == 0 else 'U→C'
    win = gh[max(0, cs-8) : min(N, cs+8)]
    sharpness = float(np.abs(np.diff(win)).mean()) if len(win) > 1 else 0.0
    crossings.append({'type': direction, 'token': cs, 'end': ce, 'sharpness': sharpness})

print(f"RLE runs: " + "  ".join(
    f"[{'U' if v else 'C'} {s}-{e}({e-s}t)]" for v,s,e in runs))
print(f"Crossings: {len(crossings)}")
for c in crossings:
    print(f"  {c['type']} @ t={c['token']}  sharpness={c['sharpness']:.5f}")
print()

# ── approach analysis at each crossing ────────────────────────────────────────
print("─" * 72)
for c in crossings:
    t_cross   = c['token']
    direction = c['type']
    print(f"\nCrossing at t={t_cross}  [{direction}]  sharpness={c['sharpness']:.5f}")

    t_start = max(0, t_cross - APPROACH)
    approach_tail = tail_s[t_start : t_cross]
    approach_gh   = gh[t_start : t_cross]

    # committed baseline: deepest committed window near this crossing
    # for C→U (lock-out): baseline is the committed region just before (tail in [t-APPROACH-GAP .. t-GAP])
    # for U→C (lock-in):  baseline is the committed region just after  (tail in [t+GAP .. t+GAP+LEN])
    if direction == 'C→U':
        b_end   = max(0, t_cross - BASELINE_GAP)
        b_start = max(0, b_end - BASELINE_LEN)
    else:  # U→C
        b_start = min(N, t_cross + BASELINE_GAP)
        b_end   = min(N, b_start + BASELINE_LEN)
    baseline = tail_s[b_start:b_end].mean() if b_end > b_start else 0.0
    lead_thresh = LEAD_MULT * baseline

    above = np.where(approach_tail > lead_thresh)[0]
    lead_tokens = (len(approach_tail) - above[-1]) if len(above) > 0 else None

    print(f"  committed baseline tail (t={b_start}-{b_end}): {baseline:.5f}")
    print(f"  lead threshold (×{LEAD_MULT}):                  {lead_thresh:.5f}")
    print(f"  approach tail mean / max:  {approach_tail.mean():.5f} / {approach_tail.max():.5f}")
    print(f"  lead (tokens before cross): {lead_tokens}")

    print(f"\n  Approach window (t={t_start}..{t_cross-1}):")
    print(f"  {'t':>5}  {'gh':>7}  {'tail_s':>8}  {'H_raw':>7}  {'flag'}")
    for i, t in enumerate(range(t_start, t_cross)):
        flag = '← LEAD' if (lead_tokens is not None and i == len(approach_tail) - lead_tokens) else ''
        above_bl = '↑' if tail_s[t] > lead_thresh else ' '
        print(f"  {t:5d}  {gh[t]:7.4f}  {tail_s[t]:8.5f}  {H_raw[t]:7.3f}  {above_bl} {flag}")

print()
print("─" * 72)
print("\nSharpness summary (hysteresis check):")
cu = [c for c in crossings if c['type'] == 'C→U']
uc = [c for c in crossings if c['type'] == 'U→C']
if cu:
    print(f"  C→U (lock-out) sharpness: " + "  ".join(f"{c['sharpness']:.5f} @t={c['token']}" for c in cu))
if uc:
    print(f"  U→C (lock-in)  sharpness: " + "  ".join(f"{c['sharpness']:.5f} @t={c['token']}" for c in uc))
print()

print("─" * 72)
print("\ngh + tail profile (full response, 30-tok chunks):")
for t in range(0, N, 30):
    chunk_gh   = gh[t:t+30].mean()
    chunk_tail = tail_s[t:t+30].mean()
    bar = '█' * int((chunk_gh / gh.max()) * 20)
    marks = "  ".join(f"[{c['type']} t={c['token']}]"
                      for c in crossings if t <= c['token'] < t+30)
    mark_str = '  ' + marks if marks else ''
    committed_flag = 'C' if chunk_gh < THETA else 'U'
    print(f"  t={t:4d}-{min(t+30,N):4d}  gh={chunk_gh:.3f} [{committed_flag}]  tail={chunk_tail:.5f}  {bar}{mark_str}")
