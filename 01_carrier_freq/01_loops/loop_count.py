"""
Loop count analysis on responses_consolidated.jsonl
Counts oscillation loops in smoothed entropy H_s (sigma=4) per response.
Loop ~ local maximum of H_s (find_peaks with prominence filter).
"""
import json, numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from collections import defaultdict

SIGMA      = 4
PROMINENCE = 0.05   # nats; suppress tiny wiggles
DATA       = Path(__file__).parent.parent / 'data/responses_consolidated.jsonl'

def entropy(top_k):
    lps = np.array(top_k, dtype=float)
    lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def loop_count(top_logprobs, sigma=SIGMA, prominence=PROMINENCE):
    H_raw = np.array([entropy(t) for t in top_logprobs])
    H_s   = gaussian_filter1d(H_raw, sigma=sigma)
    peaks, _ = find_peaks(H_s, prominence=prominence)
    return len(peaks), H_s

records = []
with open(DATA) as f:
    for line in f:
        d = json.loads(line)
        top_lps = d['top_logprobs']
        if not top_lps:
            continue
        n = len(top_lps)
        n_loops, H_s = loop_count(top_lps)
        records.append({
            'uid':          d['uid'],
            'model':        d['model'],
            'origin':       d['origin'],
            'n_tokens':     n,
            'n_loops':      n_loops,
            'loops_per100': n_loops / n * 100,
            'H_mean':       float(H_s.mean()),
            'H_std':        float(H_s.std()),
        })

print(f"Records: {len(records)}\n")

n_loops_arr = np.array([r['n_loops']      for r in records])
lpt_arr     = np.array([r['loops_per100'] for r in records])
tok_arr     = np.array([r['n_tokens']     for r in records])

print(f"n_loops    min={n_loops_arr.min()}  median={np.median(n_loops_arr):.1f}"
      f"  mean={n_loops_arr.mean():.1f}  max={n_loops_arr.max()}")
print(f"loops/100t min={lpt_arr.min():.2f}  median={np.median(lpt_arr):.2f}"
      f"  mean={lpt_arr.mean():.2f}  max={lpt_arr.max():.2f}")
print(f"n_tokens   min={tok_arr.min()}  median={np.median(tok_arr):.0f}"
      f"  mean={tok_arr.mean():.0f}  max={tok_arr.max()}")

print("\n--- by model ---")
by_model = defaultdict(list)
for r in records:
    by_model[r['model']].append(r)
for model, rs in sorted(by_model.items()):
    nl  = np.array([r['n_loops']      for r in rs])
    lpt = np.array([r['loops_per100'] for r in rs])
    print(f"  {model:<30s}  n={len(rs):4d}  "
          f"loops median={np.median(nl):.1f}  "
          f"loops/100t median={np.median(lpt):.2f}  "
          f"range=[{nl.min()},{nl.max()}]")

print("\n--- by origin ---")
by_origin = defaultdict(list)
for r in records:
    by_origin[r['origin']].append(r)
for origin, rs in sorted(by_origin.items()):
    nl  = np.array([r['n_loops']      for r in rs])
    lpt = np.array([r['loops_per100'] for r in rs])
    print(f"  {origin:<50s}  n={len(rs):4d}  "
          f"loops median={np.median(nl):.1f}  "
          f"loops/100t median={np.median(lpt):.2f}")

corr  = np.corrcoef(tok_arr, n_loops_arr)[0, 1]
corr2 = np.corrcoef(tok_arr, lpt_arr)[0, 1]
print(f"\ncorr(n_tokens, n_loops)    = {corr:.3f}")
print(f"corr(n_tokens, loops/100t) = {corr2:.3f}")

print("\n--- n_loops histogram ---")
counts, edges = np.histogram(n_loops_arr, bins=range(0, int(n_loops_arr.max()) + 2))
for lo, c in zip(edges, counts):
    if c > 0:
        bar = '#' * min(c, 60)
        print(f"  {int(lo):3d}: {bar}  ({c})")
