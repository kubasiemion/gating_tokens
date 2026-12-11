"""
sentence_phase/plot.py
carrier_freq/sentence_phase/

Produces two figures:
  1. sentence_phase_hist.png  — full stop phase distribution within carrier cycle
  2. sentence_length_orbit.png — sentence length vs H range (orbit amplitude)

Usage:
    cd classifier
    python experiments/01_carrier_freq/08_sentence_phase/plot.py
"""

import json, sys
import numpy as np
import tiktoken
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import pearsonr

ROOT  = Path(__file__).parents[3]
HERE  = Path(__file__).parent
CROSS = ROOT / 'experiments/01_carrier_freq/02_crosslingual/responses_crosslingual.jsonl'

SIGMA_H    = 4
T_C        = 33.3
PROMINENCE = 0.05
LANG       = 'en'

STOP_CHARS = {'.', '?', '!'}
def is_sentence_end(tok):
    t = tok.strip()
    if not t: return False
    if t in {'.', '?', '!', '."', '?"', '!"', '.)'}:
        return True
    if t[-1] in {'.', '?', '!'} and len(t) >= 2:
        if len(t) == 2 and t[0].isupper(): return False
        if t.lower().rstrip('.') in {'e.g', 'i.e', 'fig', 'eq', 'vs', 'approx',
                                      'cf', 'et al', 'no', 'vol', 'pp', 'dr',
                                      'mr', 'ms', 'prof', 'inc', 'ltd', 'jan',
                                      'feb', 'mar', 'apr', 'jun', 'jul', 'aug',
                                      'sep', 'oct', 'nov', 'dec'}: return False
        return True
    return False

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

enc = tiktoken.encoding_for_model('gpt-4o')

stop_cycle_pos = []
sentence_data  = []

with open(CROSS) as f:
    for line in f:
        d = json.loads(line)
        if d.get('language') != LANG: continue
        top_lps = d.get('top_logprobs')
        if not top_lps or len(top_lps) < 40: continue
        tok_ids = enc.encode(d['text'])
        if len(tok_ids) != len(top_lps): continue
        tok_strs = [enc.decode([t]) for t in tok_ids]

        H_raw = np.array([token_entropy(t) for t in top_lps])
        H_s   = gaussian_filter1d(H_raw, sigma=SIGMA_H)
        troughs, _ = find_peaks(-H_s, prominence=PROMINENCE)
        if len(troughs) < 2: continue
        stops = np.array([i for i, t in enumerate(tok_strs) if is_sentence_end(t)])
        if len(stops) < 3: continue

        trough_arr = np.array(troughs)
        for sp in stops:
            before = trough_arr[trough_arr <= sp]
            after  = trough_arr[trough_arr >  sp]
            if len(before) == 0 or len(after) == 0: continue
            t0, t1 = before[-1], after[0]
            stop_cycle_pos.append((sp - t0) / (t1 - t0))

        boundaries = np.concatenate([[0], stops, [len(tok_strs)-1]])
        for k in range(len(boundaries)-1):
            s, e = int(boundaries[k]), int(boundaries[k+1])
            if e - s < 3: continue
            seg_H = H_s[s:e]
            sentence_data.append({'length': e - s,
                                   'h_range': float(np.max(seg_H) - np.min(seg_H)),
                                   'h_peak':  float(np.max(seg_H))})

pos     = np.array(stop_cycle_pos)
lengths = np.array([s['length'] for s in sentence_data])
ranges  = np.array([s['h_range'] for s in sentence_data])
r, p    = pearsonr(lengths, ranges)

# ── Figure 1: phase histogram ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
n_bins  = 12
counts, edges = np.histogram(pos, bins=n_bins, range=(0, 1))
centers = (edges[:-1] + edges[1:]) / 2
expected = len(pos) / n_bins

ax.bar(centers, counts, width=1/n_bins * 0.85, color='steelblue', alpha=0.85,
       label='observed')
ax.axhline(expected, color='gray', linestyle='--', linewidth=1, label='uniform')
ax.axvspan(0.75, 1.0, alpha=0.12, color='tomato', label='near trough (0.75–1.0)')
ax.set_xlabel('Phase within carrier cycle\n(0 = trough, 1 = next trough)', fontsize=11)
ax.set_ylabel('Full stop count', fontsize=11)
ax.set_title('Full stops cluster just before H trough\n(sentence ends → model commits to next)', fontsize=11)
ax.legend(fontsize=9)
ax.set_xlim(0, 1)
plt.tight_layout()
plt.savefig(HERE / 'sentence_phase_hist.png', dpi=150)
plt.close()
print('Saved sentence_phase_hist.png')

# ── Figure 2: sentence length vs orbit amplitude ─────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))

# scatter (subsample for clarity)
rng = np.random.default_rng(42)
idx = rng.choice(len(lengths), size=min(400, len(lengths)), replace=False)
ax.scatter(lengths[idx], ranges[idx], alpha=0.25, s=12, color='steelblue')

# quintile means
quintiles = np.percentile(lengths, [0, 20, 40, 60, 80, 100])
qx, qy = [], []
for i in range(5):
    mask = (lengths >= quintiles[i]) & (lengths < quintiles[i+1])
    if mask.sum() == 0: continue
    qx.append(lengths[mask].mean())
    qy.append(ranges[mask].mean())
ax.plot(qx, qy, 'o-', color='tomato', linewidth=2, markersize=7,
        label=f'quintile means')

ax.set_xlabel('Sentence length (tokens)', fontsize=11)
ax.set_ylabel('H range within sentence\n(orbit amplitude)', fontsize=11)
ax.set_title(f'Longer sentences → larger entropy excursion\nr = {r:.3f},  p = {p:.1e}', fontsize=11)
ax.legend(fontsize=9)
ax.set_xlim(0, min(120, np.percentile(lengths, 98)))
plt.tight_layout()
plt.savefig(HERE / 'sentence_length_orbit.png', dpi=150)
plt.close()
print('Saved sentence_length_orbit.png')
