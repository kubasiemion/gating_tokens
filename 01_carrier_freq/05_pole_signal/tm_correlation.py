"""
tm_correlation.py — correlation between gauss_heavy and tail mass

Two levels:
  1. Section-level: corr(gh_mean, tm_mean) across sections — does pole location
     predict contender pool size?
  2. Token-level within section: corr(gh_signal, smooth_tm) after removing the
     carrier oscillation from both — does the slow drift of H track slow drift
     of tail mass, independent of the carrier?

The contender_cycle xcorr ~0.985 is carrier-frequency correlation (algebraic).
This tests whether the sub-carrier (pole-level) component is also shared.

Usage:  cd classifier && python experiments/01_carrier_freq/05_pole_signal/tm_correlation.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.stats import pearsonr, spearmanr
from collections import defaultdict

ROOT = Path(__file__).parents[3]
DATA = ROOT / 'data/responses_consolidated.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from trajectory_clf import TrajectoryClassifier
import torch

SIGMA_H     = 4
T_C         = 33.3
MIN_SEC     = 30
CLF_TEMP    = 2.0
STATE_ORDER = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']

def load_nn():
    nn = CombinedPrototypeClassifier(2, temperature=CLF_TEMP)
    nn.load_state_dict(torch.load(ROOT / 'model/checkpoints_binary/best.pt', map_location='cpu'))
    nn.eval()
    return nn

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def tail_mass(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(1.0 - ps[0])

def slow(arr):
    """Low-pass: remove carrier, leave pole-level drift."""
    return gaussian_filter1d(arr, sigma=T_C / 2)

def fast(arr):
    """Carrier component: slow subtracted from lightly smoothed signal."""
    H_s = gaussian_filter1d(arr, sigma=SIGMA_H)
    return H_s - slow(arr)

print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

sec_records = []    # section-level: gh_mean, tm_mean, state
tok_records = defaultdict(list)   # state -> list of (gh_slow, tm_slow) pairs

n_resp = 0
print('Processing...')
with open(DATA) as f:
    for line in f:
        d = json.loads(line)
        if d.get('model') != 'gpt-4o': continue
        top_lps = d.get('top_logprobs')
        lps     = d.get('logprobs')
        if not top_lps or len(top_lps) < 50: continue

        clf   = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        H_raw = np.array([token_entropy(t) for t in top_lps])
        TM    = np.array([tail_mass(t)      for t in top_lps])

        GH_slow = slow(H_raw)    # pole-level H
        TM_slow = slow(TM)       # pole-level tail mass
        n_resp += 1

        for sec in clf['sections']:
            s, e = sec['start'], sec['end']
            if e - s < MIN_SEC: continue
            state = sec['state_name']

            gh_sec = GH_slow[s:e]
            tm_sec = TM_slow[s:e]

            sec_records.append({
                'state':   state,
                'gh_mean': float(np.mean(gh_sec)),
                'tm_mean': float(np.mean(tm_sec)),
            })

            # within-section token-level slow correlation
            if len(gh_sec) >= 10:
                tok_records[state].append((gh_sec, tm_sec))

print(f'{len(sec_records)} sections from {n_resp} responses\n')

# ── 1. section-level correlation ────────────────────────────────────────────────
print('── Section-level: corr(gh_mean, tm_mean) ────────────────────────')
print(f'{"state":<20}  {"n":>5}  {"gh_mean":>8}  {"tm_mean":>8}  '
      f'{"pearson_r":>10}  {"spearman_r":>11}')
print('-' * 72)

all_gh = [r['gh_mean'] for r in sec_records]
all_tm = [r['tm_mean'] for r in sec_records]
overall_p = pearsonr(all_gh, all_tm)[0]
overall_s = spearmanr(all_gh, all_tm)[0]
print(f'{"ALL":<20}  {len(sec_records):5d}  {"":>8}  {"":>8}  '
      f'{overall_p:10.4f}  {overall_s:11.4f}')

by_state = defaultdict(list)
for r in sec_records: by_state[r['state']].append(r)

for st in STATE_ORDER:
    recs = by_state.get(st, [])
    if len(recs) < 5: continue
    ghs = [r['gh_mean'] for r in recs]
    tms = [r['tm_mean'] for r in recs]
    pr  = pearsonr(ghs, tms)[0]  if len(recs) >= 3 else float('nan')
    sr  = spearmanr(ghs, tms)[0] if len(recs) >= 3 else float('nan')
    print(f'{st:<20}  {len(recs):5d}  {np.mean(ghs):8.4f}  {np.mean(tms):8.4f}  '
          f'{pr:10.4f}  {sr:11.4f}')

# ── 2. within-section token-level slow correlation ───────────────────────────────
print()
print('── Within-section token-level: corr(slow_H, slow_TM) ───────────')
print(f'{"state":<20}  {"n_sec":>6}  {"mean_r":>8}  {"median_r":>9}  {"pct_pos":>8}')
print('-' * 58)

all_rs = []
for st in STATE_ORDER:
    pairs = tok_records.get(st, [])
    if not pairs: continue
    rs = []
    for gh_sec, tm_sec in pairs:
        if np.std(gh_sec) < 1e-6 or np.std(tm_sec) < 1e-6: continue
        r = pearsonr(gh_sec, tm_sec)[0]
        if not np.isnan(r): rs.append(r)
    if not rs: continue
    all_rs.extend(rs)
    print(f'{st:<20}  {len(pairs):6d}  {np.mean(rs):8.4f}  {np.median(rs):9.4f}  '
          f'{100*np.mean(np.array(rs)>0):7.1f}%')

if all_rs:
    print(f'{"ALL":<20}  {len(all_rs):6d}  {np.mean(all_rs):8.4f}  '
          f'{np.median(all_rs):9.4f}  {100*np.mean(np.array(all_rs)>0):7.1f}%')

# ── 3. compare: slow vs fast component correlation ───────────────────────────────
print()
print('── Slow vs fast component: which drives the H–TM correlation? ───')
print('   (fast = carrier oscillation, slow = pole-level drift)')

fast_rs, slow_rs = [], []
with open(DATA) as f:
    for line in f:
        d = json.loads(line)
        if d.get('model') != 'gpt-4o': continue
        top_lps = d.get('top_logprobs')
        lps     = d.get('logprobs')
        if not top_lps or len(top_lps) < 50: continue
        H_raw = np.array([token_entropy(t) for t in top_lps])
        TM    = np.array([tail_mass(t)      for t in top_lps])
        clf   = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        for sec in clf['sections']:
            s, e = sec['start'], sec['end']
            if e - s < MIN_SEC: continue
            H_sec  = H_raw[s:e]; TM_sec = TM[s:e]
            # fast: carrier oscillation
            H_fast  = fast(H_sec);  TM_fast  = fast(TM_sec)
            H_slow_ = slow(H_sec);  TM_slow_ = slow(TM_sec)
            def r(a, b):
                if np.std(a) < 1e-9 or np.std(b) < 1e-9: return float('nan')
                v = pearsonr(a, b)[0]
                return v if not np.isnan(v) else float('nan')
            rf = r(H_fast,  TM_fast)
            rs = r(H_slow_, TM_slow_)
            if not np.isnan(rf): fast_rs.append(rf)
            if not np.isnan(rs): slow_rs.append(rs)

print(f'  fast component (carrier): mean_r={np.mean(fast_rs):.4f}  '
      f'median_r={np.median(fast_rs):.4f}  n={len(fast_rs)}')
print(f'  slow component (pole):    mean_r={np.mean(slow_rs):.4f}  '
      f'median_r={np.median(slow_rs):.4f}  n={len(slow_rs)}')
