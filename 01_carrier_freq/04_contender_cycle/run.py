"""
run.py — contender cycle analysis
classifier/experiments/01_carrier_freq/04_contender_cycle/

Tests whether per-token tail mass oscillates in phase with smoothed entropy H_s
at the carrier frequency. Uses existing GPT-4o records from responses_consolidated.jsonl.

Usage:
    cd classifier
    python experiments/01_carrier_freq/04_contender_cycle/run.py
"""

import json, sys, numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, correlate
from scipy.stats import ttest_1samp
from collections import defaultdict

ROOT = Path(__file__).parents[3]   # .../classifier/
HERE = Path(__file__).parent
DATA = ROOT / 'data/responses_consolidated.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from trajectory_clf import TrajectoryClassifier
import torch

SIGMA        = 4
PROMINENCE   = 0.05
CLF_TEMP     = 2.0
MIN_SEC_LEN  = 20
STATE_ORDER  = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']
N_SHUFFLE    = 200   # shuffles for baseline


def load_nn():
    nn = CombinedPrototypeClassifier(2, temperature=CLF_TEMP)
    nn.load_state_dict(torch.load(
        ROOT / 'model/checkpoints_binary/best.pt',
        map_location='cpu'))
    nn.eval()
    return nn


def token_entropy(top_k):
    lps = np.array(top_k, dtype=float)
    lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())


def tail_mass(top_k):
    """Probability mass NOT assigned to the top-1 token (from top-k only)."""
    lps = np.array(top_k, dtype=float)
    lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(1.0 - ps[0])


def xcorr_lag0(a, b):
    """Normalised cross-correlation at lag 0."""
    a = a - a.mean(); b = b - b.mean()
    denom = np.std(a) * np.std(b)
    if denom < 1e-9:
        return float('nan')
    return float(np.correlate(a, b, mode='valid')[0] / (len(a) * denom))


def dominant_loops_per100(signal, sigma=SIGMA, prominence=PROMINENCE):
    """loops/100t from peak-finding on smoothed signal."""
    n = len(signal)
    if n < 10:
        return float('nan')
    sm = gaussian_filter1d(signal, sigma=sigma)
    peaks, _ = find_peaks(sm, prominence=prominence)
    return len(peaks) / n * 100


print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

# ── per-section records ────────────────────────────────────────────────────────
records   = []   # one per section
n_skipped = 0
n_resp    = 0

print('Processing responses...')
with open(DATA) as f:
    for line in f:
        d = json.loads(line)
        if d.get('model', '') != 'gpt-4o':
            continue
        top_lps = d.get('top_logprobs')
        lps     = d.get('logprobs')
        if not top_lps or len(top_lps) < 50:
            n_skipped += 1
            continue

        clf      = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        sections = clf['sections']
        n_resp  += 1

        H_full  = np.array([token_entropy(t) for t in top_lps])
        TM_full = np.array([tail_mass(t)      for t in top_lps])

        for sec in sections:
            s, e = sec['start'], sec['end']
            if e - s < MIN_SEC_LEN:
                continue

            H_sec  = gaussian_filter1d(H_full[s:e],  sigma=SIGMA)
            TM_sec = gaussian_filter1d(TM_full[s:e], sigma=SIGMA)

            lag0 = xcorr_lag0(H_sec, TM_sec)

            # shuffle baseline: random phase shifts of TM
            shuffle_lag0s = []
            for _ in range(N_SHUFFLE):
                shift = np.random.randint(1, len(TM_sec))
                TM_sh = np.roll(TM_sec, shift)
                shuffle_lag0s.append(xcorr_lag0(H_sec, TM_sh))
            shuffle_mean = float(np.nanmean(shuffle_lag0s))

            records.append({
                'uid':           d['uid'],
                'state':         sec['state_name'],
                'duration':      e - s,
                'lag0_xcorr':    lag0,
                'shuffle_mean':  shuffle_mean,
                'h_loops100':    dominant_loops_per100(H_full[s:e]),
                'tm_loops100':   dominant_loops_per100(TM_full[s:e]),
                'tm_mean':       float(TM_sec.mean()),
                'tm_std':        float(TM_sec.std()),
            })

print(f'{len(records)} sections from {n_resp} responses  ({n_skipped} skipped)\n')

# ── write results ──────────────────────────────────────────────────────────────
out = HERE / 'results.jsonl'
with open(out, 'w') as f:
    for r in records:
        f.write(json.dumps(r) + '\n')
print(f'Written: {out}\n')

# ── aggregate by state ─────────────────────────────────────────────────────────
by_state = defaultdict(list)
for r in records:
    by_state[r['state']].append(r)

def nanmed(vals):
    v = [x for x in vals if not np.isnan(x)]
    return np.median(v) if v else float('nan')

def nanmean(vals):
    v = [x for x in vals if not np.isnan(x)]
    return np.mean(v) if v else float('nan')

# Table 1: lag-0 cross-correlation vs shuffle
print('── Lag-0 cross-correlation: H_s vs tail mass ────────────────────')
print(f'{"state":<20}  {"n":>5}  {"xcorr":>8}  {"shuffle":>8}  {"delta":>8}  {"p(>0)":>8}')
print('-' * 68)
for st in STATE_ORDER:
    recs = by_state.get(st, [])
    if not recs:
        print(f'{st:<20}  absent')
        continue
    xcorrs  = [r['lag0_xcorr']   for r in recs if not np.isnan(r['lag0_xcorr'])]
    shuffles = [r['shuffle_mean'] for r in recs if not np.isnan(r['shuffle_mean'])]
    if not xcorrs:
        print(f'{st:<20}  no valid sections')
        continue
    xc_mean = nanmean(xcorrs)
    sh_mean = nanmean(shuffles)
    delta   = xc_mean - sh_mean
    # one-sample t-test: is xcorr > 0?
    t, p = ttest_1samp(xcorrs, 0.0)
    sig = ' *' if p < 0.05 else ('  *' if p < 0.1 else '')
    print(f'{st:<20}  {len(xcorrs):5d}  {xc_mean:8.4f}  {sh_mean:8.4f}  '
          f'{delta:8.4f}  {p:8.4f}{sig}')

# Table 2: H loops/100t vs tail-mass loops/100t
print()
print('── loops/100t: H_s vs tail mass (do they match?) ────────────────')
print(f'{"state":<20}  {"H loops":>9}  {"TM loops":>9}  {"delta":>9}')
print('-' * 54)
for st in STATE_ORDER:
    recs = by_state.get(st, [])
    if not recs:
        continue
    h_l  = [r['h_loops100']  for r in recs if not np.isnan(r['h_loops100'])]
    tm_l = [r['tm_loops100'] for r in recs if not np.isnan(r['tm_loops100'])]
    if not h_l or not tm_l:
        continue
    h_med  = nanmed(h_l)
    tm_med = nanmed(tm_l)
    print(f'{st:<20}  {h_med:9.3f}  {tm_med:9.3f}  {tm_med-h_med:9.3f}')

# Table 3: tail mass mean and std by state (contender pool size proxy)
print()
print('── Tail mass by state (contender pool proxy) ────────────────────')
print(f'{"state":<20}  {"n":>5}  {"tm_mean":>9}  {"tm_std":>9}')
print('-' * 50)
for st in STATE_ORDER:
    recs = by_state.get(st, [])
    if not recs:
        continue
    tm_means = [r['tm_mean'] for r in recs]
    tm_stds  = [r['tm_std']  for r in recs]
    print(f'{st:<20}  {len(recs):5d}  {nanmean(tm_means):9.4f}  {nanmean(tm_stds):9.4f}')
