"""
run.py — carrier frequency experiment
classifier/experiments/01_carrier_freq/

For each GPT-4o record in responses_consolidated.jsonl:
  1. Segment using H-based boundary detection (sigma=8, theta=0.15, tau=15)
  2. Assign section states via k=4 centroids (trajectory_artifacts.json)
  3. Assign response-level regime via trajectory classifier log-likelihood
  4. Compute loops/100t (sigma=4, prominence=0.05) per section

Writes results.jsonl (one record per section) and prints summary tables.
"""

import json, sys, numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import kruskal
from collections import defaultdict

ROOT     = Path(__file__).parents[2]           # classifier/
EXP_ROOT = Path(__file__).parent
DATA     = ROOT / 'data/responses_consolidated.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from preprocess import make_digest
from trajectory_clf import TrajectoryClassifier
import torch, torch.nn.functional as F

SIGMA_CLF  = 4       # loop-count smoothing
PROMINENCE = 0.05
NN_WINDOW  = 50
NN_STRIDE  = 10
CLF_TEMP   = 2.0


def load_nn():
    nn = CombinedPrototypeClassifier(2, temperature=CLF_TEMP)
    nn.load_state_dict(torch.load(ROOT / 'model/checkpoints_binary/best.pt',
                                  map_location='cpu'))
    nn.eval()
    return nn


def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())


def section_loops(top_lps_section):
    """loops/100t for a slice of top_logprobs."""
    n = len(top_lps_section)
    if n < 10:
        return 0.0, 0
    H = gaussian_filter1d([token_entropy(t) for t in top_lps_section],
                          sigma=SIGMA_CLF)
    peaks, _ = find_peaks(H, prominence=PROMINENCE)
    return len(peaks) / n * 100, len(peaks)


print('Loading NN classifier...')
nn_model = load_nn()
traj_clf  = TrajectoryClassifier()

print('Processing GPT-4o records...')
results = []
n_skipped = 0

with open(DATA) as f:
    for line in f:
        d = json.loads(line)
        if d.get('model') != 'gpt-4o':
            continue
        lps     = d['logprobs']
        top_lps = d['top_logprobs']
        if not top_lps or len(top_lps) < 50:
            n_skipped += 1
            continue

        clf = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        regime  = clf['label']
        sections = clf['sections']

        for sec in sections:
            s, e = sec['start'], sec['end']
            lpt, n_loops = section_loops(top_lps[s:e])
            results.append({
                'uid':        d['uid'],
                'regime':     regime,
                'state':      sec['state_name'],
                'start':      s,
                'end':        e,
                'duration':   e - s,
                'loops_per100': lpt,
                'n_loops':    n_loops,
                'mean_H':     sec['mean_H'],
                'mean_nn_p':  sec['mean_nn_p'],
            })

print(f'Done. {len(results)} sections from {sum(1 for r in results if r["start"]==0)} responses'
      f'  ({n_skipped} skipped)\n')

# write jsonl
out = EXP_ROOT / 'results.jsonl'
with open(out, 'w') as f:
    for r in results:
        f.write(json.dumps(r) + '\n')
print(f'Written: {out}\n')

# ── Summary tables ────────────────────────────────────────────────────────────

def stats(vals):
    v = np.array(vals)
    return len(v), np.median(v), v.mean(), v.std()

STATE_ORDER  = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']
REGIME_ORDER = ['reasoning', 'bullshit', 'filler']

by_state  = defaultdict(list)
by_regime = defaultdict(list)

for r in results:
    by_state[r['state']].append(r['loops_per100'])
    by_regime[r['regime']].append(r['loops_per100'])

print('── loops/100t by section state ──────────────────────────────────')
print(f'{"state":<20s}  {"n":>5}  {"median":>7}  {"mean":>7}  {"std":>7}')
print('-' * 55)
state_groups = []
for st in STATE_ORDER:
    if st not in by_state: continue
    n, med, mn, sd = stats(by_state[st])
    state_groups.append(by_state[st])
    print(f'{st:<20s}  {n:5d}  {med:7.3f}  {mn:7.3f}  {sd:7.3f}')
if len(state_groups) >= 2:
    H, p = kruskal(*state_groups)
    print(f'Kruskal-Wallis H={H:.3f}  p={p:.4g}')

print()
print('── loops/100t by response regime ────────────────────────────────')
print(f'{"regime":<12s}  {"n":>5}  {"median":>7}  {"mean":>7}  {"std":>7}')
print('-' * 48)
regime_groups = []
for rg in REGIME_ORDER:
    if rg not in by_regime: continue
    n, med, mn, sd = stats(by_regime[rg])
    regime_groups.append(by_regime[rg])
    print(f'{rg:<12s}  {n:5d}  {med:7.3f}  {mn:7.3f}  {sd:7.3f}')
if len(regime_groups) >= 2:
    H, p = kruskal(*regime_groups)
    print(f'Kruskal-Wallis H={H:.3f}  p={p:.4g}')

print()
print('── loops/100t by state × regime (medians) ───────────────────────')
by_state_regime = defaultdict(list)
for r in results:
    by_state_regime[(r['state'], r['regime'])].append(r['loops_per100'])

header = f'{"state":<20s}' + ''.join(f'  {rg:>10s}' for rg in REGIME_ORDER)
print(header)
print('-' * (20 + 13 * len(REGIME_ORDER)))
for st in STATE_ORDER:
    row = f'{st:<20s}'
    for rg in REGIME_ORDER:
        vals = by_state_regime.get((st, rg), [])
        row += f'  {np.median(vals):10.3f}' if vals else f'  {"—":>10s}'
    print(row)
