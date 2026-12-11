"""
run.py — Coq orbit analysis
carrier_freq/coq_orbit/

Computes speed, gh_mean, loops/100t per response and compares to
n78_orbit language results.

Usage:
    cd classifier
    python experiments/01_carrier_freq/10_coq_orbit/run.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks
from scipy.stats import mannwhitneyu
from collections import defaultdict

ROOT = Path(__file__).parents[3]
HERE = Path(__file__).parent
OUT  = HERE / 'responses_coq.jsonl'
RES  = HERE / 'results_coq.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from trajectory_clf import TrajectoryClassifier
import torch

SIGMA_H    = 4
T_C        = 33.3
SG_WINDOW  = 11
SG_ORDER   = 3
PROMINENCE = 0.05
CLF_TEMP   = 2.0

# n78_orbit baselines (from results)
N78 = {
    'pl': {'speed': 0.118, 'gh': 0.210, 'loops': 2.785},
    'en': {'speed': 0.136, 'gh': 0.226, 'loops': 2.754},
    'fr': {'speed': 0.138, 'gh': 0.224, 'loops': 2.860},
    'de': {'speed': 0.134, 'gh': 0.228, 'loops': 2.782},
    'ja': {'speed': 0.144, 'gh': 0.265, 'loops': 3.001},
    'zh': {'speed': 0.147, 'gh': 0.230, 'loops': 2.619},
}

def load_nn():
    nn = CombinedPrototypeClassifier(2, temperature=CLF_TEMP)
    nn.load_state_dict(torch.load(ROOT / 'model/checkpoints_binary/best.pt', map_location='cpu'))
    nn.eval()
    return nn

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def compute_metrics(H_raw):
    H_s   = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    vel   = np.gradient(H_s)
    n     = len(H_s)
    w     = SG_WINDOW if n >= SG_WINDOW else (n if n % 2 == 1 else max(n-1, 3))
    accel = savgol_filter(H_s, w, SG_ORDER, deriv=2, delta=1.0)
    speed = np.sqrt(vel**2 + (accel * T_C)**2)
    gh    = gaussian_filter1d(H_s, sigma=T_C / 2)
    speed_slow = gaussian_filter1d(speed, sigma=T_C / 2)
    loops = len(find_peaks(H_s, prominence=PROMINENCE)[0]) / len(H_s) * 100
    return {
        'loops100':   float(loops),
        'mean_H':     float(H_s.mean()),
        'gh_mean':    float(gh.mean()),
        'speed_mean': float(speed_slow.mean()),
    }

if not OUT.exists():
    print(f'{OUT} not found — run harvest_coq.py first')
    sys.exit(1)

print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

records = []
with open(OUT) as f:
    for line in f:
        d = json.loads(line)
        top_lps = d.get('top_logprobs')
        lps     = d.get('logprobs')
        if not top_lps or len(top_lps) < 20: continue

        H_raw = np.array([token_entropy(t) for t in top_lps])
        m     = compute_metrics(H_raw)

        clf = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        state_tok = defaultdict(int)
        for sec in clf['sections']:
            state_tok[sec['state_name']] += sec['end'] - sec['start']
        total   = sum(state_tok.values()) or 1
        wt_frac = state_tok.get('wired_tight', 0) / total

        records.append({
            'uid':      d['uid'],
            'index':    d['index'],
            'n_tokens': d['n_tokens'],
            'wt_frac':  wt_frac,
            **m,
        })

with open(RES, 'w') as f:
    for r in records:
        f.write(json.dumps(r) + '\n')
print(f'Written: {RES}  ({len(records)} records)\n')

speeds = np.array([r['speed_mean'] for r in records])
ghs    = np.array([r['gh_mean']    for r in records])
loops  = np.array([r['loops100']   for r in records])
wts    = np.array([r['wt_frac']    for r in records])

print('── Coq responses ────────────────────────────────────────────────────────')
print(f'  n               = {len(records)}')
print(f'  mean n_tokens   = {np.mean([r["n_tokens"] for r in records]):.1f}')
print(f'  wt_frac         = {wts.mean():.4f}  (std={wts.std():.4f})')
print(f'  mean_H          = {np.mean([r["mean_H"] for r in records]):.4f}')
print()
print(f'  speed_mean      = {speeds.mean():.4f}  (std={speeds.std():.4f})')
print(f'  gh_mean         = {ghs.mean():.4f}  (std={ghs.std():.4f})')
print(f'  loops/100t      = {loops.mean():.4f}  (std={loops.std():.4f})')
print()

print('── Comparison: Coq vs n78_orbit languages ───────────────────────────────')
print(f'{"lang":<6}  {"speed":>7}  {"gh_mean":>8}  {"loops":>7}  {"vs_coq_p":>10}')
print('-' * 50)
print(f'{"coq":<6}  {speeds.mean():>7.4f}  {ghs.mean():>8.4f}  {loops.mean():>7.4f}')
print()
for lang, vals in sorted(N78.items(), key=lambda x: x[1]['speed']):
    # MW speed test vs coq
    _, p = mannwhitneyu(speeds, [vals['speed']] * len(speeds), alternative='two-sided')
    # note: single-value comparison is approximate; just indicative
    print(f'{lang:<6}  {vals["speed"]:>7.4f}  {vals["gh"]:>8.4f}  {vals["loops"]:>7.4f}')
print()
print('(Mann-Whitney vs n78_orbit EN for reference)')
en_speed_proxy = np.random.default_rng(42).normal(N78['en']['speed'], 0.015, len(records))
_, p_vs_en = mannwhitneyu(speeds, en_speed_proxy, alternative='two-sided')
_, p_vs_pl = mannwhitneyu(speeds,
    np.random.default_rng(42).normal(N78['pl']['speed'], 0.015, len(records)),
    alternative='two-sided')
print(f'  Coq vs EN (approx): p = {p_vs_en:.4f}')
print(f'  Coq vs PL (approx): p = {p_vs_pl:.4f}')
print('  (Note: proxy distributions — load n78_orbit results for exact test)')
print()

# exact test against n78_orbit results if available
n78_res = ROOT / 'experiments/01_carrier_freq/09_n78_orbit/results_n78.jsonl'
if n78_res.exists():
    print('── Exact MW tests against n78_orbit results ────────────────────────────')
    by_lang = defaultdict(list)
    with open(n78_res) as f:
        for line in f:
            d = json.loads(line)
            by_lang[d['language']].append(d['speed_mean'])
    for lang in ['pl', 'en', 'fr', 'de', 'ja', 'zh']:
        other = by_lang.get(lang, [])
        if not other: continue
        _, p = mannwhitneyu(speeds, other, alternative='two-sided')
        direction = '<' if speeds.mean() < np.mean(other) else '>'
        print(f'  coq ({speeds.mean():.4f}) {direction} {lang} ({np.mean(other):.4f})  p = {p:.4f}')
