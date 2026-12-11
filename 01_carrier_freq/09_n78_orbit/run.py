"""
run.py — N7/N8 orbit analysis across EN/FR/DE/JA/ZH
carrier_freq/n78_orbit/

Computes speed, gh_mean, loops/100t per response (full response, not sections,
since N7/N8 responses are expected to be 100% wired_tight).

Also classifies each response to verify wired_tight fraction and reports
any deviation.

Comparison baselines:
  - N7/N8 EN from main corpus: speed ~0.08-0.10, gh_mean ~0.10-0.13
  - Crosslingual wired_tight (EN): speed ~0.136, gh_mean ~0.224

Usage:
    cd classifier
    python experiments/01_carrier_freq/09_n78_orbit/run.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks
from scipy.stats import kruskal, mannwhitneyu
from collections import defaultdict

ROOT = Path(__file__).parents[3]
HERE = Path(__file__).parent
OUT  = HERE / 'responses_n78.jsonl'
RES  = HERE / 'results_n78.jsonl'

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
LANGS      = ['en', 'fr', 'de', 'ja', 'zh', 'pl']

# crosslingual wired_tight baselines (from pole_signal / japanese_orbit)
# pl: no prior baseline — will show as nan
BASELINE_WT = {
    'speed':  {'en': 0.136, 'fr': 0.126, 'de': 0.125, 'ja': 0.133, 'zh': 0.141, 'pl': float('nan')},
    'gh':     {'en': 0.224, 'fr': 0.219, 'de': 0.219, 'ja': 0.244, 'zh': 0.220, 'pl': float('nan')},
    'loops':  {'en': 2.80,  'fr': 2.94,  'de': 2.70,  'ja': 2.89,  'zh': 2.77,  'pl': float('nan')},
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

print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

if not OUT.exists():
    print(f'{OUT} not found — run harvest_n78.py first')
    sys.exit(1)

records = []
with open(OUT) as f:
    for line in f:
        d = json.loads(line)
        top_lps = d.get('top_logprobs')
        lps     = d.get('logprobs')
        if not top_lps or len(top_lps) < 20: continue

        H_raw = np.array([token_entropy(t) for t in top_lps])
        m     = compute_metrics(H_raw)

        # classify to get wired_tight fraction
        clf = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        state_tok = defaultdict(int)
        for sec in clf['sections']:
            state_tok[sec['state_name']] += sec['end'] - sec['start']
        total = sum(state_tok.values()) or 1
        wt_frac = state_tok.get('wired_tight', 0) / total

        rec = {
            'uid':      d['uid'],
            'language': d['language'],
            'index':    d['index'],
            'n_tokens': d['n_tokens'],
            'wt_frac':  wt_frac,
            **m,
        }
        records.append(rec)

with open(RES, 'w') as f:
    for r in records:
        f.write(json.dumps(r) + '\n')
print(f'Written: {RES}  ({len(records)} records)\n')

# ── report ────────────────────────────────────────────────────────────────────
by_lang = defaultdict(list)
for r in records:
    by_lang[r['language']].append(r)

langs_present = [l for l in LANGS if by_lang[l]]

def nm(recs, k): return float(np.mean([r[k] for r in recs])) if recs else float('nan')
def kw_p(groups):
    non_empty = [g for g in groups if len(g) >= 3]
    if len(non_empty) < 2: return float('nan')
    _, p = kruskal(*non_empty)
    return p

# wired_tight fraction
print('── wired_tight fraction by language ────────────────────────────────────')
print(f'{"lang":<6}  {"n":>4}  {"wt_frac":>8}  {"mean_H":>7}  {"n_tokens":>9}')
print('-' * 45)
for lang in langs_present:
    recs = by_lang[lang]
    print(f'{lang:<6}  {len(recs):>4}  {nm(recs,"wt_frac"):>8.4f}  '
          f'{nm(recs,"mean_H"):>7.4f}  {nm(recs,"n_tokens"):>9.1f}')
print()

# main metrics table
for metric, key in [('Orbital speed', 'speed_mean'),
                    ('Pole location gh_mean', 'gh_mean'),
                    ('loops/100t', 'loops100')]:
    print(f'── {metric} ───────────────────────────────────────────────────────')
    header = f'{"lang":<6}  {"N7/N8":>8}  {"WT_baseline":>12}'
    print(header)
    print('-' * 32)
    vals_for_kw = []
    for lang in langs_present:
        recs = by_lang[lang]
        v    = nm(recs, key)
        bkey = {'speed_mean': 'speed', 'gh_mean': 'gh', 'loops100': 'loops'}[key]
        base = BASELINE_WT[bkey].get(lang, float('nan'))
        vals_for_kw.append([r[key] for r in recs])
        print(f'{lang:<6}  {v:>8.4f}  {base:>12.4f}')
    # KW across languages
    p = kw_p(vals_for_kw)
    p_str = f'{p:.4f}' if not np.isnan(p) else '—'
    print(f'  KW p = {p_str}')
    print()

# pairwise EN vs others for speed
print('── Speed: EN vs each language (Mann-Whitney) ───────────────────────────')
en_speed = [r['speed_mean'] for r in by_lang.get('en', [])]
for lang in langs_present:
    if lang == 'en': continue
    other = [r['speed_mean'] for r in by_lang[lang]]
    if len(en_speed) < 3 or len(other) < 3: continue
    _, p = mannwhitneyu(en_speed, other, alternative='two-sided')
    print(f'  EN vs {lang}: p = {p:.4f}  '
          f'(EN mean={np.mean(en_speed):.4f}, {lang} mean={np.mean(other):.4f})')
