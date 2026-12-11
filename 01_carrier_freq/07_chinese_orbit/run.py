"""
run.py — Chinese orbit analysis
carrier_freq/chinese_orbit/

Computes orbital speed, carrier frequency, and pole location per section for
Chinese responses, and compares to EN/FR/DE/JA/ZH.

Usage:
    cd classifier
    python experiments/01_carrier_freq/07_chinese_orbit/run.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks
from scipy.stats import kruskal
from collections import defaultdict

ROOT  = Path(__file__).parents[3]
HERE  = Path(__file__).parent
CROSS = ROOT / 'experiments/01_carrier_freq/02_crosslingual/responses_crosslingual.jsonl'
JA    = ROOT / 'experiments/01_carrier_freq/06_japanese_orbit/responses_japanese.jsonl'
ZH    = HERE / 'responses_chinese.jsonl'
OUT   = HERE / 'results_chinese.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from trajectory_clf import TrajectoryClassifier
import torch

SIGMA_H     = 4
T_C         = 33.3
SG_WINDOW   = 11
SG_ORDER    = 3
MIN_SEC     = 20
CLF_TEMP    = 2.0
PROMINENCE  = 0.05
STATE_ORDER = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']
LANGS       = ['en', 'fr', 'de', 'ja', 'zh']

def load_nn():
    nn = CombinedPrototypeClassifier(2, temperature=CLF_TEMP)
    nn.load_state_dict(torch.load(ROOT / 'model/checkpoints_binary/best.pt', map_location='cpu'))
    nn.eval()
    return nn

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def compute_signals(H_raw):
    H_s   = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    vel   = np.gradient(H_s)
    n     = len(H_s)
    w     = SG_WINDOW if n >= SG_WINDOW else (n if n % 2 == 1 else max(n-1, 3))
    accel = savgol_filter(H_s, w, SG_ORDER, deriv=2, delta=1.0)
    speed = np.sqrt(vel**2 + (accel * T_C)**2)
    gh    = gaussian_filter1d(H_s, sigma=T_C / 2)
    speed_slow = gaussian_filter1d(speed, sigma=T_C / 2)
    loops_per100 = len(find_peaks(H_s, prominence=PROMINENCE)[0]) / len(H_s) * 100
    return gh, speed_slow, loops_per100, H_s

def process_file(path, nn_model, traj_clf, lang):
    records = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if d.get('language') != lang: continue
            top_lps = d.get('top_logprobs')
            lps     = d.get('logprobs')
            if not top_lps or len(top_lps) < 20: continue
            clf   = traj_clf.classify(lps, top_lps, nn_model=nn_model)
            H_raw = np.array([token_entropy(t) for t in top_lps])
            gh, spd, l100, H_s = compute_signals(H_raw)
            for sec in clf['sections']:
                s, e = sec['start'], sec['end']
                if e - s < MIN_SEC: continue
                sec_H  = H_raw[s:e]
                sec_l  = len(find_peaks(gaussian_filter1d(sec_H, SIGMA_H),
                                        prominence=PROMINENCE)[0]) / (e-s) * 100
                records.append({
                    'origin_uid':  d.get('origin_uid', d.get('uid','')),
                    'language':    lang,
                    'state':       sec['state_name'],
                    'n_tokens':    d.get('n_tokens', len(top_lps)),
                    'gh_mean':     float(np.mean(gh[s:e])),
                    'speed_mean':  float(np.mean(spd[s:e])),
                    'loops100':    float(sec_l),
                    'sec_len':     e - s,
                })
    return records

print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

all_records = []
for lang in ['en', 'fr', 'de']:
    recs = process_file(CROSS, nn_model, traj_clf, lang)
    all_records.extend(recs)
    print(f'{lang}: {len(recs)} sections')

if JA.exists():
    recs = process_file(JA, nn_model, traj_clf, 'ja')
    all_records.extend(recs)
    print(f'ja: {len(recs)} sections')
else:
    print('responses_japanese.jsonl not found — run harvest_japanese.py first')

if ZH.exists():
    recs = process_file(ZH, nn_model, traj_clf, 'zh')
    all_records.extend(recs)
    print(f'zh: {len(recs)} sections')
else:
    print('responses_chinese.jsonl not found — run harvest_chinese.py first')

with open(OUT, 'w') as f:
    for r in all_records:
        f.write(json.dumps(r) + '\n')
print(f'\nWritten: {OUT}\n')

# ── report ───────────────────────────────────────────────────────────────────────
by_state_lang = defaultdict(lambda: defaultdict(list))
for r in all_records:
    by_state_lang[r['state']][r['language']].append(r)

def nm(recs, k): return float(np.mean([r[k] for r in recs])) if recs else float('nan')
def kw_p(groups):
    non_empty = [g for g in groups if len(g) >= 3]
    if len(non_empty) < 2: return float('nan')
    _, p = kruskal(*[[r for r in g] for g in non_empty])
    return p

langs_present = [l for l in LANGS if any(r['language'] == l for r in all_records)]

for metric, key in [('Orbital speed', 'speed_mean'),
                    ('Pole location gh_mean', 'gh_mean'),
                    ('loops/100t', 'loops100')]:
    print(f'── {metric} by state × language ────────────────────────────────')
    print(f'{"state":<20}  ' + '  '.join(f'{l:>7}' for l in langs_present) + '  KW_p')
    print('-' * (22 + 9 * len(langs_present) + 6))
    for st in STATE_ORDER:
        ld = by_state_lang.get(st, {})
        cells = [nm(ld.get(l, []), key) for l in langs_present]
        groups = [[r[key] for r in ld.get(l, [])] for l in langs_present]
        p = kw_p(groups)
        vals = '  '.join(f'{c:7.4f}' if not np.isnan(c) else '      —' for c in cells)
        p_str = f'{p:.3f}' if not np.isnan(p) else '  —  '
        print(f'{st:<20}  {vals}  {p_str}')
    print()

# response-level n_tokens comparison
print('── Response length by language ──────────────────────────────────')
by_lang_resp = defaultdict(list)
seen = set()
for r in all_records:
    key = (r['origin_uid'], r['language'])
    if key not in seen:
        by_lang_resp[r['language']].append(r['n_tokens'])
        seen.add(key)
for lang in langs_present:
    vals = by_lang_resp[lang]
    if vals:
        print(f'  {lang}: n={len(vals):3d}  mean_tokens={np.mean(vals):.1f}  '
              f'median={np.median(vals):.0f}')
