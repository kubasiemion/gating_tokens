"""
run_crosslingual.py — carrier frequency by language
classifier/experiments/01_carrier_freq/02_crosslingual/

Reads responses_crosslingual.jsonl, runs the trajectory classifier pipeline,
computes loops/100t per section, reports by state × language.

Usage:
    cd classifier
    python experiments/01_carrier_freq/02_crosslingual/run_crosslingual.py
"""

import json, sys, numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import kruskal
from collections import defaultdict

ROOT     = Path(__file__).parents[3]
HERE     = Path(__file__).parent
DATA     = HERE / 'responses_crosslingual.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from preprocess import make_digest
from trajectory_clf import TrajectoryClassifier
import torch, torch.nn.functional as F

SIGMA_CLF  = 4
PROMINENCE = 0.05
CLF_TEMP   = 2.0
LANGUAGES  = ['en', 'fr', 'de']
STATE_ORDER  = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']
REGIME_ORDER = ['reasoning', 'bullshit', 'filler']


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
    n = len(top_lps_section)
    if n < 10:
        return 0.0, 0
    H = gaussian_filter1d([token_entropy(t) for t in top_lps_section],
                          sigma=SIGMA_CLF)
    peaks, _ = find_peaks(H, prominence=PROMINENCE)
    return len(peaks) / n * 100, len(peaks)


print('Loading NN classifier...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

print('Processing crosslingual records...')
results   = []
n_skipped = 0
by_lang_count = defaultdict(int)

with open(DATA) as f:
    for line in f:
        d = json.loads(line)
        lps     = d['logprobs']
        top_lps = d['top_logprobs']
        lang    = d['language']
        if not top_lps or len(top_lps) < 50:
            n_skipped += 1
            continue

        clf      = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        regime   = clf['label']
        sections = clf['sections']
        by_lang_count[lang] += 1

        for sec in sections:
            s, e = sec['start'], sec['end']
            lpt, n_loops = section_loops(top_lps[s:e])
            results.append({
                'uid':          d['uid'],
                'origin_uid':   d.get('origin_uid', d['uid']),
                'language':     lang,
                'regime':       regime,
                'state':        sec['state_name'],
                'start':        s,
                'end':          e,
                'duration':     e - s,
                'loops_per100': lpt,
                'n_loops':      n_loops,
                'mean_H':       sec['mean_H'],
                'mean_nn_p':    sec['mean_nn_p'],
            })

print(f'Done. {len(results)} sections from '
      f'{sum(by_lang_count.values())} responses  ({n_skipped} skipped)')
for lang, n in sorted(by_lang_count.items()):
    print(f'  {lang}: {n} responses')

out = HERE / 'results_crosslingual.jsonl'
with open(out, 'w') as f:
    for r in results:
        f.write(json.dumps(r) + '\n')
print(f'\nWritten: {out}\n')

# ── Summary tables ────────────────────────────────────────────────────────────

def stats(vals):
    v = np.array(vals)
    return len(v), np.median(v), v.mean(), v.std()

by_state_lang = defaultdict(list)
by_lang       = defaultdict(list)
by_state      = defaultdict(list)

for r in results:
    by_state_lang[(r['state'], r['language'])].append(r['loops_per100'])
    by_lang[r['language']].append(r['loops_per100'])
    by_state[r['state']].append(r['loops_per100'])

# Response-level averages
print('── loops/100t by language (response-level mix) ──────────────────')
print(f'{"lang":<6}  {"n_sec":>6}  {"median":>7}  {"mean":>7}  {"std":>7}')
print('-' * 42)
lang_groups = []
for lang in LANGUAGES:
    if lang not in by_lang: continue
    n, med, mn, sd = stats(by_lang[lang])
    lang_groups.append(by_lang[lang])
    print(f'{lang:<6}  {n:6d}  {med:7.3f}  {mn:7.3f}  {sd:7.3f}')
if len(lang_groups) >= 2:
    H, p = kruskal(*lang_groups)
    print(f'Kruskal-Wallis H={H:.3f}  p={p:.4g}')

# State-level breakdown
print()
print('── loops/100t by state (pooled across languages) ────────────────')
print(f'{"state":<20}  {"n":>5}  {"median":>7}  {"mean":>7}  {"std":>7}')
print('-' * 50)
for st in STATE_ORDER:
    if st not in by_state: continue
    n, med, mn, sd = stats(by_state[st])
    print(f'{st:<20}  {n:5d}  {med:7.3f}  {mn:7.3f}  {sd:7.3f}')

# The key table: state × language
print()
print('── loops/100t by state × language (medians) — KEY TABLE ─────────')
print(f'{"state":<20}' + ''.join(f'  {lg:>8}' for lg in LANGUAGES))
print('-' * (20 + 11 * len(LANGUAGES)))
for st in STATE_ORDER:
    row = f'{st:<20}'
    for lang in LANGUAGES:
        vals = by_state_lang.get((st, lang), [])
        if vals:
            row += f'  {np.median(vals):8.3f}'
        else:
            row += f'  {"—":>8}'
    print(row)

# Kruskal-Wallis per state across languages
print()
print('── Within-state language effect (Kruskal-Wallis) ────────────────')
for st in STATE_ORDER:
    groups = [by_state_lang.get((st, lg), []) for lg in LANGUAGES]
    groups = [g for g in groups if len(g) >= 3]
    if len(groups) < 2:
        print(f'{st:<20}  insufficient data')
        continue
    H, p = kruskal(*groups)
    sig = '  *' if p < 0.05 else ''
    print(f'{st:<20}  H={H:.3f}  p={p:.4g}{sig}')

# State mix by language — shows rhetorical convention effect
print()
print('── State mix by language (% of sections) ────────────────────────')
lang_totals = defaultdict(int)
lang_state  = defaultdict(int)
for r in results:
    lang_totals[r['language']] += 1
    lang_state[(r['language'], r['state'])] += 1

print(f'{"state":<20}' + ''.join(f'  {lg:>8}' for lg in LANGUAGES))
print('-' * (20 + 11 * len(LANGUAGES)))
for st in STATE_ORDER:
    row = f'{st:<20}'
    for lang in LANGUAGES:
        tot = lang_totals[lang]
        n   = lang_state.get((lang, st), 0)
        row += f'  {n/tot*100:7.1f}%' if tot else f'  {"—":>8}'
    print(row)
