"""
run.py — carrier frequency vs temperature analysis
classifier/experiments/01_carrier_freq/03_freq_vs_temp/

Reads responses.jsonl, segments, classifies, computes loops/100t per section.
Reports by state × temperature × model.

Usage:
    cd classifier
    python experiments/01_carrier_freq/03_freq_vs_temp/run.py
"""

import json, sys, numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import kruskal, spearmanr
from collections import defaultdict

ROOT = Path(__file__).parents[3]
HERE = Path(__file__).parent
DATA = HERE / 'responses.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from preprocess import make_digest
from trajectory_clf import TrajectoryClassifier
import torch, torch.nn.functional as F

SIGMA_CLF    = 4
PROMINENCE   = 0.05
CLF_TEMP     = 2.0
TEMPERATURES = [0.3, 0.5, 0.7, 0.9, 1.1, 1.3]
MODELS       = ['gpt-4o', 'gemini-2.5-flash']
STATE_ORDER  = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']
PROMPT_KEYS  = ['perpetuity', 'action_pot', 'forecasting']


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


print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

results   = []
n_skipped = 0

with open(DATA) as f:
    for line in f:
        d = json.loads(line)
        lps     = d['logprobs']
        top_lps = d['top_logprobs']
        if not top_lps or len(top_lps) < 50:
            n_skipped += 1
            continue

        clf      = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        sections = clf['sections']

        for sec in sections:
            s, e = sec['start'], sec['end']
            lpt, n_loops = section_loops(top_lps[s:e])
            results.append({
                'uid':          d['uid'],
                'prompt_key':   d['prompt_key'],
                'model':        d['model'],
                'temperature':  d['temperature'],
                'run':          d['run'],
                'regime':       clf['label'],
                'state':        sec['state_name'],
                'duration':     e - s,
                'loops_per100': lpt,
                'mean_H':       sec['mean_H'],
            })

print(f'{len(results)} sections from {len(results)//5:.0f} responses  '
      f'({n_skipped} skipped)\n')

out = HERE / 'results.jsonl'
with open(out, 'w') as f:
    for r in results:
        f.write(json.dumps(r) + '\n')

# ── helpers ───────────────────────────────────────────────────────────────────
def med(vals):
    return np.median(vals) if vals else float('nan')

by_stm  = defaultdict(list)   # (state, temp, model)
by_tm   = defaultdict(list)   # (temp, model)
by_st   = defaultdict(list)   # (state, temp)  pooled models

for r in results:
    by_stm[(r['state'], r['temperature'], r['model'])].append(r['loops_per100'])
    by_tm[(r['temperature'], r['model'])].append(r['loops_per100'])
    by_st[(r['state'], r['temperature'])].append(r['loops_per100'])

# ── Table 1: response-level by temperature × model ───────────────────────────
print('── loops/100t by temperature × model (response level) ───────────')
header = f'{"T":>5}' + ''.join(f'  {m[:8]:>10}' for m in MODELS)
print(header)
print('-' * (5 + 13 * len(MODELS)))
for temp in TEMPERATURES:
    row = f'{temp:5.1f}'
    for model in MODELS:
        vals = by_tm.get((temp, model), [])
        row += f'  {med(vals):10.3f}' if vals else f'  {"—":>10}'
    print(row)

# ── Table 2: state × temperature, each model ─────────────────────────────────
for model in MODELS:
    print(f'\n── loops/100t by state × temperature  [{model}] ────────────')
    header = f'{"state":<20}' + ''.join(f'  {t:>5.1f}' for t in TEMPERATURES)
    print(header)
    print('-' * (20 + 8 * len(TEMPERATURES)))
    for st in STATE_ORDER:
        row = f'{st:<20}'
        vals_all = []
        for temp in TEMPERATURES:
            vals = by_stm.get((st, temp, model), [])
            row += f'  {med(vals):5.3f}' if vals else f'  {"—":>5}'
            vals_all.extend(vals)
        print(row)

# ── Table 3: state mix by temperature × model ────────────────────────────────
by_count = defaultdict(lambda: defaultdict(int))
totals   = defaultdict(int)
for r in results:
    by_count[(r['model'], r['temperature'])][r['state']] += 1
    totals[(r['model'], r['temperature'])] += 1

for model in MODELS:
    print(f'\n── State mix (% sections) by temperature  [{model}] ─────────')
    header = f'{"state":<20}' + ''.join(f'  {t:>5.1f}' for t in TEMPERATURES)
    print(header)
    print('-' * (20 + 8 * len(TEMPERATURES)))
    for st in STATE_ORDER:
        row = f'{st:<20}'
        for temp in TEMPERATURES:
            tot = totals.get((model, temp), 0)
            n   = by_count[(model, temp)].get(st, 0)
            row += f'  {n/tot*100:4.0f}%' if tot else f'  {"—":>5}'
        print(row)

# ── Spearman corr: loops/100t vs temperature within each state ───────────────
print('\n── Spearman corr(T, loops/100t) within state (pooled models) ───')
print(f'{"state":<20}  {"rho":>6}  {"p":>8}  {"n":>5}')
print('-' * 46)
for st in STATE_ORDER:
    T_vals = []
    L_vals = []
    for temp in TEMPERATURES:
        for model in MODELS:
            vals = by_stm.get((st, temp, model), [])
            T_vals.extend([temp] * len(vals))
            L_vals.extend(vals)
    if len(T_vals) < 6:
        print(f'{st:<20}  insufficient data')
        continue
    rho, p = spearmanr(T_vals, L_vals)
    sig = '  *' if p < 0.05 else ''
    print(f'{st:<20}  {rho:6.3f}  {p:8.4f}  {len(T_vals):5d}{sig}')
