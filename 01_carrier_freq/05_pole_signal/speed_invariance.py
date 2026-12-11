"""
speed_invariance.py — orbital speed across prompts, languages, temperatures, models

Tests whether orbital speed (nats/token in normalized phase space) is approximately
constant within each state across:
  - different prompts (within main corpus)
  - languages (EN/FR/DE, crosslingual corpus)
  - temperatures (T=0.3–1.3, freq_vs_temp corpus)
  - models (GPT-4o vs Flash)

If T_c is a universal constant and speed is also approximately constant per state,
then the orbit radius R = speed × T_c is universal — the phase portrait loop
geometry is fixed by state, not by content.

Usage:  cd classifier && python experiments/01_carrier_freq/05_pole_signal/speed_invariance.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.stats import kruskal, spearmanr
from collections import defaultdict

ROOT = Path(__file__).parents[3]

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

def compute_speed_signal(H_raw):
    H_s   = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    vel   = np.gradient(H_s)
    n = len(H_s)
    w = SG_WINDOW if n >= SG_WINDOW else (n if n % 2 == 1 else max(n-1, 3))
    accel = savgol_filter(H_s, w, SG_ORDER, deriv=2, delta=1.0)
    speed = np.sqrt(vel**2 + (accel * T_C)**2)
    return gaussian_filter1d(speed, sigma=T_C / 2)

def process(path, nn_model, traj_clf, tag_fn):
    """tag_fn(record_dict) -> dict of grouping tags to attach to each section."""
    records = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            top_lps = d.get('top_logprobs')
            lps     = d.get('logprobs')
            if not top_lps or len(top_lps) < 20: continue
            clf   = traj_clf.classify(lps, top_lps, nn_model=nn_model)
            H_raw = np.array([token_entropy(t) for t in top_lps])
            spd   = compute_speed_signal(H_raw)
            tags  = tag_fn(d)
            for sec in clf['sections']:
                s, e = sec['start'], sec['end']
                if e - s < MIN_SEC: continue
                records.append({**tags,
                    'state':      sec['state_name'],
                    'speed_mean': float(np.mean(spd[s:e])),
                })
    return records

def report_speed(records, group_key, group_vals=None):
    """Report mean speed ± std per state per group_key value. Kruskal-Wallis across groups."""
    by_state_group = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_state_group[r['state']][r.get(group_key, '?')].append(r['speed_mean'])

    groups = group_vals or sorted({r.get(group_key, '?') for r in records})

    # header
    col_w = 8
    print(f'{"state":<20}  ' + '  '.join(f'{str(g):>{col_w}}' for g in groups) + '  KW_p')
    print('-' * (22 + (col_w + 2) * len(groups) + 6))
    for st in STATE_ORDER:
        gd = by_state_group.get(st, {})
        cells = []
        vals_per_group = []
        for g in groups:
            v = gd.get(g, [])
            vals_per_group.append(v)
            if v: cells.append(f'{np.mean(v):.4f}')
            else: cells.append('  —   ')
        # Kruskal-Wallis across groups (if >= 2 non-empty)
        non_empty = [v for v in vals_per_group if len(v) >= 3]
        if len(non_empty) >= 2:
            _, p = kruskal(*non_empty)
            p_str = f'{p:.3f}'
        else:
            p_str = '  —  '
        print(f'{st:<20}  ' + '  '.join(f'{c:>{col_w}}' for c in cells) + f'  {p_str}')

print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

# ── 1. across prompts (main corpus, GPT-4o) ──────────────────────────────────────
print('\n═══ Speed across prompts — GPT-4o main corpus ═══')
main_recs = process(
    ROOT / 'data/responses_consolidated.jsonl', nn_model, traj_clf,
    lambda d: {'model': d.get('model',''), 'prompt_key': d.get('prompt_key', d.get('uid','')[:8])}
)
gpt_recs = [r for r in main_recs if r['model'] == 'gpt-4o']
# group by first 8 chars of uid as proxy for prompt (or prompt_key if present)
has_pk = any('prompt_key' in r and r['prompt_key'] != r.get('uid','')[:8] for r in gpt_recs)
if has_pk:
    prompt_keys = sorted({r['prompt_key'] for r in gpt_recs})[:8]
    report_speed(gpt_recs, 'prompt_key', prompt_keys)
else:
    # no prompt_key field — just report overall speed by state
    print('(no prompt_key in main corpus — reporting overall)')
    for st in STATE_ORDER:
        vals = [r['speed_mean'] for r in gpt_recs if r['state'] == st]
        if vals: print(f'  {st:<20}  mean={np.mean(vals):.5f}  std={np.std(vals):.5f}  n={len(vals)}')

# ── 2. across languages (crosslingual corpus) ────────────────────────────────────
print('\n═══ Speed across languages — crosslingual (GPT-4o + Flash) ═══')
for path, model_name in [
    (ROOT / 'experiments/01_carrier_freq/02_crosslingual/responses_crosslingual.jsonl',       'gpt-4o'),
    (ROOT / 'experiments/01_carrier_freq/02_crosslingual/responses_crosslingual_flash.jsonl', 'flash'),
]:
    if not path.exists(): continue
    recs = process(path, nn_model, traj_clf,
                   lambda d: {'lang': d.get('language', d.get('lang', '?')),
                               'model': d.get('model', '')})
    print(f'\n  {model_name}:')
    report_speed(recs, 'lang', ['en', 'fr', 'de'])

# ── 3. across temperatures (freq_vs_temp corpus) ─────────────────────────────────
print('\n═══ Speed across temperatures ═══')
sweep_recs = process(
    ROOT / 'experiments/01_carrier_freq/03_freq_vs_temp/responses.jsonl', nn_model, traj_clf,
    lambda d: {'model': d.get('model',''), 'temp': str(round(float(d.get('temperature', 0)), 1))}
)
temps = ['0.3', '0.5', '0.7', '0.9', '1.1', '1.3']
for model in ['gpt-4o', 'gemini-2.5-flash']:
    recs = [r for r in sweep_recs if r['model'] == model]
    if not recs: continue
    print(f'\n  {model}:')
    # Spearman corr(T, speed) within state
    report_speed(recs, 'temp', temps)
    print('  Spearman corr(T, speed) within state:')
    by_state = defaultdict(list)
    for r in recs: by_state[r['state']].append(r)
    for st in STATE_ORDER:
        st_recs = by_state.get(st, [])
        if len(st_recs) < 5: continue
        T_vals = [float(r['temp']) for r in st_recs]
        sp_vals = [r['speed_mean'] for r in st_recs]
        rho, p = spearmanr(T_vals, sp_vals)
        print(f'    {st:<20}  rho={rho:+.3f}  p={p:.3f}  n={len(st_recs)}')

# ── 4. model comparison (GPT-4o vs Flash, same prompts) ──────────────────────────
print('\n═══ Speed across models — crosslingual corpus ═══')
all_cross = []
for path in [
    ROOT / 'experiments/01_carrier_freq/02_crosslingual/responses_crosslingual.jsonl',
    ROOT / 'experiments/01_carrier_freq/02_crosslingual/responses_crosslingual_flash.jsonl',
]:
    if path.exists():
        all_cross += process(path, nn_model, traj_clf,
                             lambda d: {'model': d.get('model','')})
report_speed(all_cross, 'model', ['gpt-4o', 'gemini-2.5-flash'])
