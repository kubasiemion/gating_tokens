"""
benchmark_temp.py — gauss_heavy classifier across temperatures and models

Calibrates per-model thresholds from the main corpus (responses_consolidated.jsonl)
using Youden J, then applies them to the temperature sweep data.

Usage:  cd classifier && python experiments/01_carrier_freq/05_pole_signal/benchmark_temp.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from collections import defaultdict
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).parents[3]
MAIN_DATA  = ROOT / 'data/responses_consolidated.jsonl'
SWEEP_DATA = ROOT / 'experiments/01_carrier_freq/03_freq_vs_temp/responses.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from trajectory_clf import TrajectoryClassifier
import torch

SIGMA_H     = 4
T_C         = 33.3
MIN_SEC     = 20
CLF_TEMP    = 2.0
STATE_ORDER = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']
COMMITTED   = {'wired_tight', 'wired_prose'}
TEMPS       = [0.3, 0.5, 0.7, 0.9, 1.1, 1.3]
MODELS      = ['gpt-4o', 'gemini-2.5-flash']

def load_nn():
    nn = CombinedPrototypeClassifier(2, temperature=CLF_TEMP)
    nn.load_state_dict(torch.load(ROOT / 'model/checkpoints_binary/best.pt', map_location='cpu'))
    nn.eval()
    return nn

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def gauss_heavy(H_raw):
    H_s = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    return gaussian_filter1d(H_s, sigma=T_C / 2)

def process_file(path, nn_model, traj_clf, model_filter=None):
    """Return list of {model, temperature, state, gh_mean, committed}."""
    records = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            model = d.get('model', '')
            if model_filter and model not in model_filter:
                continue
            top_lps = d.get('top_logprobs')
            lps     = d.get('logprobs')
            if not top_lps or len(top_lps) < 20:
                continue
            clf   = traj_clf.classify(lps, top_lps, nn_model=nn_model)
            H_raw = np.array([token_entropy(t) for t in top_lps])
            GH    = gauss_heavy(H_raw)
            temp  = d.get('temperature', None)
            for sec in clf['sections']:
                s, e = sec['start'], sec['end']
                if e - s < MIN_SEC: continue
                records.append({
                    'model':     model,
                    'temp':      temp,
                    'state':     sec['state_name'],
                    'gh_mean':   float(np.mean(GH[s:e])),
                    'committed': int(sec['state_name'] in COMMITTED),
                })
    return records

def youden_threshold(records):
    y_true = np.array([r['committed'] for r in records])
    y_gh   = np.array([r['gh_mean']   for r in records])
    if len(np.unique(y_true)) < 2:
        return float('nan'), float('nan')
    auc = roc_auc_score(y_true, -y_gh)
    fpr, tpr, thresholds = roc_curve(y_true, -y_gh)
    best = np.argmax(tpr - fpr)
    return float(-thresholds[best]), auc

# ── step 1: calibrate per-model thresholds from main corpus ─────────────────────
print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

print('Calibrating thresholds from main corpus...')
main_records = process_file(MAIN_DATA, nn_model, traj_clf, model_filter=MODELS)
main_by_model = defaultdict(list)
for r in main_records:
    main_by_model[r['model']].append(r)

thresholds = {}
for model in MODELS:
    recs = main_by_model[model]
    thr, auc = youden_threshold(recs)
    thresholds[model] = thr
    print(f'  {model:<24}  n={len(recs):4d}  threshold={thr:.4f}  AUC={auc:.4f}')

# ── step 2: compute per-model bins from main corpus means ───────────────────────
# bin edges: midpoint between consecutive state means, per model
model_bins = {}
for model in MODELS:
    recs = main_by_model[model]
    by_st = defaultdict(list)
    for r in recs: by_st[r['state']].append(r['gh_mean'])
    means = {st: np.mean(v) for st, v in by_st.items() if v}
    # sorted state means: wired_tight < wired_prose < shallow_vacuum < deep_vacuum
    ordered = [means.get(st) for st in STATE_ORDER if st in means]
    # bin edges = midpoints between consecutive means
    edges = [(ordered[i] + ordered[i+1]) / 2 for i in range(len(ordered)-1)]
    model_bins[model] = edges
    print(f'  {model} state means: ' +
          ', '.join(f'{st[:2]}={means.get(st, float("nan")):.3f}' for st in STATE_ORDER))
    print(f'  {model} bin edges: ' + ', '.join(f'{e:.3f}' for e in edges))

# ── step 3: apply to temperature sweep ──────────────────────────────────────────
print('\nProcessing temperature sweep...')
sweep_records = process_file(SWEEP_DATA, nn_model, traj_clf, model_filter=MODELS)
cell = defaultdict(list)
for r in sweep_records:
    cell[(r['model'], r['temp'])].append(r)
total = sum(len(v) for v in cell.values())
print(f'{total} sections\n')

# ── AUC by model × temperature ───────────────────────────────────────────────────
print('── AUC by model × temperature ───────────────────────────────────────────')
print(f'{"model":<24}  ' + '  '.join(f'T={t}' for t in TEMPS))
print('-' * 82)
for model in MODELS:
    aucs = []
    for t in TEMPS:
        recs = cell.get((model, t), [])
        if len(recs) < 5 or len(set(r['committed'] for r in recs)) < 2:
            aucs.append('  —  '); continue
        auc = roc_auc_score([r['committed'] for r in recs], [-r['gh_mean'] for r in recs])
        aucs.append(f'{auc:.3f}')
    print(f'{model:<24}  ' + '  '.join(f'{a:>5}' for a in aucs))

# ── per-state accuracy by T ──────────────────────────────────────────────────────
for model in MODELS:
    thr = thresholds[model]
    print(f'\n── {model} (thr={thr:.3f}): committed% (centroid | gauss_heavy) by T ──')
    print(f'{"state":<20}  ' + '  '.join(f'T={t}' for t in TEMPS))
    print('-' * 72)
    for st in STATE_ORDER:
        row = []
        for t in TEMPS:
            recs = [r for r in cell.get((model, t), []) if r['state'] == st]
            if not recs: row.append('—/—'); continue
            cent = 100 * np.mean([r['committed'] for r in recs])
            gh   = 100 * np.mean([r['gh_mean'] <= thr for r in recs])
            row.append(f'{cent:.0f}/{gh:.0f}')
        print(f'{st:<20}  ' + '  '.join(f'{v:>7}' for v in row))
    print('  (centroid% / gauss_heavy%)')

# ── state-mix by T: centroid vs gauss_heavy bins ─────────────────────────────────
for model in MODELS:
    edges = model_bins[model]
    thr   = thresholds[model]
    print(f'\n── {model}: state-mix by T  (centroid | gauss_heavy)  bins={[f"{e:.2f}" for e in edges]} ──')
    print(f'{"T":>4}  ' + '  '.join(f'{st[:6]:>10}' for st in STATE_ORDER))
    print('-' * 60)
    for t in TEMPS:
        recs = cell.get((model, t), [])
        if not recs: continue
        n  = len(recs)
        gh_vals = np.array([r['gh_mean'] for r in recs])
        # centroid counts
        c_pcts = [100 * sum(1 for r in recs if r['state'] == st) / n for st in STATE_ORDER]
        # gauss_heavy bin counts using per-model edges
        def bin_pct(vals, edges, i):
            if i == 0:             return 100 * np.mean(vals < edges[0])
            elif i == len(edges):  return 100 * np.mean(vals >= edges[-1])
            else:                  return 100 * np.mean((vals >= edges[i-1]) & (vals < edges[i]))
        n_bins = len(edges) + 1
        g_pcts = [bin_pct(gh_vals, edges, i) for i in range(n_bins)]
        # pad to STATE_ORDER length if fewer bins than states
        g_pcts += [float('nan')] * (len(STATE_ORDER) - n_bins)
        print(f'{t:>4.1f}  ' + '  '.join(f'{c_pcts[i]:4.0f}|{g_pcts[i]:4.0f}' for i in range(len(STATE_ORDER))))
    print('  centroid|gauss_heavy  (wired_tight | wired_prose | shallow_vacuum | deep_vacuum)')
