"""
benchmark.py — gauss_heavy vs NN binary classifier

Ground truth: centroid-based state labels (wired_tight/prose = committed,
shallow/deep_vacuum = uncommitted). Gauss_heavy threshold vs NN probability
on the binary committed/uncommitted task.

Usage:  cd classifier && python experiments/01_carrier_freq/05_pole_signal/benchmark.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.stats import pearsonr
from collections import defaultdict
from sklearn.metrics import roc_auc_score, classification_report, roc_curve

ROOT = Path(__file__).parents[3]
DATA = ROOT / 'data/responses_consolidated.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from trajectory_clf import TrajectoryClassifier
import torch

SIGMA_H  = 4
T_C      = 33.3
MIN_SEC  = 20
CLF_TEMP = 2.0
STATE_ORDER = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']
COMMITTED   = {'wired_tight', 'wired_prose'}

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

print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

# per-section records: state label, mean gauss_heavy, mean NN reasoning prob
records = []
n_resp  = 0

print('Processing...')
with open(DATA) as f:
    for line in f:
        d = json.loads(line)
        if d.get('model') != 'gpt-4o': continue
        top_lps = d.get('top_logprobs')
        lps     = d.get('logprobs')
        if not top_lps or len(top_lps) < 50: continue

        clf = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        H_raw = np.array([token_entropy(t) for t in top_lps])
        GH    = gauss_heavy(H_raw)

        # NN per-token reasoning probability from section windows
        # sections carry nn_scores from the trajectory classifier
        for sec in clf['sections']:
            s, e = sec['start'], sec['end']
            if e - s < MIN_SEC: continue
            state = sec['state_name']
            gh_mean = float(np.mean(GH[s:e]))
            # nn_score: reasoning probability stored in section dict
            nn_score = sec.get('p_reasoning', sec.get('reasoning_prob', None))
            records.append({
                'state':    state,
                'gh_mean':  gh_mean,
                'nn_score': nn_score,
                'committed': int(state in COMMITTED),
            })
        n_resp += 1

print(f'{len(records)} sections from {n_resp} responses\n')

# ── binary classification: committed vs uncommitted ──────────────────────────────
y_true = np.array([r['committed'] for r in records])
y_gh   = np.array([r['gh_mean']   for r in records])

# gauss_heavy: lower = committed, so invert for AUC (higher score = uncommitted)
auc_gh = roc_auc_score(y_true, -y_gh)
print(f'AUC gauss_heavy:   {auc_gh:.4f}')

# NN scores if available
nn_scores = [r['nn_score'] for r in records if r['nn_score'] is not None]
if nn_scores and len(nn_scores) == len(records):
    y_nn = np.array(nn_scores)
    auc_nn = roc_auc_score(y_true, y_nn)
    print(f'AUC NN classifier: {auc_nn:.4f}')
else:
    print(f'NN scores not available in section dict ({len(nn_scores)}/{len(records)})')
    y_nn = None

# ── find optimal threshold for gauss_heavy ──────────────────────────────────────
fpr, tpr, thresholds = roc_curve(y_true, -y_gh)
# Youden's J
j_scores = tpr - fpr
best_idx  = np.argmax(j_scores)
best_thr  = -thresholds[best_idx]   # back to H scale
best_tpr  = tpr[best_idx]
best_fpr  = fpr[best_idx]

print(f'\nOptimal threshold (Youden J): {best_thr:.4f}')
print(f'  TPR (sensitivity): {best_tpr:.4f}')
print(f'  FPR (1-specificity): {best_fpr:.4f}')

y_pred_gh = (y_gh <= best_thr).astype(int)
print(f'\nClassification report — gauss_heavy (thr={best_thr:.3f}):')
print(classification_report(y_true, y_pred_gh, target_names=['uncommitted', 'committed'], digits=3))

# ── per-state breakdown ──────────────────────────────────────────────────────────
print('── Per-state mean gauss_heavy and correct-commit rate ───────────')
print(f'{"state":<20}  {"n":>5}  {"gh_mean":>8}  {"pct_correct":>12}')
print('-' * 52)
by_state = defaultdict(list)
for r in records: by_state[r['state']].append(r)
for st in STATE_ORDER:
    recs = by_state.get(st, [])
    if not recs: continue
    ghs = [r['gh_mean'] for r in recs]
    true_committed = st in COMMITTED
    if true_committed:
        pct = 100 * np.mean([r['gh_mean'] <= best_thr for r in recs])
    else:
        pct = 100 * np.mean([r['gh_mean'] >  best_thr for r in recs])
    print(f'{st:<20}  {len(recs):5d}  {np.mean(ghs):8.4f}  {pct:11.1f}%')

# ── wired_tight vs wired_prose detail ───────────────────────────────────────────
print('\n── wired_tight / wired_prose boundary (the edge-of-rigour zone) ─')
wt = [r['gh_mean'] for r in by_state.get('wired_tight', [])]
wp = [r['gh_mean'] for r in by_state.get('wired_prose', [])]
if wt and wp:
    overlap = np.mean([g > np.percentile(wt, 75) for g in wp] +
                      [g < np.percentile(wp, 25) for g in wt])
    print(f'  wired_tight: mean={np.mean(wt):.4f}  std={np.std(wt):.4f}  '
          f'p25={np.percentile(wt,25):.4f}  p75={np.percentile(wt,75):.4f}')
    print(f'  wired_prose: mean={np.mean(wp):.4f}  std={np.std(wp):.4f}  '
          f'p25={np.percentile(wp,25):.4f}  p75={np.percentile(wp,75):.4f}')
    print(f'  overlap proxy (fraction crossing IQR boundary): {overlap:.3f}')
