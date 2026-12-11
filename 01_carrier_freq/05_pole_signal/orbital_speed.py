"""
orbital_speed.py — orbital speed as a second native signal

In normalized (H, vel·T_c) phase space, orbital speed at each token is:
    speed = sqrt(vel^2 + (accel * T_c)^2)

For a circular orbit of radius R at the carrier frequency, speed = R/T_c
(constant throughout the orbit). Pole location and speed are geometrically
independent: same center, different radii -> same pole, different speed.

Tests:
  1. Mean speed by state — does speed vary across states?
  2. Independence from gauss_heavy within states — corr(speed, gh_mean)
  3. Classifier improvement: speed alone, gh alone, gh+speed combined
  4. Within wired_prose: does speed predict bleed above gh threshold?

Usage:  cd classifier && python experiments/01_carrier_freq/05_pole_signal/orbital_speed.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from collections import defaultdict

ROOT = Path(__file__).parents[3]
DATA = ROOT / 'data/responses_consolidated.jsonl'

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
GH_THR      = 0.483   # calibrated threshold from benchmark.py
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

def compute_speed(H_raw):
    """Per-token orbital speed in normalized (H, vel*T_c) phase space."""
    H_s   = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    vel   = np.gradient(H_s)
    n = len(H_s)
    w = SG_WINDOW if n >= SG_WINDOW else (n if n % 2 == 1 else max(n-1, 3))
    accel = savgol_filter(H_s, w, SG_ORDER, deriv=2, delta=1.0)
    speed = np.sqrt(vel**2 + (accel * T_C)**2)
    # smooth speed at pole timescale — same as gauss_heavy
    speed_slow = gaussian_filter1d(speed, sigma=T_C / 2)
    gh         = gaussian_filter1d(H_s,   sigma=T_C / 2)
    return gh, speed_slow, speed

print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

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

        clf   = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        H_raw = np.array([token_entropy(t) for t in top_lps])
        gh, speed_slow, speed_raw = compute_speed(H_raw)
        n_resp += 1

        for sec in clf['sections']:
            s, e = sec['start'], sec['end']
            if e - s < MIN_SEC: continue
            state = sec['state_name']
            records.append({
                'state':       state,
                'committed':   int(state in COMMITTED),
                'gh_mean':     float(np.mean(gh[s:e])),
                'speed_mean':  float(np.mean(speed_slow[s:e])),
                'speed_raw':   float(np.mean(speed_raw[s:e])),
            })

print(f'{len(records)} sections from {n_resp} responses\n')

by_state = defaultdict(list)
for r in records: by_state[r['state']].append(r)

# ── 1. speed by state ────────────────────────────────────────────────────────────
print('── Orbital speed by state ───────────────────────────────────────')
print(f'{"state":<20}  {"n":>5}  {"speed_mean":>11}  {"speed_std":>10}  {"gh_mean":>8}')
print('-' * 62)
for st in STATE_ORDER:
    recs = by_state.get(st, [])
    if not recs: continue
    sp = [r['speed_mean'] for r in recs]
    gh = [r['gh_mean']    for r in recs]
    print(f'{st:<20}  {len(recs):5d}  {np.mean(sp):11.5f}  {np.std(sp):10.5f}  {np.mean(gh):8.4f}')

# ── 2. independence from gauss_heavy ─────────────────────────────────────────────
print()
print('── corr(speed, gh_mean) within and across states ────────────────')
print(f'{"state":<20}  {"pearson_r":>10}  {"spearman_r":>11}')
print('-' * 46)
all_sp = [r['speed_mean'] for r in records]
all_gh = [r['gh_mean']    for r in records]
pr_all = pearsonr(all_sp, all_gh)[0]
sr_all = spearmanr(all_sp, all_gh)[0]
print(f'{"ALL":<20}  {pr_all:10.4f}  {sr_all:11.4f}')
for st in STATE_ORDER:
    recs = by_state.get(st, [])
    if len(recs) < 5: continue
    sp = [r['speed_mean'] for r in recs]
    gh = [r['gh_mean']    for r in recs]
    pr = pearsonr(sp, gh)[0]
    sr = spearmanr(sp, gh)[0]
    print(f'{st:<20}  {pr:10.4f}  {sr:11.4f}')

# ── 3. AUC: gh alone, speed alone, gh+speed combined ────────────────────────────
print()
print('── Binary classifier AUC: committed vs uncommitted ─────────────')
y_true = np.array([r['committed']  for r in records])
y_gh   = np.array([r['gh_mean']    for r in records])
y_sp   = np.array([r['speed_mean'] for r in records])

auc_gh = roc_auc_score(y_true, -y_gh)
auc_sp = roc_auc_score(y_true, -y_sp)

# logistic regression on [gh, speed]
X = np.column_stack([-y_gh, -y_sp])
lr = LogisticRegression().fit(X, y_true)
y_comb = lr.predict_proba(X)[:, 1]
auc_comb = roc_auc_score(y_true, y_comb)

print(f'  gauss_heavy alone:      AUC = {auc_gh:.4f}')
print(f'  orbital speed alone:    AUC = {auc_sp:.4f}')
print(f'  gh + speed (logistic):  AUC = {auc_comb:.4f}')
print(f'  LR coefficients: gh={lr.coef_[0][0]:.3f}  speed={lr.coef_[0][1]:.3f}')

# ── 4. within wired_prose: does speed predict boundary bleed? ────────────────────
print()
print('── Within wired_prose: does speed predict bleed above gh threshold? ──')
wp_recs = by_state.get('wired_prose', [])
if wp_recs:
    wp_bleed   = [r['speed_mean'] for r in wp_recs if r['gh_mean'] >  GH_THR]
    wp_inside  = [r['speed_mean'] for r in wp_recs if r['gh_mean'] <= GH_THR]
    print(f'  sections below threshold (committed):  n={len(wp_inside):4d}  '
          f'mean_speed={np.mean(wp_inside):.5f}')
    print(f'  sections above threshold (bleed):      n={len(wp_bleed):4d}  '
          f'mean_speed={np.mean(wp_bleed):.5f}')
    if wp_inside and wp_bleed:
        from scipy.stats import mannwhitneyu
        u, p = mannwhitneyu(wp_bleed, wp_inside, alternative='greater')
        print(f'  Mann-Whitney U (bleed > inside): p={p:.4f}')
        # AUC within wired_prose: speed predicting bleed
        y_wp   = np.array([int(r['gh_mean'] > GH_THR) for r in wp_recs])
        sp_wp  = np.array([r['speed_mean']             for r in wp_recs])
        auc_wp = roc_auc_score(y_wp, sp_wp)
        print(f'  AUC(speed -> bleed) within wired_prose: {auc_wp:.4f}')

# ── 5. speed by state — does it separate beyond gh? ─────────────────────────────
print()
print('── Residual speed after regressing out gh ───────────────────────')
print('   (independence of speed from pole location)')
from numpy.polynomial import polynomial as P
# fit linear gh -> speed, compute residual
coef = np.polyfit(all_gh, all_sp, 1)
sp_resid = np.array(all_sp) - np.polyval(coef, np.array(all_gh))
print(f'  R^2 of speed ~ gh: {pearsonr(all_gh, all_sp)[0]**2:.4f}')
print(f'  Residual speed by state:')
for st in STATE_ORDER:
    recs = by_state.get(st, [])
    if not recs: continue
    idx  = [i for i, r in enumerate(records) if r['state'] == st]
    rsd  = sp_resid[idx]
    print(f'    {st:<20}  mean_resid={np.mean(rsd):+.5f}  std={np.std(rsd):.5f}')
