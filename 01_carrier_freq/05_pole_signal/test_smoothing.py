"""
test_smoothing.py — compare pole estimate strategies

Tries four approaches to stabilize H_pole and evaluates each on:
  - std_ratio (H_pole / H_s) — lower = more stable
  - frac_oob — fraction outside [-0.2, 1.2]
  - state separation (Cohen's d between committed and uncommitted means)

Usage:  cd classifier && python experiments/01_carrier_freq/05_pole_signal/test_smoothing.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks
from scipy.stats import pearsonr
from collections import defaultdict

ROOT = Path(__file__).parents[3]
DATA = ROOT / 'data/responses_consolidated.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from trajectory_clf import TrajectoryClassifier
import torch

SIGMA_H    = 4
T_C        = 33.3
MIN_SEC    = 20
CLF_TEMP   = 2.0
VEL_PCTILE = 20
STATE_ORDER = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']

# ── approaches ──────────────────────────────────────────────────────────────────
# Each is a function: H_raw (raw entropy array) -> signal array (same length)

def approach_cycle_avg(H_raw):
    """Sliding box average over one carrier cycle — removes oscillation, leaves DC."""
    H_s = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    w = int(round(T_C))
    kernel = np.ones(w) / w
    return np.convolve(H_s, kernel, mode='same')

def approach_gauss_heavy(H_raw):
    """Gaussian smooth H_s with sigma = T_C/2 — low-pass below carrier."""
    H_s = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    return gaussian_filter1d(H_s, sigma=T_C / 2)

def approach_pole_sg33(H_raw):
    """H_pole with SG window = 33 (one full carrier cycle)."""
    H_s = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    vel_s = np.gradient(H_s)
    n = len(H_s)
    w = 33 if n >= 33 else (n if n % 2 == 1 else n - 1)
    if w < 5: return H_s
    accel = savgol_filter(H_s, w, 3, deriv=2, delta=1.0)
    return H_s + T_C**2 * accel

def approach_pole_sg11_postsmooth(H_raw):
    """H_pole (SG=11) then Gaussian smooth sigma=T_C/2."""
    H_s = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    n = len(H_s)
    w = 11 if n >= 11 else (n if n % 2 == 1 else n - 1)
    if w < 5: return H_s
    accel = savgol_filter(H_s, w, 3, deriv=2, delta=1.0)
    raw_pole = H_s + T_C**2 * accel
    return gaussian_filter1d(raw_pole, sigma=T_C / 2)

APPROACHES = {
    'cycle_avg':         approach_cycle_avg,
    'gauss_heavy':       approach_gauss_heavy,
    'pole_sg33':         approach_pole_sg33,
    'pole_sg11_post':    approach_pole_sg11_postsmooth,
}

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def sec_stats(H_s_sec, sig_sec, vel_sec):
    vel_abs = np.abs(vel_sec)
    valid = vel_abs >= np.percentile(vel_abs, VEL_PCTILE)
    if valid.sum() < 5: return None
    Hs_v = H_s_sec[valid]; sg_v = sig_sec[valid]
    std_Hs  = float(np.std(Hs_v))
    std_sig = float(np.std(sg_v))
    return {
        'mean_Hs':  float(np.mean(Hs_v)),
        'mean_sig': float(np.mean(sg_v)),
        'std_Hs':   std_Hs,
        'std_sig':  std_sig,
        'std_ratio': std_sig / std_Hs if std_Hs > 1e-6 else float('nan'),
        'frac_oob': float(np.mean((sg_v < -0.2) | (sg_v > 1.2))),
    }

# ── load classifiers once ────────────────────────────────────────────────────────
print('Loading classifiers...')
nn_model = CombinedPrototypeClassifier(2, temperature=CLF_TEMP)
nn_model.load_state_dict(torch.load(ROOT / 'model/checkpoints_binary/best.pt', map_location='cpu'))
nn_model.eval()
traj_clf = TrajectoryClassifier()

# ── collect per-section stats for each approach ──────────────────────────────────
results = {name: defaultdict(list) for name in APPROACHES}
n_resp = 0

print('Processing...')
with open(DATA) as f:
    for line in f:
        d = json.loads(line)
        if d.get('model') != 'gpt-4o': continue
        top_lps = d.get('top_logprobs')
        lps = d.get('logprobs')
        if not top_lps or len(top_lps) < 50: continue

        clf = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        H_raw = np.array([token_entropy(t) for t in top_lps])
        H_s   = gaussian_filter1d(H_raw, sigma=SIGMA_H)
        vel_s = np.gradient(H_s)
        n_resp += 1

        sigs = {name: fn(H_raw) for name, fn in APPROACHES.items()}

        for sec in clf['sections']:
            s, e = sec['start'], sec['end']
            if e - s < MIN_SEC: continue
            state = sec['state_name']
            for name, sig in sigs.items():
                st = sec_stats(H_s[s:e], sig[s:e], vel_s[s:e])
                if st: results[name][state].append(st)

print(f'{n_resp} responses\n')

# ── report ───────────────────────────────────────────────────────────────────────
def nm(recs, k):
    v = [r[k] for r in recs if not np.isnan(r[k])]
    return float(np.mean(v)) if v else float('nan')

def cohens_d(a, b):
    pooled_std = np.sqrt((np.std(a)**2 + np.std(b)**2) / 2)
    return (np.mean(a) - np.mean(b)) / pooled_std if pooled_std > 1e-9 else float('nan')

for approach_name, by_state in results.items():
    print(f'═══ {approach_name} ═══')
    print(f'{"state":<20}  {"n":>5}  {"mean_sig":>9}  {"std_ratio":>10}  {"frac_oob":>9}')
    print('-' * 60)
    means = {}
    for st in STATE_ORDER:
        recs = by_state.get(st, [])
        if not recs: print(f'{st:<20}  absent'); continue
        ms = nm(recs, 'mean_sig')
        sr = nm(recs, 'std_ratio')
        fo = nm(recs, 'frac_oob')
        means[st] = [r['mean_sig'] for r in recs if not np.isnan(r['mean_sig'])]
        print(f'{st:<20}  {len(recs):5d}  {ms:9.4f}  {sr:10.4f}  {fo:9.4f}')

    # Cohen's d: wired_tight vs deep_vacuum (max separation test)
    if 'wired_tight' in means and 'deep_vacuum' in means:
        d = cohens_d(means['deep_vacuum'], means['wired_tight'])
        print(f'  Cohen\'s d (deep_vacuum vs wired_tight): {d:.3f}')
    print()
