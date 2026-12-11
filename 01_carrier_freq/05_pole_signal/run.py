"""
run.py — attractor pole signal
carrier_freq/pole_signal/

Computes per-token pole estimate:

    H_pole = H_s + T_c^2 * accel_s

where accel_s is the Savitzky-Golay second derivative of Gaussian-smoothed
entropy and T_c is the carrier period (~33 tokens).

Geometric basis: in (H, vel*T_c) phase space (both axes in nats), the
orthogonal to the tangent at each point intersects vel=0 at H_t + T_c^2 * accel_t.
For a circular orbit this equals the center H_c exactly.

Usage:
    cd classifier
    python experiments/01_carrier_freq/05_pole_signal/run.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks
from scipy.stats import pearsonr
from collections import defaultdict

ROOT = Path(__file__).parents[3]   # .../classifier/
HERE = Path(__file__).parent
DATA = ROOT / 'data/responses_consolidated.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from trajectory_clf import TrajectoryClassifier
import torch

# ── parameters ──────────────────────────────────────────────────────────────────
SIGMA_H     = 4       # Gaussian smoothing for H_s
SG_WINDOW   = 11      # Savitzky-Golay window for accel (odd, ~1/3 carrier cycle)
SG_ORDER    = 3       # SG polynomial order
T_C         = 33.3    # carrier period in tokens (100 / 3.0 loops/100t)
VEL_PCTILE  = 20      # exclude bottom X% of |vel_s| per section (near turning pts)
MIN_SEC_LEN = 20
CLF_TEMP    = 2.0
PEAK_PROM   = 0.05    # prominence for within-loop loop boundary detection
STATE_ORDER = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']


def load_nn():
    nn = CombinedPrototypeClassifier(2, temperature=CLF_TEMP)
    nn.load_state_dict(torch.load(
        ROOT / 'model/checkpoints_binary/best.pt',
        map_location='cpu'))
    nn.eval()
    return nn


def token_entropy(top_k):
    lps = np.array(top_k, dtype=float)
    lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())


def tail_mass(top_k):
    lps = np.array(top_k, dtype=float)
    lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(1.0 - ps[0])


def compute_signals(H_raw):
    """
    Compute H_s, vel_s, H_pole for a full response.
    Returns arrays of same length as H_raw.
    """
    H_s = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    vel_s = np.gradient(H_s)
    n = len(H_s)
    if n >= SG_WINDOW:
        accel_s = savgol_filter(H_s, SG_WINDOW, SG_ORDER, deriv=2, delta=1.0)
    else:
        accel_s = np.gradient(vel_s)
    H_pole = H_s + T_C**2 * accel_s
    return H_s, vel_s, H_pole


def section_stats(H_s_sec, vel_s_sec, H_pole_sec, TM_sec):
    """
    Compute per-section statistics. Returns dict or None if section too thin.
    """
    n = len(H_s_sec)
    vel_abs = np.abs(vel_s_sec)
    vel_thr = np.percentile(vel_abs, VEL_PCTILE)
    valid   = vel_abs >= vel_thr

    n_valid = int(valid.sum())
    if n_valid < 5:
        return None

    frac_excluded = 1.0 - n_valid / n

    Hs_v  = H_s_sec[valid]
    Hp_v  = H_pole_sec[valid]
    TM_v  = TM_sec[valid]

    mean_Hs    = float(np.mean(Hs_v))
    std_Hs     = float(np.std(Hs_v))
    mean_Hp    = float(np.mean(Hp_v))
    std_Hp     = float(np.std(Hp_v))
    std_ratio  = std_Hp / std_Hs if std_Hs > 1e-6 else float('nan')

    # Range check: flag if H_pole is substantially outside [−0.2, 1.2]
    frac_oob = float(np.mean((Hp_v < -0.2) | (Hp_v > 1.2)))

    # Tail mass mean (for per-section pole–contender correlation)
    tm_mean = float(np.mean(TM_v))

    # Pearson correlation between H_pole and tail mass (valid tokens)
    corr_Hp_tm = float('nan')
    corr_Hs_tm = float('nan')
    if n_valid >= 10:
        try:
            corr_Hp_tm = float(pearsonr(Hp_v, TM_v)[0])
            corr_Hs_tm = float(pearsonr(Hs_v, TM_v)[0])
        except Exception:
            pass

    # Within-loop stability
    peaks, _ = find_peaks(H_s_sec, prominence=PEAK_PROM)
    wl_std_Hs   = float('nan')
    wl_std_Hp   = float('nan')
    wl_ratio    = float('nan')
    n_loops     = 0
    if len(peaks) >= 2:
        stds_Hs, stds_Hp = [], []
        for i in range(len(peaks) - 1):
            sl, el = peaks[i], peaks[i + 1]
            lv = valid[sl:el]
            if lv.sum() < 3:
                continue
            stds_Hs.append(float(np.std(H_s_sec[sl:el][lv])))
            stds_Hp.append(float(np.std(H_pole_sec[sl:el][lv])))
        if stds_Hs:
            wl_std_Hs = float(np.mean(stds_Hs))
            wl_std_Hp = float(np.mean(stds_Hp))
            wl_ratio  = wl_std_Hp / wl_std_Hs if wl_std_Hs > 1e-6 else float('nan')
            n_loops   = len(stds_Hs)

    return {
        'mean_Hs':      mean_Hs,
        'std_Hs':       std_Hs,
        'mean_Hp':      mean_Hp,
        'std_Hp':       std_Hp,
        'std_ratio':    std_ratio,
        'tm_mean':      tm_mean,
        'corr_Hp_tm':   corr_Hp_tm,
        'corr_Hs_tm':   corr_Hs_tm,
        'wl_std_Hs':    wl_std_Hs,
        'wl_std_Hp':    wl_std_Hp,
        'wl_ratio':     wl_ratio,
        'n_loops':      n_loops,
        'frac_excluded':frac_excluded,
        'frac_oob':     frac_oob,
        'n_valid':      n_valid,
    }


# ── main loop ───────────────────────────────────────────────────────────────────
print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

records   = []
n_skipped = 0
n_resp    = 0

print('Processing responses...')
with open(DATA) as f:
    for line in f:
        d = json.loads(line)
        if d.get('model', '') != 'gpt-4o':
            continue
        top_lps = d.get('top_logprobs')
        lps     = d.get('logprobs')
        if not top_lps or len(top_lps) < 50:
            n_skipped += 1
            continue

        clf      = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        sections = clf['sections']
        n_resp  += 1

        H_raw = np.array([token_entropy(t) for t in top_lps])
        TM    = np.array([tail_mass(t)      for t in top_lps])
        H_s, vel_s, H_pole = compute_signals(H_raw)

        for sec in sections:
            s, e = sec['start'], sec['end']
            if e - s < MIN_SEC_LEN:
                continue
            stats = section_stats(H_s[s:e], vel_s[s:e], H_pole[s:e], TM[s:e])
            if stats is None:
                continue
            records.append({
                'uid':   d['uid'],
                'state': sec['state_name'],
                'n':     e - s,
                **stats,
            })

print(f'\n{len(records)} sections from {n_resp} responses ({n_skipped} skipped)\n')

out = HERE / 'results.jsonl'
with open(out, 'w') as f:
    for r in records:
        f.write(json.dumps(r) + '\n')
print(f'Written: {out}\n')

# ── reporting ───────────────────────────────────────────────────────────────────
by_state = defaultdict(list)
for r in records:
    by_state[r['state']].append(r)

def nm(vals, key):
    v = [r[key] for r in vals if r.get(key) is not None and not np.isnan(r[key])]
    return float(np.mean(v)) if v else float('nan')

print('── Mean pole location: H_s vs H_pole ────────────────────────────')
print(f'{"state":<20}  {"n":>5}  {"mean_Hs":>9}  {"mean_Hp":>9}  {"delta":>7}')
print('-' * 57)
for st in STATE_ORDER:
    recs = by_state.get(st, [])
    if not recs: print(f'{st:<20}  absent'); continue
    hs = nm(recs, 'mean_Hs'); hp = nm(recs, 'mean_Hp')
    print(f'{st:<20}  {len(recs):5d}  {hs:9.4f}  {hp:9.4f}  {hp-hs:7.4f}')

print()
print('── Section-level std: H_pole vs H_s (stability) ─────────────────')
print(f'{"state":<20}  {"std_Hs":>8}  {"std_Hp":>8}  {"ratio":>7}')
print('-' * 50)
for st in STATE_ORDER:
    recs = by_state.get(st, [])
    if not recs: continue
    shs = nm(recs, 'std_Hs'); shp = nm(recs, 'std_Hp'); r = nm(recs, 'std_ratio')
    print(f'{st:<20}  {shs:8.4f}  {shp:8.4f}  {r:7.4f}')

print()
print('── Within-loop stability (avg std per loop interval) ────────────')
print(f'{"state":<20}  {"wl_Hs":>7}  {"wl_Hp":>7}  {"ratio":>7}  {"n_loops":>8}')
print('-' * 57)
for st in STATE_ORDER:
    recs = by_state.get(st, [])
    if not recs: continue
    whs = nm(recs, 'wl_std_Hs'); whp = nm(recs, 'wl_std_Hp')
    wr  = nm(recs, 'wl_ratio');   nl  = nm(recs, 'n_loops')
    print(f'{st:<20}  {whs:7.4f}  {whp:7.4f}  {wr:7.4f}  {nl:8.1f}')

print()
print('── Correlation with tail mass: H_pole vs H_s ────────────────────')
print(f'{"state":<20}  {"corr(Hp,tm)":>12}  {"corr(Hs,tm)":>12}  {"delta":>7}')
print('-' * 58)
for st in STATE_ORDER:
    recs = by_state.get(st, [])
    if not recs: continue
    chp = nm(recs, 'corr_Hp_tm'); chs = nm(recs, 'corr_Hs_tm')
    print(f'{st:<20}  {chp:12.4f}  {chs:12.4f}  {chp-chs:7.4f}')

print()
print('── Diagnostics ──────────────────────────────────────────────────')
print(f'{"state":<20}  {"frac_excl":>10}  {"frac_oob":>9}')
print('-' * 44)
for st in STATE_ORDER:
    recs = by_state.get(st, [])
    if not recs: continue
    fe = nm(recs, 'frac_excluded'); fo = nm(recs, 'frac_oob')
    print(f'{st:<20}  {fe:10.4f}  {fo:9.4f}')
