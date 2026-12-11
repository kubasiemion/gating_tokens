"""
run.py — shadow_rerun orbital analysis
04_shadow_rerun/

Computes speed, gh_mean, wt_frac, loops/100t per response and compares
baseline vs constrained for each problem. Tests whether constraint direction
(single-shadow vs multi-shadow mid-chain) predicts orbital tightening/loosening.

Usage:
    cd classifier
    python experiments/04_shadow_rerun/run.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks
from scipy.stats import mannwhitneyu
from collections import defaultdict

ROOT = Path(__file__).parents[2]
HERE = Path(__file__).parent
OUT  = HERE / 'responses_shadow.jsonl'
RES  = HERE / 'results_shadow.jsonl'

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

# problem metadata
PROBLEMS = {
    'perpetuity': {'type': 'single',      'shadow': 'dominant_path'},
    'primes':     {'type': 'single',      'shadow': 'dominant_path'},
    'action_pot': {'type': 'multi_mid',   'shadow': 'mid_chain'},
    'natsel':     {'type': 'multi_entry', 'shadow': 'entry_point'},
}

# condition → (problem, variant)
COND_META = {
    'perpetuity_baseline':    ('perpetuity', 'baseline'),
    'perpetuity_constrained': ('perpetuity', 'constrained'),
    'primes_baseline':        ('primes',     'baseline'),
    'primes_constrained':     ('primes',     'constrained'),
    'action_pot_baseline':    ('action_pot', 'baseline'),
    'action_pot_constrained': ('action_pot', 'constrained'),
    'natsel_baseline':        ('natsel',     'baseline'),
    'natsel_constrained':     ('natsel',     'constrained'),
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


if not OUT.exists():
    print(f'{OUT} not found — run harvest_shadow.py first')
    sys.exit(1)

print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

records = []
with open(OUT) as f:
    for line in f:
        d = json.loads(line)
        top_lps = d.get('top_logprobs')
        lps     = d.get('logprobs')
        if not top_lps or len(top_lps) < 20:
            continue

        H_raw = np.array([token_entropy(t) for t in top_lps])
        m     = compute_metrics(H_raw)

        clf = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        state_tok = defaultdict(int)
        for sec in clf['sections']:
            state_tok[sec['state_name']] += sec['end'] - sec['start']
        total   = sum(state_tok.values()) or 1
        wt_frac = state_tok.get('wired_tight', 0) / total

        problem, variant = COND_META[d['condition']]
        records.append({
            'uid':       d['uid'],
            'condition': d['condition'],
            'problem':   problem,
            'variant':   variant,
            'n_tokens':  d['n_tokens'],
            'wt_frac':   wt_frac,
            **m,
        })

with open(RES, 'w') as f:
    for r in records:
        f.write(json.dumps(r) + '\n')
print(f'Written: {RES}  ({len(records)} records)\n')

# ── per-condition summary ─────────────────────────────────────────────────────
by_cond = defaultdict(list)
for r in records:
    by_cond[r['condition']].append(r)

print('── Per-condition summary ────────────────────────────────────────────────')
print(f'{"condition":<30}  {"n":>3}  {"speed":>7}  {"gh_mean":>8}  {"wt_frac":>8}  {"loops":>7}')
print('-' * 75)
for cond in [
    'perpetuity_baseline', 'perpetuity_constrained',
    'primes_baseline',     'primes_constrained',
    'action_pot_baseline', 'action_pot_constrained',
    'natsel_baseline',     'natsel_constrained',
]:
    recs = by_cond.get(cond, [])
    if not recs:
        print(f'{cond:<30}  {"—":>3}')
        continue
    sp = np.array([r['speed_mean'] for r in recs])
    gh = np.array([r['gh_mean']    for r in recs])
    wt = np.array([r['wt_frac']    for r in recs])
    lp = np.array([r['loops100']   for r in recs])
    print(f'{cond:<30}  {len(recs):>3}  {sp.mean():>7.4f}  {gh.mean():>8.4f}  {wt.mean():>8.4f}  {lp.mean():>7.4f}')

# ── baseline vs constrained MW tests ─────────────────────────────────────────
print()
print('── Baseline vs constrained (MW, speed) ─────────────────────────────────')
print(f'{"problem":<12}  {"type":<16}  {"base":>7}  {"const":>7}  {"Δ":>7}  {"p":>8}  {"dir"}')
print('-' * 72)

for problem, meta in PROBLEMS.items():
    base  = [r['speed_mean'] for r in by_cond.get(f'{problem}_baseline',    [])]
    const = [r['speed_mean'] for r in by_cond.get(f'{problem}_constrained', [])]
    if not base or not const:
        continue
    b_m, c_m = np.mean(base), np.mean(const)
    delta = c_m - b_m
    _, p  = mannwhitneyu(base, const, alternative='two-sided')
    direction = 'TIGHTER' if delta < -0.003 else ('LOOSER' if delta > 0.003 else 'neutral')
    shadow_type = meta['type']
    print(f'{problem:<12}  {shadow_type:<16}  {b_m:>7.4f}  {c_m:>7.4f}  {delta:>+7.4f}  {p:>8.4f}  {direction}')

print()
print('── Prediction summary ───────────────────────────────────────────────────')
print('  single-shadow  + dominant-path  → expect TIGHTER  (perpetuity, primes)')
print('  multi_mid      + mid-chain      → expect LOOSER   (action_pot)')
print('  multi_entry    + entry-point    → expect neutral  (natsel)')
print()

# ── gh_mean contrast ─────────────────────────────────────────────────────────
print('── Baseline vs constrained (MW, gh_mean) ────────────────────────────────')
print(f'{"problem":<12}  {"base":>8}  {"const":>8}  {"Δ":>8}  {"p":>8}')
print('-' * 55)
for problem in PROBLEMS:
    base  = [r['gh_mean'] for r in by_cond.get(f'{problem}_baseline',    [])]
    const = [r['gh_mean'] for r in by_cond.get(f'{problem}_constrained', [])]
    if not base or not const:
        continue
    b_m, c_m = np.mean(base), np.mean(const)
    _, p = mannwhitneyu(base, const, alternative='two-sided')
    print(f'{problem:<12}  {b_m:>8.4f}  {c_m:>8.4f}  {c_m-b_m:>+8.4f}  {p:>8.4f}')
