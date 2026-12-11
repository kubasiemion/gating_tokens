"""
Radial / chirality analysis across the full benchmark library (717 samples).
Labels: 0=filler  1=bullshit  2=reasoning

Per sample computes:
  - NN sliding-window P(reasoning)
  - Synthetic LR classifier (11 aggregate features)
  - Attractor density trace
  - Signed Menger curvature in (H_s, dH_s) space
  - Rotation direction statistics (CCW fraction, kappa_ratio, reversals)

Saves:
  experiments/radial_results.json   — per-sample feature table
  experiments/radial_analysis.png   — summary figure
"""

import sys, json, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from scipy import stats as scipy_stats
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))

from classifier_combined import CombinedPrototypeClassifier, AggregateFeatures
from synthetic_classifier  import FEATURE_NAMES, _COEF, _INTERCEPT

# ── load data ─────────────────────────────────────────────────────────────────
digests = torch.load(ROOT / 'data/processed/digests.pt')
labels  = torch.load(ROOT / 'data/processed/labels.pt').numpy()
meta    = json.load(open(ROOT / 'data/processed/meta.json'))
N       = len(labels)

# ── load NN ───────────────────────────────────────────────────────────────────
_nn = CombinedPrototypeClassifier(2, temperature=2.0)
_nn.load_state_dict(torch.load(ROOT / 'model/checkpoints_binary/best.pt',
                               map_location='cpu'))
_nn.eval()
_agg = AggregateFeatures()

WINDOW = 50; STRIDE = 10; SIGMA = 12
CLASS_NAMES = {0: 'filler', 1: 'bullshit', 2: 'reasoning'}
CLASS_COLORS = {0: '#e08000', 1: '#d6604d', 2: '#2166ac'}

# ── helpers ───────────────────────────────────────────────────────────────────
def gaussian_smooth(s, sigma):
    r = max(1, int(3*sigma))
    x = np.arange(-r, r+1); k = np.exp(-x**2/(2*sigma**2)); k /= k.sum()
    return np.convolve(np.pad(s, r, mode='edge'), k, mode='valid')

def signed_curvature(P):
    n = len(P); kappa = np.zeros(n)
    for i in range(1, n-1):
        A, B, C = P[i-1], P[i], P[i+1]
        cross = (B[0]-A[0])*(C[1]-B[1]) - (B[1]-A[1])*(C[0]-B[0])
        d = np.linalg.norm(B-A)*np.linalg.norm(C-B)*np.linalg.norm(C-A)
        kappa[i] = (2*cross/d) if d > 1e-12 else 0.0
    return kappa

def process(i):
    n   = meta[i]['n_tokens']
    dig = digests[i]                      # (4, 512)
    H_raw = dig[1, :n].numpy()
    H_s   = gaussian_smooth(H_raw, SIGMA)
    vel   = gaussian_smooth(np.gradient(H_s), max(SIGMA/2, 1))
    dig_n = dig[:, :n]                    # (4, n) — real tokens only

    # ── NN sliding window ─────────────────────────────────────────────────────
    starts = list(range(0, n - WINDOW + 1, STRIDE))
    if starts:
        wins = torch.stack([dig_n[:, s:s+WINDOW] for s in starts])
        with torch.no_grad():
            nn_p = F.softmax(_nn(wins), dim=-1).numpy()[:, 1]
    else:
        nn_p = np.array([0.5])
    centres = np.array([s + WINDOW//2 for s in starts]) if starts else np.array([n//2])

    # ── synthetic (AggregateFeatures → _COEF) ─────────────────────────────────
    with torch.no_grad():
        feats_t = _agg(dig_n.unsqueeze(0)).numpy()[0]  # (11,)
    logit    = float(feats_t @ _COEF + _INTERCEPT)
    synth_p  = float(1 / (1 + np.exp(-logit)))

    # ── attractor density ──────────────────────────────────────────────────────
    if len(starts) > 0:
        raw_d   = np.array([1.0/(H_raw[s:s+WINDOW].std()+1e-3) for s in starts])
        lo, hi  = raw_d.min(), raw_d.max()
        density = (raw_d - lo)/(hi - lo + 1e-9)
    else:
        density = np.array([0.5])

    # ── signed curvature ──────────────────────────────────────────────────────
    P       = np.stack([H_s, vel], axis=1)
    sk      = signed_curvature(P)
    sk_s    = gaussian_smooth(sk, max(SIGMA/2, 1))

    sign_sk = np.sign(sk_s)
    # rotation reversals
    reversals  = np.where(np.diff(sign_sk) != 0)[0]
    n_rev      = len(reversals)
    H_at_rev   = float(H_s[reversals].mean()) if n_rev else float(H_s.mean())

    # fraction CCW (positive = CCW)
    frac_ccw   = float((sk_s > 0).mean())

    # kappa at low-H vs high-H (using signed magnitude = |sk|)
    median_H   = np.median(H_s)
    abs_sk     = np.abs(sk_s)
    k_lowH     = float(abs_sk[H_s < median_H][1:-1].mean())  if n > 4 else 0.0
    k_highH    = float(abs_sk[H_s >= median_H][1:-1].mean()) if n > 4 else 0.0
    kappa_ratio= float(k_lowH / (k_highH + 1e-9))

    # CCW fraction specifically at low H (reasoning zone)
    lowH_mask  = H_s < median_H
    frac_ccw_lowH = float((sk_s[lowH_mask] > 0).mean()) if lowH_mask.sum() > 0 else 0.5

    # rotation at density peaks
    peak_idxs, _ = find_peaks(density, height=0.4, distance=3)
    peak_tok      = centres[peak_idxs] if len(peak_idxs) else np.array([], dtype=int)
    peak_H_vals   = H_s[np.clip(peak_tok, 0, n-1)] if len(peak_tok) else np.array([])
    peak_sign     = sign_sk[np.clip(peak_tok, 0, n-1)] if len(peak_tok) else np.array([])
    frac_ccw_peaks= float((peak_sign > 0).mean()) if len(peak_sign) else 0.5

    k20   = max(1, n//5)
    return {
        'idx':            i,
        'label':          int(labels[i]),
        'n_tokens':       n,
        'nn_mean':        float(nn_p.mean()),
        'synth_prob':     synth_p,
        'mean_density':   float(density.mean()),
        'mean_H':         float(feats_t[FEATURE_NAMES.index('mean_H')]),
        'std_d2H':        float(feats_t[FEATURE_NAMES.index('std_d2H')]),
        'frac_ccw':       frac_ccw,
        'frac_ccw_lowH':  frac_ccw_lowH,
        'frac_ccw_peaks': frac_ccw_peaks,
        'kappa_ratio':    kappa_ratio,
        'n_reversals':    n_rev,
        'H_at_reversal':  H_at_rev,
        'n_peaks':        len(peak_idxs),
        'peak_H_mean':    float(peak_H_vals.mean()) if len(peak_H_vals) else float(H_s.mean()),
        'early_H':        float(H_s[:k20].mean()),
        'coda_H':         float(H_s[-k20:].mean()),
        'delta_H':        float(H_s[-k20:].mean() - H_s[:k20].mean()),
    }

print(f'Processing {N} samples...')
results = []
for i in range(N):
    results.append(process(i))
    if (i+1) % 100 == 0: print(f'  {i+1}/{N}')

out_json = ROOT / 'experiments/radial_results.json'
json.dump(results, open(out_json, 'w'), indent=1)
print(f'Saved {out_json}')

# ── stats ─────────────────────────────────────────────────────────────────────
by_class = {c: [r for r in results if r['label']==c] for c in [0,1,2]}
KEYS = ['mean_H','frac_ccw','frac_ccw_lowH','kappa_ratio',
        'n_reversals','mean_density','nn_mean','synth_prob','delta_H']

print(f'\n{"Feature":<20}', end='')
for c,n in CLASS_NAMES.items(): print(f'  {n:>12}', end='')
print()
print('-'*70)
for k in KEYS:
    print(f'{k:<20}', end='')
    for c in [0,1,2]:
        v = [r[k] for r in by_class[c]]
        print(f'  {np.mean(v):>6.3f}±{np.std(v):.3f}', end='')
    print()

# pairwise Mann-Whitney
print(f'\nMann-Whitney BS vs RS:')
for k in KEYS:
    bv = [r[k] for r in by_class[1]]
    rv = [r[k] for r in by_class[2]]
    _, p = scipy_stats.mannwhitneyu(bv, rv, alternative='two-sided')
    print(f'  {k:<22} p={p:.2e}')

# ── figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle(f'Radial / chirality analysis  —  {N} samples  (filler=orange, bullshit=red, reasoning=blue)',
             fontsize=11, fontweight='bold')

def scatter(ax, xk, yk, title, xl=None, yl=None):
    for c, clr in CLASS_COLORS.items():
        xs = [r[xk] for r in by_class[c]]
        ys = [r[yk] for r in by_class[c]]
        ax.scatter(xs, ys, color=clr, s=8, alpha=0.45,
                   label=CLASS_NAMES[c])
    ax.set_xlabel(xl or xk, fontsize=8); ax.set_ylabel(yl or yk, fontsize=8)
    ax.set_title(title, fontsize=9); ax.legend(fontsize=7); ax.grid(True, alpha=0.2)

def violin(ax, key, title):
    data = [np.array([r[key] for r in by_class[c]]) for c in [0,1,2]]
    parts = ax.violinplot(data, positions=[0,1,2], showmedians=True)
    for i,(pc,c) in enumerate(zip(parts['bodies'], CLASS_COLORS.values())):
        pc.set_facecolor(c); pc.set_alpha(0.6)
    ax.set_xticks([0,1,2])
    ax.set_xticklabels([CLASS_NAMES[c] for c in [0,1,2]], fontsize=8)
    ax.set_title(title, fontsize=9); ax.grid(True, alpha=0.2, axis='y')

scatter(axes[0,0], 'mean_H',     'frac_ccw',
        'mean_H vs frac_CCW rotation')
scatter(axes[0,1], 'kappa_ratio','synth_prob',
        'kappa_ratio vs synth P(reasoning)')
scatter(axes[0,2], 'frac_ccw_lowH', 'nn_mean',
        'CCW fraction at low-H vs NN mean P(reas)')
scatter(axes[0,3], 'n_reversals',   'mean_H',
        'n rotation reversals vs mean_H')
violin(axes[1,0], 'frac_ccw',       'frac_CCW (all tokens)')
violin(axes[1,1], 'frac_ccw_lowH',  'frac_CCW at low-H tokens')
violin(axes[1,2], 'kappa_ratio',    'kappa_ratio (lowH/highH)')
violin(axes[1,3], 'n_reversals',    'n rotation reversals')

plt.tight_layout()
out_png = ROOT / 'experiments/radial_analysis.png'
fig.savefig(out_png, dpi=130, bbox_inches='tight')
print(f'Saved {out_png}')
