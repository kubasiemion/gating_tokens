"""
run_n78.py — tail mass trace on n78_orbit oscillation-before-lock-in specimens
05_tail_trace/

Looks for failed-commitment signatures: dip-spike cycles in tail_mass correlated
with H oscillations. Specimens selected from 09_n78_orbit for having the most
WT transitions (n_wt_transitions=2) and H peaks.

Top candidates (sorted by n_peaks_H):
  fr/17  (n_wt_trans=2, n_peaks=18)
  en/1   (n_wt_trans=2, n_peaks=17)
  pl/5   (n_wt_trans=2, n_peaks=17)
  en/27  (n_wt_trans=2, n_peaks=15)
  pl/9   (n_wt_trans=2, n_peaks=15)

For each response plots per-token:
  - H(t) with state background, peak markers
  - tail_mass(t) with H overlay — look for anti-phase dips
  - scatter: tail_mass vs H coloured by time

A "failed commitment" appears as:
  1. H drops toward a trough (entering commitment)
  2. tail_mass dips (contender pool being pruned)
  3. H rises again before locking in (commitment rejected)
  4. tail_mass spikes back up (pool re-activated)

Usage:
    cd classifier
    python experiments/05_tail_trace/run_n78.py
"""

import json, sys
import numpy as np
import matplotlib
matplotlib.rcParams['figure.dpi'] = 110
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks

ROOT = Path(__file__).parents[2]
HERE = Path(__file__).parent
N78_LOG = ROOT / 'experiments/01_carrier_freq/09_n78_orbit/responses_n78.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from trajectory_clf import TrajectoryClassifier
import torch

# ── constants ─────────────────────────────────────────────────────────────────
SIGMA_H    = 4
T_C        = 33.3
SG_WINDOW  = 11
SG_ORDER   = 3
PROMINENCE = 0.05
CLF_TEMP   = 2.0
SIGMA_DISP = 6     # tighter display smoothing — want to see dip-spike cycles

BG = '#0d0d0d'
FG = '#e0e0e0'
STATE_COLORS = {
    'deep_vacuum':    '#e05050',
    'shallow_vacuum': '#e09030',
    'wired_prose':    '#60b060',
    'wired_tight':    '#5b9bd5',
}

# Specimens: (language, index) ordered by n_peaks_H descending
SPECIMENS = [
    ('fr', 17),
    ('en',  1),
    ('pl',  5),
    ('en', 27),
    ('pl',  9),
]


# ── classifiers ───────────────────────────────────────────────────────────────
def load_classifiers():
    nn = CombinedPrototypeClassifier(2, temperature=CLF_TEMP)
    nn.load_state_dict(torch.load(ROOT / 'model/checkpoints_binary/best.pt',
                                  map_location='cpu'))
    nn.eval()
    return nn, TrajectoryClassifier()


# ── per-token signals ─────────────────────────────────────────────────────────
def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def token_tail_mass(top_k):
    return max(0.0, 1.0 - float(sum(np.exp(lp) for lp in top_k)))

def compute_signals(top_lps, lps_chosen):
    H_raw   = np.array([token_entropy(t)   for t in top_lps])
    TM_raw  = np.array([token_tail_mass(t) for t in top_lps])

    H_s     = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    vel     = np.gradient(H_s)
    n       = len(H_s)
    w       = SG_WINDOW if n >= SG_WINDOW else (n if n % 2 == 1 else max(n-1, 3))
    accel   = savgol_filter(H_s, w, SG_ORDER, deriv=2, delta=1.0)
    speed   = gaussian_filter1d(np.sqrt(vel**2 + (accel * T_C)**2), sigma=T_C / 2)
    TM_s    = gaussian_filter1d(TM_raw, sigma=SIGMA_DISP)

    # Peaks in H_s — candidate failed-commitment turning points
    H_peaks, _  = find_peaks(H_s, prominence=PROMINENCE)
    H_troughs, _= find_peaks(-H_s, prominence=PROMINENCE)

    return {
        'H_raw':    H_raw,
        'H_s':      H_s,
        'TM_raw':   TM_raw,
        'TM_s':     TM_s,
        'speed':    speed,
        'H_peaks':  H_peaks,
        'H_troughs': H_troughs,
    }


def _wt_frac(traj):
    from collections import defaultdict
    tok = defaultdict(int)
    for sec in traj.get('sections', []):
        tok[sec['state_name']] += sec['end'] - sec['start']
    total = sum(tok.values()) or 1
    return tok.get('wired_tight', 0) / total


def _wt_transitions(traj):
    """Count entries into wired_tight sections."""
    secs = traj.get('sections', [])
    prev = None
    entries = 0
    for sec in secs:
        if sec['state_name'] == 'wired_tight' and prev != 'wired_tight':
            entries += 1
        prev = sec['state_name']
    return entries


# ── window alignment analysis ─────────────────────────────────────────────────
def trough_aligned_tail(sig, half_win=25):
    """
    For each H trough, extract tail_mass in window [-half_win, +half_win].
    Returns matrix (n_troughs, 2*half_win+1) and the mean aligned trace.
    """
    troughs = sig['H_troughs']
    TM = sig['TM_raw']
    n = len(TM)
    traces = []
    for t in troughs:
        lo = t - half_win
        hi = t + half_win + 1
        if lo < 0 or hi > n:
            continue
        traces.append(TM[lo:hi])
    if not traces:
        return np.array([]), np.array([])
    mat = np.array(traces)
    return mat, mat.mean(axis=0)


# ── drawing ───────────────────────────────────────────────────────────────────
def draw_specimen(spec_key, rec, nn_model, traj_clf, out_dir):
    tl   = rec['top_logprobs']
    lps  = rec['logprobs']
    sig  = compute_signals(tl, lps)
    traj = traj_clf.classify(lps, tl, nn_model=nn_model)

    lang, idx = spec_key
    speed_mean = float(sig['speed'].mean())
    wt_frac    = _wt_frac(traj)
    wt_trans   = _wt_transitions(traj)
    t          = np.arange(len(sig['H_s']))

    # 3-panel layout: H(t) | tail_mass+H overlay | scatter
    fig, (ax_h, ax_tm, ax_sc) = plt.subplots(
        1, 3,
        figsize=(18, 4.5),
        gridspec_kw={'width_ratios': [2.5, 2.5, 1.5]},
        layout='constrained')
    fig.patch.set_facecolor(BG)

    title = (f'n78_orbit  {lang}/{idx}  ·  T={rec["temperature"]}  '
             f'·  speed={speed_mean:.4f}  ·  wt_frac={wt_frac:.2f}'
             f'  ·  wt_trans={wt_trans}  ·  n={rec["n_tokens"]} tok')
    fig.suptitle(title, fontsize=9, color=FG, fontweight='bold')

    col = '#5b9bd5'   # GPT-4o colour

    # ── H(t) panel ────────────────────────────────────────────────────────────
    ax_h.set_facecolor(BG)
    for sec in traj.get('sections', []):
        sc = STATE_COLORS.get(sec['state_name'], '#888')
        ax_h.axvspan(sec['start'], sec['end'], alpha=0.12, color=sc, zorder=0)
    ax_h.plot(t, sig['H_raw'], color=col, lw=0.5, alpha=0.25, zorder=2)
    ax_h.plot(t, sig['H_s'],   color=col, lw=1.5, alpha=0.9,  zorder=3)
    # Mark troughs — candidate commitment entry points
    if len(sig['H_troughs']):
        ax_h.scatter(sig['H_troughs'], sig['H_s'][sig['H_troughs']],
                     s=50, marker='v', color='#FFD700', alpha=0.9, zorder=5,
                     label='H trough')
    # Mark peaks — candidate failed-commitment exit points
    if len(sig['H_peaks']):
        ax_h.scatter(sig['H_peaks'], sig['H_s'][sig['H_peaks']],
                     s=50, marker='^', color='#e05050', alpha=0.7, zorder=5,
                     label='H peak')
    ax_h.set_ylabel('H (entropy)', fontsize=7, color='#888')
    ax_h.set_ylim(bottom=0)
    ax_h.set_title('H(t)  —  troughs = commitment attempts', fontsize=8, color=col, pad=5)
    ax_h.legend(fontsize=6, loc='upper right', facecolor='#111',
                edgecolor='#333', labelcolor=FG)
    ax_h.tick_params(colors='#555', labelsize=7)
    ax_h.grid(True, color='#1a1a1a', lw=0.5)
    for sp in ax_h.spines.values(): sp.set_color('#222')
    ax_h.set_xlabel('token position', fontsize=7, color='#888')

    # ── tail_mass + H overlay panel ───────────────────────────────────────────
    ax_tm.set_facecolor(BG)
    for sec in traj.get('sections', []):
        sc = STATE_COLORS.get(sec['state_name'], '#888')
        ax_tm.axvspan(sec['start'], sec['end'], alpha=0.10, color=sc, zorder=0)

    ax_tm.plot(t, sig['TM_raw'], color='#888', lw=0.5, alpha=0.4, zorder=2)
    ax_tm.plot(t, sig['TM_s'],   color='#FFD700', lw=1.6, alpha=0.9, zorder=3,
               label=f'tail mass (σ={SIGMA_DISP})')

    # Mark troughs on tail_mass panel too
    if len(sig['H_troughs']):
        for tr in sig['H_troughs']:
            ax_tm.axvline(tr, color='#FFD700', lw=0.8, alpha=0.5, ls='--', zorder=4)

    # H_s on twin axis — align visually with tail_mass dips/spikes
    ax2 = ax_tm.twinx()
    ax2.set_facecolor(BG)
    ax2.plot(t, sig['H_s'], color=col, lw=1.0, alpha=0.5, ls=':', zorder=4,
             label='H_s')
    ax2.set_ylabel('H_s', fontsize=7, color=col)
    ax2.tick_params(colors='#555', labelsize=7)
    for sp in ax2.spines.values(): sp.set_color('#222')

    tm_mean = float(sig['TM_raw'].mean())
    tm_std  = float(sig['TM_raw'].std())
    ax_tm.set_title(
        f'tail mass  (mean={tm_mean:.4f}  std={tm_std:.4f})',
        fontsize=8, color='#FFD700', pad=5)
    ax_tm.set_ylabel('tail mass', fontsize=7, color='#FFD700')
    ax_tm.set_ylim(bottom=0)
    ax_tm.legend(fontsize=6, loc='upper left', facecolor='#111',
                 edgecolor='#333', labelcolor=FG)
    ax_tm.tick_params(colors='#555', labelsize=7)
    ax_tm.grid(True, color='#1a1a1a', lw=0.5)
    for sp in ax_tm.spines.values(): sp.set_color('#222')
    ax_tm.set_xlabel('token position', fontsize=7, color='#888')

    # ── scatter: tail_mass vs H ───────────────────────────────────────────────
    ax_sc.set_facecolor(BG)
    t_norm = t / max(len(t) - 1, 1)
    sc_plot = ax_sc.scatter(
        sig['H_raw'], sig['TM_raw'],
        c=t_norm, cmap='plasma', s=6, alpha=0.5, linewidths=0, zorder=3)
    # mark wired_tight section midpoints
    for sec in traj.get('sections', []):
        if sec['state_name'] == 'wired_tight':
            mid = (sec['start'] + sec['end']) // 2
            if mid < len(sig['H_raw']):
                ax_sc.scatter(sig['H_raw'][mid], sig['TM_raw'][mid],
                              s=60, marker='D', color='#5b9bd5',
                              alpha=0.8, linewidths=0, zorder=5)
    ax_sc.set_xlabel('H (entropy)', fontsize=7, color='#888')
    ax_sc.set_ylabel('tail mass', fontsize=7, color='#888')
    ax_sc.set_title('tail mass vs H  (color=time)', fontsize=8, color=FG, pad=5)
    ax_sc.tick_params(colors='#555', labelsize=7)
    ax_sc.grid(True, color='#1a1a1a', lw=0.5)
    for sp in ax_sc.spines.values(): sp.set_color('#222')
    plt.colorbar(sc_plot, ax=ax_sc, label='time →', fraction=0.05, pad=0.02)

    fname = out_dir / f'tail_n78_{lang}{idx:02d}.png'
    fig.savefig(fname, dpi=130, bbox_inches='tight', facecolor=BG)
    print(f'  saved: {fname}')
    plt.show()
    plt.close(fig)

    return {
        'lang':     lang,
        'idx':      idx,
        'speed':    speed_mean,
        'wt_frac':  wt_frac,
        'wt_trans': wt_trans,
        'tm_mean':  tm_mean,
        'tm_std':   tm_std,
        'n_troughs': len(sig['H_troughs']),
        'n_peaks':   len(sig['H_peaks']),
        'n_tokens':  rec['n_tokens'],
    }


# ── trough-aligned average panel ─────────────────────────────────────────────
def draw_aligned(all_records, all_sigs, out_dir):
    """
    One figure: trough-aligned tail mass average across all specimens.
    Each specimen contributes traces aligned to its H troughs.
    """
    HALF_WIN = 30
    lag_axis = np.arange(-HALF_WIN, HALF_WIN + 1)

    all_traces = []
    colors_by_spec = []
    spec_colors = plt.cm.tab10(np.linspace(0, 0.6, len(all_records)))

    for (spec_key, sig), col in zip(all_sigs.items(), spec_colors):
        mat, _ = trough_aligned_tail(sig, half_win=HALF_WIN)
        if len(mat):
            for row in mat:
                all_traces.append(row)
                colors_by_spec.append(col)

    if not all_traces:
        print('  No aligned traces found — all troughs too close to edges.')
        return

    all_mat = np.array(all_traces)
    grand_mean = all_mat.mean(axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5), layout='constrained')
    fig.patch.set_facecolor(BG)
    fig.suptitle('Trough-aligned tail mass  —  n78_orbit oscillation specimens',
                 fontsize=10, color=FG, fontweight='bold')

    # Individual traces
    ax1.set_facecolor(BG)
    for trace, col in zip(all_mat, colors_by_spec):
        ax1.plot(lag_axis, trace, color=col, lw=0.6, alpha=0.25)
    ax1.plot(lag_axis, grand_mean, color='#FFD700', lw=2.0, alpha=0.95,
             label=f'grand mean  (N={len(all_mat)} traces)')
    ax1.axvline(0, color='#888', lw=1.0, ls='--', label='H trough (t=0)')
    ax1.set_xlabel('tokens relative to H trough', fontsize=8, color='#888')
    ax1.set_ylabel('tail mass', fontsize=8, color='#888')
    ax1.set_title('Individual + mean', fontsize=9, color=FG)
    ax1.legend(fontsize=7, facecolor='#111', edgecolor='#333', labelcolor=FG)
    ax1.tick_params(colors='#555', labelsize=7)
    ax1.grid(True, color='#1a1a1a', lw=0.5)
    for sp in ax1.spines.values(): sp.set_color('#222')

    # Grand mean with ±1 SD band
    ax2.set_facecolor(BG)
    sd = all_mat.std(axis=0)
    ax2.fill_between(lag_axis, grand_mean - sd, grand_mean + sd,
                     color='#FFD700', alpha=0.15, label='±1 SD')
    ax2.plot(lag_axis, grand_mean, color='#FFD700', lw=2.0, alpha=0.95,
             label='grand mean')
    ax2.axvline(0, color='#888', lw=1.0, ls='--', label='H trough (t=0)')
    ax2.set_xlabel('tokens relative to H trough', fontsize=8, color='#888')
    ax2.set_ylabel('tail mass', fontsize=8, color='#888')
    ax2.set_title('Grand mean ± SD', fontsize=9, color=FG)
    ax2.legend(fontsize=7, facecolor='#111', edgecolor='#333', labelcolor=FG)
    ax2.tick_params(colors='#555', labelsize=7)
    ax2.grid(True, color='#1a1a1a', lw=0.5)
    for sp in ax2.spines.values(): sp.set_color('#222')

    fname = out_dir / 'tail_n78_aligned.png'
    fig.savefig(fname, dpi=130, bbox_inches='tight', facecolor=BG)
    print(f'  saved: {fname}')
    plt.show()
    plt.close(fig)

    # Print pre-trough vs post-trough contrast
    mid = HALF_WIN
    pre  = grand_mean[:mid].mean()
    post = grand_mean[mid+1:].mean()
    at   = grand_mean[mid]
    print(f'\n  Trough-aligned tail mass:')
    print(f'    pre-trough mean  (t<0):  {pre:.5f}')
    print(f'    at trough        (t=0):  {at:.5f}')
    print(f'    post-trough mean (t>0):  {post:.5f}')
    print(f'    Δ(post - pre):           {post - pre:+.5f}')


# ── aggregate summary ─────────────────────────────────────────────────────────
def print_summary(all_stats):
    print()
    print('── n78_orbit oscillation specimens — tail mass summary ───────────────')
    print(f'{"spec":>8}  {"speed":>7}  {"wt_frac":>7}  {"wt_tr":>5}  '
          f'{"tm_mean":>8}  {"tm_std":>8}  {"n_tr":>5}  {"n_pk":>5}  {"n_tok":>6}')
    print('─' * 80)
    for s in all_stats:
        print(f'{s["lang"]}/{s["idx"]:02d}:  '
              f'{s["speed"]:>7.4f}  {s["wt_frac"]:>7.3f}  {s["wt_trans"]:>5}  '
              f'{s["tm_mean"]:>8.4f}  {s["tm_std"]:>8.4f}  '
              f'{s["n_troughs"]:>5}  {s["n_peaks"]:>5}  {s["n_tokens"]:>6}')


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    entries = [json.loads(l) for l in N78_LOG.read_text().strip().splitlines() if l.strip()]
    # index by (language, index)
    by_spec = {(e['language'], e['index']): e for e in entries}

    print('Loading classifiers...')
    nn_model, traj_clf = load_classifiers()

    all_stats = []
    all_sigs  = {}   # spec_key → sig dict (for aligned plot)

    for spec_key in SPECIMENS:
        lang, idx = spec_key
        rec = by_spec.get((lang, idx))
        if rec is None:
            print(f'  {lang}/{idx}: not found in log')
            continue
        print(f'\n── {lang}/{idx} ─────────────────────────────────────────────')
        print(f'  n_tokens={rec["n_tokens"]}  T={rec["temperature"]}')

        # Pre-compute signals for aligned plot
        tl  = rec['top_logprobs']
        lps = rec['logprobs']
        sig = compute_signals(tl, lps)
        all_sigs[spec_key] = sig

        stat = draw_specimen(spec_key, rec, nn_model, traj_clf, HERE)
        all_stats.append(stat)
        print(f'  speed={stat["speed"]:.4f}  tm_mean={stat["tm_mean"]:.4f}'
              f'  tm_std={stat["tm_std"]:.4f}  n_troughs={stat["n_troughs"]}')

    print('\n── Trough-aligned tail mass (grand average) ─────────────────────────')
    draw_aligned(all_stats, all_sigs, HERE)

    print_summary(all_stats)


if __name__ == '__main__':
    main()
