"""
run.py — tail mass history over tight attractor trajectories
05_tail_trace/

Uses the three Cantor entries from classify_compare_log (entries 62-64):
  entry 62: "Prove..."         GPT-4o speed=0.152 (loose) | Gemini speed=0.089 (tight)
  entry 63: "Udowodnij..."     GPT-4o speed=0.111          | Gemini speed=0.107
  entry 64: "Demonstrate..."   GPT-4o speed=0.117          | Gemini speed=0.093

For each response computes per-token:
  - H(t):         entropy of top-5 distribution
  - tail_mass(t): probability mass outside top-5
  - orbital speed(t): local orbital speed from carrier_freq pipeline

Produces one figure per entry (saved + displayed).

Usage:
    cd classifier
    python experiments/05_tail_trace/run.py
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
LOG  = ROOT / 'classify_compare_log.jsonl'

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
SIGMA_DISP = 8     # display smoothing for tail_mass

BG = '#0d0d0d'
FG = '#e0e0e0'
STATE_COLORS = {
    'deep_vacuum':    '#e05050',
    'shallow_vacuum': '#e09030',
    'wired_prose':    '#60b060',
    'wired_tight':    '#5b9bd5',
}
MODEL_COLORS = {
    'gpt-4o':           '#5b9bd5',
    'gemini-2.5-flash': '#e08030',
}

CANTOR_ENTRIES = [62, 63, 64]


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
    """Probability mass outside the top-K tokens."""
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

    return {
        'H_raw':    H_raw,
        'H_s':      H_s,
        'TM_raw':   TM_raw,
        'TM_s':     TM_s,
        'speed':    speed,
    }


# ── drawing ───────────────────────────────────────────────────────────────────
def draw_entry(entry_idx, entry, nn_model, traj_clf, out_dir):
    models   = [m for m in ['gpt-4o', 'gemini-2.5-flash']
                if m in entry.get('responses', {})]
    n_models = len(models)
    if n_models == 0:
        return

    fig, axes = plt.subplots(
        n_models, 3,
        figsize=(18, 4.5 * n_models),
        gridspec_kw={'width_ratios': [2.5, 2.5, 1.5]},
        layout='constrained')
    fig.patch.set_facecolor(BG)
    if n_models == 1:
        axes = [axes]

    prompt_short = ' '.join(entry['prompt'].split())[:90]
    fig.suptitle(
        f'[entry {entry_idx}]  T={entry.get("temperature")}  '
        f'"{prompt_short}"',
        fontsize=9, color=FG, fontweight='bold')

    for row, model in enumerate(models):
        rec  = entry['responses'][model]
        col  = MODEL_COLORS.get(model, '#aaa')
        tl   = rec['top_logprobs']
        lps  = rec['logprobs']
        sig  = compute_signals(tl, lps)
        traj = traj_clf.classify(lps, tl, nn_model=nn_model)

        speed_mean = float(sig['speed'].mean())
        wt_frac    = _wt_frac(traj)
        t          = np.arange(len(sig['H_s']))

        ax_h, ax_tm, ax_sc = axes[row]

        # ── H(t) panel ────────────────────────────────────────────────────────
        ax_h.set_facecolor(BG)
        for sec in traj.get('sections', []):
            sc = STATE_COLORS.get(sec['state_name'], '#888')
            ax_h.axvspan(sec['start'], sec['end'], alpha=0.10, color=sc, zorder=0)
        for tk in np.arange(0, len(sig['H_s']), T_C):
            ax_h.axvline(tk, color='#1e2e1e', lw=0.5, alpha=0.6, zorder=1)
        ax_h.plot(t, sig['H_raw'], color=col, lw=0.6, alpha=0.3, zorder=2)
        ax_h.plot(t, sig['H_s'],   color=col, lw=1.6, alpha=0.9, zorder=3,
                  label=f'H_s  (σ={SIGMA_H})')
        ax_h.set_ylabel('H (entropy)', fontsize=7, color='#888')
        ax_h.set_ylim(bottom=0)
        ax_h.set_title(
            f'{model}  ·  speed={speed_mean:.4f}  ·  wt_frac={wt_frac:.2f}'
            f'  ·  n={rec["n_tokens"]} tok',
            fontsize=8, color=col, pad=5)
        ax_h.legend(fontsize=6, loc='upper right', facecolor='#111',
                    edgecolor='#333', labelcolor=FG)
        ax_h.tick_params(colors='#555', labelsize=7)
        ax_h.grid(True, color='#1a1a1a', lw=0.5)
        for sp in ax_h.spines.values(): sp.set_color('#222')
        ax_h.set_xlabel('token position', fontsize=7, color='#888')

        # ── tail_mass(t) panel ────────────────────────────────────────────────
        ax_tm.set_facecolor(BG)
        for sec in traj.get('sections', []):
            sc = STATE_COLORS.get(sec['state_name'], '#888')
            ax_tm.axvspan(sec['start'], sec['end'], alpha=0.10, color=sc, zorder=0)
        ax_tm.plot(t, sig['TM_raw'], color='#888', lw=0.5, alpha=0.4, zorder=2)
        ax_tm.plot(t, sig['TM_s'],   color='#FFD700', lw=1.6, alpha=0.9, zorder=3,
                   label=f'tail mass (smoothed)')

        # orbital speed on twin axis
        ax2 = ax_tm.twinx()
        ax2.set_facecolor(BG)
        ax2.plot(t, sig['speed'], color='#cc6688', lw=1.2, alpha=0.7,
                 ls='--', label='orbital speed', zorder=4)
        ax2.set_ylabel('orbital speed', fontsize=7, color='#cc6688')
        ax2.tick_params(colors='#555', labelsize=7)
        for ref in [0.120, 0.136]:
            ax2.axhline(ref, color='#333', lw=0.6, ls=':', alpha=0.8)
        for sp in ax2.spines.values(): sp.set_color('#222')

        tm_mean = float(sig['TM_raw'].mean())
        ax_tm.set_title(
            f'tail mass  (mean={tm_mean:.4f})',
            fontsize=8, color='#FFD700', pad=5)
        ax_tm.set_ylabel('tail mass', fontsize=7, color='#FFD700')
        ax_tm.set_ylim(bottom=0)
        ax_tm.legend(fontsize=6, loc='upper left', facecolor='#111',
                     edgecolor='#333', labelcolor=FG)
        ax_tm.tick_params(colors='#555', labelsize=7)
        ax_tm.grid(True, color='#1a1a1a', lw=0.5)
        for sp in ax_tm.spines.values(): sp.set_color('#222')
        ax_tm.set_xlabel('token position', fontsize=7, color='#888')

        # ── scatter: tail_mass vs H ───────────────────────────────────────────
        ax_sc.set_facecolor(BG)
        t_norm = t / max(len(t) - 1, 1)
        sc_plot = ax_sc.scatter(
            sig['H_raw'], sig['TM_raw'],
            c=t_norm, cmap='plasma', s=6, alpha=0.5, linewidths=0, zorder=3)
        # mark entry/exit of wired_tight sections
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

    fname = out_dir / f'tail_trace_entry{entry_idx}.png'
    fig.savefig(fname, dpi=130, bbox_inches='tight', facecolor=BG)
    print(f'  saved: {fname}')
    plt.show()
    plt.close(fig)


def _wt_frac(traj):
    from collections import defaultdict
    tok = defaultdict(int)
    for sec in traj.get('sections', []):
        tok[sec['state_name']] += sec['end'] - sec['start']
    total = sum(tok.values()) or 1
    return tok.get('wired_tight', 0) / total


# ── aggregate: tail_mass stats per (model, speed_zone) ───────────────────────
def print_aggregate(all_stats):
    print()
    print('── Aggregate: mean tail mass by model and speed zone ─────────────────')
    print(f'{"entry":>6}  {"model":<22}  {"speed":>7}  {"tm_mean":>8}  '
          f'{"tm_in_wt":>9}  {"tm_out_wt":>10}  {"wt_frac":>8}')
    print('─' * 80)
    for s in all_stats:
        print(f'{s["entry"]:>6}  {s["model"]:<22}  {s["speed"]:>7.4f}  '
              f'{s["tm_mean"]:>8.4f}  {s["tm_in_wt"]:>9.4f}  '
              f'{s["tm_out_wt"]:>10.4f}  {s["wt_frac"]:>8.3f}')

    # correlation: speed vs tm_mean
    speeds  = [s['speed']   for s in all_stats]
    tm_mean = [s['tm_mean'] for s in all_stats]
    if len(speeds) > 2:
        from scipy.stats import pearsonr, spearmanr
        r_p, p_p = pearsonr(speeds, tm_mean)
        r_s, p_s = spearmanr(speeds, tm_mean)
        print()
        print(f'  Pearson  r(speed, tm_mean) = {r_p:+.3f}  p={p_p:.3f}')
        print(f'  Spearman r(speed, tm_mean) = {r_s:+.3f}  p={p_s:.3f}')


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    entries = [json.loads(l) for l in LOG.read_text().strip().splitlines() if l.strip()]

    print('Loading classifiers...')
    nn_model, traj_clf = load_classifiers()

    all_stats = []

    for idx in CANTOR_ENTRIES:
        if idx >= len(entries):
            print(f'Entry {idx} not found in log ({len(entries)} entries).')
            continue
        entry = entries[idx]
        print(f'\n── Entry {idx} ─────────────────────────────────────────────')
        print(f'  prompt: {entry["prompt"][:80]}')
        print(f'  T={entry.get("temperature")}')

        # compute and report per-model stats before drawing
        for model in ['gpt-4o', 'gemini-2.5-flash']:
            rec = entry['responses'].get(model)
            if not rec:
                continue
            tl   = rec['top_logprobs']
            lps  = rec['logprobs']
            sig  = compute_signals(tl, lps)
            traj = traj_clf.classify(lps, tl, nn_model=nn_model)
            wt   = _wt_frac(traj)

            # tail mass inside vs outside wired_tight sections
            in_wt = []; out_wt = []
            wt_mask = np.zeros(len(sig['TM_raw']), dtype=bool)
            for sec in traj.get('sections', []):
                if sec['state_name'] == 'wired_tight':
                    wt_mask[sec['start']:sec['end']] = True
            in_wt  = sig['TM_raw'][wt_mask]
            out_wt = sig['TM_raw'][~wt_mask]

            stat = {
                'entry':     idx,
                'model':     model,
                'speed':     float(sig['speed'].mean()),
                'tm_mean':   float(sig['TM_raw'].mean()),
                'tm_in_wt':  float(in_wt.mean())  if len(in_wt)  > 0 else float('nan'),
                'tm_out_wt': float(out_wt.mean()) if len(out_wt) > 0 else float('nan'),
                'wt_frac':   wt,
            }
            all_stats.append(stat)
            print(f'  {model:<24}  speed={stat["speed"]:.4f}  '
                  f'tm_mean={stat["tm_mean"]:.4f}  '
                  f'tm_in_wt={stat["tm_in_wt"]:.4f}  '
                  f'tm_out_wt={stat["tm_out_wt"]:.4f}')

        draw_entry(idx, entry, nn_model, traj_clf, HERE)

    print_aggregate(all_stats)


if __name__ == '__main__':
    main()
