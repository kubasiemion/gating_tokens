"""
run_pro.py — tail mass traces for Gemini 2.5 Pro (with thinking) responses
05_tail_trace/

Hypothesis: after the thinking phase, the output tokens have a thinner tail
because the model resolved path uncertainty during thinking. The contender
portfolio is managed before the first visible token.

Data: classify_binary_pro_log.jsonl (9 full-length Pro responses, budget 128–700)
Reference: classify_compare_log entries 62–64 (Flash + GPT-4o on same math content)

For each Pro response plots:
  - tail mass trace (raw + smoothed) with H_s overlay
  - vertical marker at token 50 to show opening vs body contrast

Aggregate: first-50 vs rest tail mass per response, vs Flash/GPT-4o baselines

Usage:
    cd classifier
    python experiments/05_tail_trace/run_pro.py
"""

import json, sys
import numpy as np
import matplotlib
matplotlib.rcParams['figure.dpi'] = 110
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

ROOT  = Path(__file__).parents[2]
HERE  = Path(__file__).parent
LOG   = ROOT / 'classify_binary_pro_log.jsonl'
CLOG  = ROOT / 'classify_compare_log.jsonl'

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
CLF_TEMP   = 2.0
SIGMA_TM   = 6
OPEN_WIN   = 50      # tokens considered "opening" — potentially pre-committed by thinking

BG = '#0d0d0d'
FG = '#e0e0e0'
STATE_COLORS = {
    'deep_vacuum':    '#e05050',
    'shallow_vacuum': '#e09030',
    'wired_prose':    '#60b060',
    'wired_tight':    '#5b9bd5',
}
COL_PRO   = '#c084fc'   # purple for Pro
COL_FLASH = '#e08030'
COL_GPT   = '#5b9bd5'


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

def compute_signals(top_lps):
    H_raw  = np.array([token_entropy(t)   for t in top_lps])
    TM_raw = np.array([token_tail_mass(t) for t in top_lps])
    H_s    = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    TM_s   = gaussian_filter1d(TM_raw, sigma=SIGMA_TM)
    return H_raw, H_s, TM_raw, TM_s


def _wt_frac(traj):
    from collections import defaultdict
    tok = defaultdict(int)
    for sec in (traj or {}).get('sections', []):
        tok[sec['state_name']] += sec['end'] - sec['start']
    total = sum(tok.values()) or 1
    return tok.get('wired_tight', 0) / total


# ── draw one Pro trace ────────────────────────────────────────────────────────
def draw_pro(idx, rec, nn_model, traj_clf, out_dir):
    top_lps = rec['top_lps']
    lps     = rec['logprobs']
    H_raw, H_s, TM_raw, TM_s = compute_signals(top_lps)
    traj    = traj_clf.classify(lps, top_lps, nn_model=nn_model)
    wt      = _wt_frac(traj)
    t       = np.arange(len(H_s))
    n       = len(t)
    budget  = rec.get('thinking_budget', '—')
    prompt  = ' '.join(rec.get('prompt', '').split())[:80]

    tm_mean  = TM_raw.mean()
    tm_open  = TM_raw[:OPEN_WIN].mean() if n >= OPEN_WIN else TM_raw.mean()
    tm_body  = TM_raw[OPEN_WIN:].mean() if n >  OPEN_WIN else float('nan')

    fig, (ax_tm, ax_sc) = plt.subplots(
        1, 2,
        figsize=(14, 4),
        gridspec_kw={'width_ratios': [3, 1.2]},
        layout='constrained')
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        f'[Pro {idx}]  budget={budget}  ·  n={n}  ·  wt_frac={wt:.2f}\n'
        f'"{prompt}"',
        fontsize=8, color=FG, fontweight='bold')

    # ── tail mass + H overlay ─────────────────────────────────────────────────
    ax_tm.set_facecolor(BG)
    for sec in (traj or {}).get('sections', []):
        sc = STATE_COLORS.get(sec['state_name'], '#888')
        ax_tm.axvspan(sec['start'], sec['end'], alpha=0.10, color=sc, zorder=0)

    ax_tm.plot(t, TM_raw, color='#888', lw=0.5, alpha=0.4, zorder=2)
    ax_tm.plot(t, TM_s,   color='#FFD700', lw=1.6, alpha=0.9, zorder=3,
               label=f'tail mass  mean={tm_mean:.5f}')

    # opening window marker
    if n > OPEN_WIN:
        ax_tm.axvline(OPEN_WIN, color='#cc6688', lw=1.0, ls='--', alpha=0.8,
                      label=f'token {OPEN_WIN}  open={tm_open:.5f}  body={tm_body:.5f}')
        ax_tm.axvspan(0, OPEN_WIN, color='#cc6688', alpha=0.04, zorder=0)

    # H on twin axis
    ax2 = ax_tm.twinx()
    ax2.set_facecolor(BG)
    ax2.plot(t, H_s, color=COL_PRO, lw=1.0, alpha=0.5, ls=':', zorder=4, label='H_s')
    ax2.set_ylabel('H_s', fontsize=7, color=COL_PRO)
    ax2.tick_params(colors='#555', labelsize=7)
    for sp in ax2.spines.values(): sp.set_color('#222')

    ax_tm.set_ylabel('tail mass', fontsize=7, color='#FFD700')
    ax_tm.set_ylim(bottom=0)
    ax_tm.set_xlabel('token position', fontsize=7, color='#888')
    ax_tm.legend(fontsize=6, loc='upper right', facecolor='#111',
                 edgecolor='#333', labelcolor=FG)
    ax_tm.tick_params(colors='#555', labelsize=7)
    ax_tm.grid(True, color='#1a1a1a', lw=0.5)
    for sp in ax_tm.spines.values(): sp.set_color('#222')

    # ── scatter ───────────────────────────────────────────────────────────────
    ax_sc.set_facecolor(BG)
    t_norm = t / max(n - 1, 1)
    sc_plot = ax_sc.scatter(H_raw, TM_raw, c=t_norm, cmap='plasma',
                            s=5, alpha=0.5, linewidths=0, zorder=3)
    ax_sc.set_xlabel('H (entropy)', fontsize=7, color='#888')
    ax_sc.set_ylabel('tail mass',   fontsize=7, color='#888')
    ax_sc.set_title('tail vs H  (color=time)', fontsize=8, color=FG, pad=5)
    ax_sc.tick_params(colors='#555', labelsize=7)
    ax_sc.grid(True, color='#1a1a1a', lw=0.5)
    for sp in ax_sc.spines.values(): sp.set_color('#222')
    plt.colorbar(sc_plot, ax=ax_sc, fraction=0.05, pad=0.02, label='time →')

    fname = out_dir / f'tail_pro_{idx:02d}.png'
    fig.savefig(fname, dpi=130, bbox_inches='tight', facecolor=BG)
    print(f'  saved: {fname}')
    plt.show()
    plt.close(fig)

    return {
        'idx':     idx,
        'budget':  budget,
        'n':       n,
        'wt_frac': wt,
        'tm_mean': float(tm_mean),
        'tm_open': float(tm_open),
        'tm_body': float(tm_body),
        'prompt':  rec.get('prompt', '')[:55],
    }


# ── comparison figure: Pro vs Flash vs GPT-4o ────────────────────────────────
def draw_comparison(pro_stats, out_dir):
    """
    Bar chart: tm_mean per response, coloured by model type.
    Includes Flash and GPT-4o baselines from classify_compare_log entries 62–64.
    """
    # Load Flash/GPT-4o baselines
    base_entries = [json.loads(l) for l in CLOG.read_text().strip().splitlines() if l.strip()]
    baselines = []
    for idx in [62, 63, 64]:
        e = base_entries[idx]
        for model, rec in e['responses'].items():
            top_lps = rec['top_logprobs']
            tm = np.array([token_tail_mass(t) for t in top_lps])
            baselines.append({
                'label': f'{model[:3]}[{idx}]',
                'tm_mean': float(tm.mean()),
                'color': COL_GPT if 'gpt' in model else COL_FLASH,
            })

    fig, ax = plt.subplots(figsize=(14, 4), layout='constrained')
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    bars = []
    labels = []
    colors = []
    # Pro entries
    for s in pro_stats:
        bars.append(s['tm_mean'])
        labels.append(f'Pro[{s["idx"]}]\nb={s["budget"]}')
        colors.append(COL_PRO)
    # baselines
    for b in baselines:
        bars.append(b['tm_mean'])
        labels.append(b['label'])
        colors.append(b['color'])

    x = np.arange(len(bars))
    rects = ax.bar(x, bars, color=colors, alpha=0.75, edgecolor='#333', linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6, color=FG, rotation=30, ha='right')
    ax.set_ylabel('tail mass mean', fontsize=8, color='#888')
    ax.set_title('Tail mass mean — Pro (purple) vs Flash (orange) vs GPT-4o (blue)',
                 fontsize=9, color=FG)
    ax.tick_params(colors='#555', labelsize=7)
    ax.grid(True, axis='y', color='#1a1a1a', lw=0.5)
    for sp in ax.spines.values(): sp.set_color('#222')

    fname = out_dir / 'tail_pro_comparison.png'
    fig.savefig(fname, dpi=130, bbox_inches='tight', facecolor=BG)
    print(f'  saved: {fname}')
    plt.show()
    plt.close(fig)


# ── aggregate print ───────────────────────────────────────────────────────────
def print_summary(stats):
    print()
    print('── Gemini 2.5 Pro tail mass — opening vs body ────────────────────────────')
    print(f'{"idx":>4}  {"budget":>6}  {"n":>5}  {"tm_mean":>8}  '
          f'{"tm_open[0-50]":>14}  {"tm_body[50+]":>12}  {"Δ(body-open)":>13}')
    print('─' * 80)
    for s in stats:
        delta = s['tm_body'] - s['tm_open']
        print(f'{s["idx"]:>4}  {str(s["budget"]):>6}  {s["n"]:>5}  '
              f'{s["tm_mean"]:>8.5f}  {s["tm_open"]:>14.5f}  '
              f'{s["tm_body"]:>12.5f}  {delta:>+13.5f}  {s["prompt"][:40]!r}')

    opens = [s['tm_open'] for s in stats if not np.isnan(s['tm_open'])]
    bodies = [s['tm_body'] for s in stats if not np.isnan(s['tm_body'])]
    print()
    print(f'  mean tm_open:  {np.mean(opens):.5f}')
    print(f'  mean tm_body:  {np.mean(bodies):.5f}')
    print(f'  Δ (body−open): {np.mean(bodies) - np.mean(opens):+.5f}')


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    raw = [json.loads(l) for l in LOG.read_text().strip().splitlines() if l.strip()]
    full = [e for e in raw if e.get('n_tokens', 0) > 200]

    print(f'Loading classifiers...')
    nn_model, traj_clf = load_classifiers()

    stats = []
    for i, rec in enumerate(full):
        print(f'\n── Pro entry {i} ─────────────────────────────────────────────')
        print(f'  budget={rec.get("thinking_budget")}  n={rec["n_tokens"]}')
        print(f'  prompt: {rec.get("prompt","")[:70]}')
        s = draw_pro(i, rec, nn_model, traj_clf, HERE)
        stats.append(s)
        print(f'  tm_mean={s["tm_mean"]:.5f}  open={s["tm_open"]:.5f}  body={s["tm_body"]:.5f}')

    print('\n── Comparison figure ────────────────────────────────────────────────')
    draw_comparison(stats, HERE)

    print_summary(stats)


if __name__ == '__main__':
    main()
