#!/usr/bin/env python3
"""
Experiment 19 — Sparse orbital knots: gate-event phase portrait.

Replaces the continuous (H, dH/dt) orbital loops with a Poincaré-section
visualization: only gate-events (Otsu threshold crossings) are plotted in
phase space. The continuous SHC trajectory becomes implied structure;
the gate-events are its visible intersections with the gate surface.

  glow       — KDE recurrence density of gate-event positions
  color      — temporal position within response (early → late)
  arrows     — local phase-space velocity (dH/dt, d²H/dt²) at each gate-event

Constellations, orbital shells, transit corridors emerge.
The eye reconstructs the loop. The plot is honest.

Usage:
    cd classifier
    python experiments/19_gate_portrait/gate_portrait.py
    python experiments/19_gate_portrait/gate_portrait.py --mode overlay
    python experiments/19_gate_portrait/gate_portrait.py --mode compare
    python experiments/19_gate_portrait/gate_portrait.py --lang ja
"""

import json, math, argparse
import numpy as np
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

BG      = '#07070f'
GRID_C  = '#1a1a2e'

BASE   = Path(__file__).parents[2]
SOURCE = BASE / 'experiments/01_carrier_freq/09_n78_orbit/responses_n78.jsonl'

LANG_CMAP = {
    'en': 'plasma', 'fr': 'viridis', 'de': 'cividis',
    'ja': 'inferno', 'zh': 'magma',  'pl': 'twilight_shifted',
}


# ── signal ─────────────────────────────────────────────────────────────────
def token_entropy(top_lps):
    lps = np.array(top_lps, dtype=float)
    lse = lps[0] + math.log(sum(math.exp(lp - lps[0]) for lp in lps))
    ps  = np.exp(lps - lse)
    return float(-np.sum(ps * np.log(ps + 1e-12)))

def otsu_threshold(h):
    counts, edges = np.histogram(h, bins=256)
    centres = (edges[:-1] + edges[1:]) / 2.0
    w      = counts / float(counts.sum())
    w_cum  = np.cumsum(w)
    mu_cum = np.cumsum(w * centres)
    mu_tot = mu_cum[-1]
    w0  = w_cum[:-1]; w1 = 1.0 - w0
    mu0 = np.where(w0 > 1e-9, mu_cum[:-1] / w0, 0.0)
    mu1 = np.where(w1 > 1e-9, (mu_tot - mu_cum[:-1]) / w1, 0.0)
    var = w0 * w1 * (mu0 - mu1) ** 2
    return float(centres[np.argmax(var)])

def compute_signals(entry):
    h    = np.array([token_entropy(t) for t in entry['top_logprobs']])
    dh   = np.gradient(h)
    d2h  = np.gradient(dh)
    theta = otsu_threshold(h)
    gate = h > theta
    return h, dh, d2h, gate, theta


# ── core plotter ───────────────────────────────────────────────────────────
def plot_constellation(ax, h_g, dh_g, d2h_g, t_norm,
                       cmap='plasma', title='',
                       arrow_scale=None, n_kde_levels=12,
                       arrow_stride=3, max_pts=600):
    """Plot gate-events as a Poincaré constellation in (H, dH/dt) space."""
    ax.set_facecolor(BG)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID_C)
    ax.tick_params(colors='#aaaacc', labelsize=7)
    ax.xaxis.label.set_color('#aaaacc')
    ax.yaxis.label.set_color('#aaaacc')
    ax.grid(True, color=GRID_C, linewidth=0.4, alpha=0.5)

    if len(h_g) < 5:
        ax.set_title(title, fontsize=8, color='#aaaacc')
        return None

    # subsample for overlay/compare modes to keep structure visible
    if len(h_g) > max_pts:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(h_g), max_pts, replace=False)
        idx.sort()
        h_g, dh_g, d2h_g, t_norm = h_g[idx], dh_g[idx], d2h_g[idx], t_norm[idx]

    # ── KDE glow: tight bandwidth to reveal clusters ───────────────────
    try:
        # use Scott's rule scaled down for sharper peaks
        bw = max(0.08, 0.9 * len(h_g)**(-1/6))
        kde  = gaussian_kde(np.vstack([h_g, dh_g]), bw_method=bw)
        h_lo,  h_hi  = h_g.min()  - 0.06, h_g.max()  + 0.06
        dh_lo, dh_hi = dh_g.min() - 0.04, dh_g.max() + 0.04
        hh, dhh = np.mgrid[h_lo:h_hi:120j, dh_lo:dh_hi:120j]
        Z = kde(np.vstack([hh.ravel(), dhh.ravel()])).reshape(hh.shape)
        # log scale to suppress background, amplify peaks
        Z = np.log1p(Z / Z.max() * 30) / np.log1p(30)
        ax.contourf(hh, dhh, Z, levels=n_kde_levels,
                    cmap='hot', alpha=0.45, zorder=1)
    except Exception:
        pass

    # ── scatter: temporal color ────────────────────────────────────────
    sc = ax.scatter(h_g, dh_g, c=t_norm, cmap=cmap,
                    s=22, alpha=0.85, zorder=3,
                    linewidths=0.5, edgecolors='white')

    # ── velocity arrows: every Nth point only ─────────────────────────
    idx_a = np.arange(0, len(h_g), arrow_stride)
    u  = dh_g[idx_a]
    v  = d2h_g[idx_a]
    mag = np.sqrt(u**2 + v**2) + 1e-12
    if arrow_scale is None:
        h_range  = max(h_g.max()  - h_g.min(),  0.3)
        dh_range = max(dh_g.max() - dh_g.min(), 0.2)
        arrow_scale = min(h_range, dh_range) * 0.055
    ax.quiver(h_g[idx_a], dh_g[idx_a],
              u / mag * arrow_scale, v / mag * arrow_scale,
              alpha=0.40, width=0.003, headwidth=3, headlength=4,
              color='#ddddff', zorder=4)

    ax.set_xlabel('H (nats)', fontsize=7)
    ax.set_ylabel('dH/dt',    fontsize=7)
    ax.set_title(title, fontsize=8, color='#ccccee')
    return sc


# ── data loader ────────────────────────────────────────────────────────────
def load(lang, model='gpt-4o', n=None):
    entries = []
    with open(SOURCE) as f:
        for line in f:
            d = json.loads(line)
            if (d.get('model', '').startswith(model)
                    and d.get('language', '').lower() == lang.lower()
                    and d.get('top_logprobs')
                    and d.get('n_tokens', 0) >= 80):
                entries.append(d)
    return entries[:n] if n else entries


# ── modes ──────────────────────────────────────────────────────────────────
def mode_grid(lang, model, n_responses, out_dir):
    """Grid of individual response constellations."""
    entries = load(lang, model, n_responses)
    ncols   = 3
    nrows   = math.ceil(len(entries) / ncols)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.5 * ncols, 4.2 * nrows),
                             facecolor=BG)
    axes = np.array(axes).flatten()

    for i, (ax, entry) in enumerate(zip(axes, entries)):
        h, dh, d2h, gate, theta = compute_signals(entry)
        idx   = np.where(gate)[0]
        t_n   = idx / len(h)
        title = (f"{lang.upper()} #{i+1}  "
                 f"n={entry['n_tokens']}  "
                 f"gate={gate.mean()*100:.0f}%")
        plot_constellation(ax, h[idx], dh[idx], d2h[idx], t_n,
                           cmap=LANG_CMAP.get(lang, 'plasma'), title=title)

    for ax in axes[len(entries):]:
        ax.set_visible(False)

    fig.suptitle(f'Sparse orbital knots — {lang.upper()}  (n78, {model})',
                 fontsize=10, color='#ccccee', y=1.01)
    plt.tight_layout()
    out = out_dir / f'gate_portrait_{lang}_grid.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=BG)
    print(f'→ {out}')
    plt.close()


def mode_overlay(lang, model, n_responses, out_dir):
    """Pool all gate-events from N responses into one constellation."""
    entries = load(lang, model, n_responses)
    all_h, all_dh, all_d2h, all_t = [], [], [], []

    for entry in entries:
        h, dh, d2h, gate, _ = compute_signals(entry)
        idx = np.where(gate)[0]
        all_h.extend(h[idx]);    all_dh.extend(dh[idx])
        all_d2h.extend(d2h[idx]); all_t.extend(idx / len(h))

    h_g  = np.array(all_h);  dh_g = np.array(all_dh)
    d2h_g = np.array(all_d2h); t_g = np.array(all_t)

    fig, ax = plt.subplots(figsize=(7, 6), facecolor=BG)
    sc = plot_constellation(ax, h_g, dh_g, d2h_g, t_g,
                            cmap=LANG_CMAP.get(lang, 'plasma'),
                            title=(f'Sparse orbital knots — {lang.upper()} '
                                   f'(n={len(entries)}, {len(h_g)} gate-events)'),
                            n_kde_levels=14)
    if sc:
        cb = plt.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label('temporal position', color='#aaaacc', fontsize=8)
        cb.ax.yaxis.set_tick_params(color='#aaaacc')
        plt.setp(cb.ax.yaxis.get_ticklabels(), color='#aaaacc', fontsize=7)

    plt.tight_layout()
    out = out_dir / f'gate_portrait_{lang}_overlay.png'
    plt.savefig(out, dpi=180, bbox_inches='tight', facecolor=BG)
    print(f'→ {out}')
    plt.close()


def mode_compare(model, n_responses, out_dir):
    """Six-panel comparison: one language per panel, fixed shared axes."""
    langs    = ['en', 'fr', 'de', 'ja', 'zh', 'pl']
    n_each   = min(n_responses, 8)   # keep sparse enough for structure

    # first pass: find global axis limits
    all_data = {}
    for lang in langs:
        entries = load(lang, model, n_each)
        hh, dhh, d2hh, tt = [], [], [], []
        for entry in entries:
            h, dh, d2h, gate, _ = compute_signals(entry)
            idx = np.where(gate)[0]
            hh.extend(h[idx]); dhh.extend(dh[idx])
            d2hh.extend(d2h[idx]); tt.extend(idx / len(h))
        all_data[lang] = (np.array(hh), np.array(dhh),
                          np.array(d2hh), np.array(tt))

    all_h  = np.concatenate([v[0] for v in all_data.values()])
    all_dh = np.concatenate([v[1] for v in all_data.values()])
    h_lo,  h_hi  = np.percentile(all_h,  1) - 0.05, np.percentile(all_h,  99) + 0.05
    dh_lo, dh_hi = np.percentile(all_dh, 1) - 0.03, np.percentile(all_dh, 99) + 0.03

    fig = plt.figure(figsize=(15, 9), facecolor=BG)
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.32)

    for i, lang in enumerate(langs):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        h_g, dh_g, d2h_g, t_g = all_data[lang]
        title = (f'{lang.upper()}  '
                 f'n={n_each}  '
                 f'{len(h_g)} gate-events  '
                 f'H̄_gate={h_g.mean():.3f}')
        plot_constellation(ax, h_g, dh_g, d2h_g, t_g,
                           cmap=LANG_CMAP.get(lang, 'plasma'),
                           title=title, n_kde_levels=12,
                           arrow_stride=4, max_pts=400)
        ax.set_xlim(h_lo,  h_hi)
        ax.set_ylim(dh_lo, dh_hi)

    fig.suptitle(f'Sparse orbital knots — all languages  (n78, {model}, fixed axes)',
                 fontsize=11, color='#ccccee', y=1.02)
    out = out_dir / 'gate_portrait_compare.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=BG)
    print(f'→ {out}')
    plt.close()


# ── main ───────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode',  default='grid',
                    choices=['grid', 'overlay', 'compare'])
    ap.add_argument('--lang',  default='en')
    ap.add_argument('--n',     type=int, default=9,
                    help='responses per language (grid/overlay)')
    ap.add_argument('--model', default='gpt-4o')
    args = ap.parse_args()

    out_dir = Path(__file__).parent / 'plots'
    out_dir.mkdir(exist_ok=True)

    if args.mode == 'grid':
        mode_grid(args.lang, args.model, args.n, out_dir)
    elif args.mode == 'overlay':
        mode_overlay(args.lang, args.model, args.n, out_dir)
    elif args.mode == 'compare':
        mode_compare(args.model, args.n, out_dir)


if __name__ == '__main__':
    main()
