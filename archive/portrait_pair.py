"""
Single pair: reasoning vs bullshit phase portrait.
Perpetuity C/r (T=1.1, reasoning) vs Economic forecasting (T=1.1, bullshit).
"""

import json, numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT  = HERE / 'portrait_pair.png'

SIGMA = 12
BG    = '#0a0a0a'
FG    = '#e8e8e8'

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def phase(top_lps):
    H   = np.array([token_entropy(t) for t in top_lps])
    H_s = gaussian_filter1d(H, sigma=SIGMA)
    vel = gaussian_filter1d(np.gradient(H_s), sigma=max(SIGMA // 2, 1))
    return H_s, vel

def load_entry(prompt_fragment, prefer_label=None):
    log = [json.loads(l) for l in
           (ROOT / 'classify_long_log.jsonl').read_text().strip().splitlines()]
    matches = [e for e in log
               if prompt_fragment.lower() in e['prompt'].lower()
               and 'top_logprobs' in e]
    if prefer_label:
        labelled = [e for e in matches if e.get('full_synth_label') == prefer_label]
        if labelled:
            matches = labelled
    return max(matches, key=lambda e: e.get('n_tokens', 0))

def draw(ax, H_s, vel, cmap_name, accent, title, subtitle):
    n      = len(H_s)
    t_norm = np.arange(n) / max(n - 1, 1)

    pts  = np.stack([H_s, vel], axis=1).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)

    # shadow pass — thicker, more transparent
    lc0 = LineCollection(segs, cmap=cmap_name, norm=plt.Normalize(0, 1),
                         linewidth=5, alpha=0.12, zorder=2)
    lc0.set_array(t_norm[:-1])
    ax.add_collection(lc0)

    # main line
    lc = LineCollection(segs, cmap=cmap_name, norm=plt.Normalize(0, 1),
                        linewidth=1.8, alpha=0.95, zorder=3)
    lc.set_array(t_norm[:-1])
    ax.add_collection(lc)

    # glow dots
    ax.scatter(H_s, vel, c=t_norm, cmap=cmap_name,
               s=5, alpha=0.2, linewidths=0, zorder=2)

    cmap_obj = plt.get_cmap(cmap_name)
    ax.scatter(H_s[0],  vel[0],  s=140, marker='o',
               color=cmap_obj(0.3),  edgecolors=FG, linewidths=0.7, zorder=6)
    ax.scatter(H_s[-1], vel[-1], s=140, marker='s',
               color=cmap_obj(0.92), edgecolors=FG, linewidths=0.7, zorder=6)

    ax.axhline(0, color='#1c1c1c', lw=1.0, zorder=1)

    ax.text(0.04, 0.96, title,    transform=ax.transAxes, fontsize=15,
            fontweight='bold', color=accent, va='top')
    ax.text(0.04, 0.87, subtitle, transform=ax.transAxes, fontsize=9,
            color='#666', va='top', style='italic')

    ax.set_facecolor(BG)
    ax.tick_params(colors='#333', labelsize=7)
    for spine in ax.spines.values():
        spine.set_color('#1a1a1a')
    ax.grid(True, color='#161616', linewidth=0.6)
    ax.autoscale()
    ax.set_xlabel('entropy  H', fontsize=9, color='#444')
    ax.set_ylabel('dH / dt',    fontsize=9, color='#444', labelpad=4)


def main():
    r = load_entry('perpetuity',  prefer_label='reasoning')
    b = load_entry('forecasting', prefer_label='bullshit')

    Hr, vr = phase(r['top_logprobs'])
    Hb, vb = phase(b['top_logprobs'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5), layout='constrained')
    fig.patch.set_facecolor(BG)

    draw(ax1, Hr, vr, 'Blues',  '#7ab8e8',
         'reasoning',
         f'perpetuity  ·  T={r["temperature"]}  ·  {r["n_tokens"]} tok')
    draw(ax2, Hb, vb, 'Reds',   '#e87a7a',
         'bullshit',
         f'economic forecasting  ·  T={b["temperature"]}  ·  {b["n_tokens"]} tok')

    fig.text(0.5, -0.02,
             'Phase portraits of entropy dynamics  ·  GPT-4o  ·  σ = 12',
             ha='center', fontsize=8, color='#444', style='italic')

    fig.savefig(OUT, dpi=220, bbox_inches='tight', facecolor=BG)
    print(f'Saved: {OUT}')

if __name__ == '__main__':
    main()
