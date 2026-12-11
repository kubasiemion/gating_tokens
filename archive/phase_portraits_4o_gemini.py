"""
Phase portraits: GPT-4o vs Gemini 2.5 Flash on the same prompts.
3 prompts × 2 models = 6 portraits. Dark background, wall-display aesthetic.
"""

import json, numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

HERE  = Path(__file__).parent
ROOT  = Path(__file__).parent.parent
OUT   = HERE / 'phase_portraits_4o_gemini.png'
CACHE = HERE / 'phase_portraits_cache.json'

SIGMA      = 12
MAX_TOKENS = 700
MODEL      = 'gemini-2.5-flash'

PROMPTS = {
    'perpetuity':  'Explain why the present value of a perpetuity is C/r.',
    'action_pot':  'Explain why action potentials are all-or-nothing events.',
    'forecasting': 'Explain why economic forecasting remains fundamentally unreliable',
}

LABELS = {
    'perpetuity':  ('Perpetuity  C / r',    'derivation'),
    'action_pot':  ('Action potentials',    'mechanistic'),
    'forecasting': ('Economic forecasting', 'discourse'),
}

BG      = '#0d0d0d'
FG      = '#e8e8e8'
GRID_C  = '#1e1e1e'
ZERO_C  = '#2a2a2a'


def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def phase(top_lps):
    H   = np.array([token_entropy(t) for t in top_lps])
    H_s = gaussian_filter1d(H, sigma=SIGMA)
    vel = gaussian_filter1d(np.gradient(H_s), sigma=max(SIGMA // 2, 1))
    return H_s, vel


def fetch_gemini(prompt, temperature=0.7):
    from google import genai
    from google.genai import types
    client = genai.Client(vertexai=True, project='vertex-trail-492121',
                          location='us-central1')
    resp = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            max_output_tokens=MAX_TOKENS,
            temperature=temperature,
            response_logprobs=True,
            logprobs=5,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )
    )
    lp = resp.candidates[0].logprobs_result
    return [[c.log_probability for c in tc.candidates]
            for tc in lp.top_candidates]


def load_gpt4o():
    log = [json.loads(l) for l in
           (ROOT / 'classify_long_log.jsonl').read_text().strip().splitlines()]
    result = {}
    for key, prompt in PROMPTS.items():
        # strip trailing period for matching — some log entries omit it
        needle = prompt.strip().rstrip('.').lower()
        matches = [e for e in log
                   if e['prompt'].strip().rstrip('.').lower() == needle
                   and 'top_logprobs' in e]
        if not matches:
            print(f'  GPT-4o: no match for {key}')
            continue
        best = max(matches, key=lambda e: e.get('n_tokens', 0))
        result[key] = best['top_logprobs']
        print(f'  GPT-4o {key}: T={best.get("temperature")}  '
              f'n={best.get("n_tokens")}  {best.get("full_synth_label","?")}')
    return result


def draw_portrait(ax, H_s, vel, cmap_name, title, kind):
    n      = len(H_s)
    t_norm = np.arange(n) / max(n - 1, 1)

    # coloured trajectory
    pts  = np.stack([H_s, vel], axis=1).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc   = LineCollection(segs, cmap=cmap_name, norm=plt.Normalize(0, 1),
                          linewidth=1.6, alpha=0.9, zorder=3)
    lc.set_array(t_norm[:-1])
    ax.add_collection(lc)

    # faint glow dots
    ax.scatter(H_s, vel, c=t_norm, cmap=cmap_name,
               s=6, alpha=0.25, linewidths=0, zorder=2)

    # start (circle) / end (square)
    cmap_obj = plt.get_cmap(cmap_name)
    c_start  = cmap_obj(0.25)
    c_end    = cmap_obj(0.95)
    ax.scatter(H_s[0],  vel[0],  s=120, marker='o', color=c_start, zorder=6,
               edgecolors=FG, linewidths=0.6)
    ax.scatter(H_s[-1], vel[-1], s=120, marker='s', color=c_end,   zorder=6,
               edgecolors=FG, linewidths=0.6)

    ax.axhline(0, color=ZERO_C, lw=1.0, zorder=1)

    # title inside panel, top-left
    ax.text(0.03, 0.97, title, transform=ax.transAxes,
            fontsize=10, fontweight='bold', color=FG,
            va='top', ha='left')
    ax.text(0.03, 0.88, kind, transform=ax.transAxes,
            fontsize=8, color='#888', va='top', ha='left',
            fontstyle='italic')

    ax.set_facecolor(BG)
    ax.tick_params(colors='#444', labelsize=6.5)
    for spine in ax.spines.values():
        spine.set_color('#222')
    ax.grid(True, color=GRID_C, linewidth=0.5, alpha=1.0)
    ax.autoscale()


def main():
    cache = {}
    if CACHE.exists():
        cache = json.loads(CACHE.read_text())
        print(f'Cache: {list(cache.keys())}')

    print('Loading GPT-4o...')
    gpt_data = load_gpt4o()

    print('Fetching Gemini (or loading cache)...')
    gem_data = {}
    for key, prompt in PROMPTS.items():
        if key in cache:
            gem_data[key] = cache[key]
            print(f'  Gemini {key}: cached  n={len(cache[key])}')
        else:
            print(f'  Gemini {key}: fetching...', end=' ', flush=True)
            try:
                top_lps       = fetch_gemini(prompt)
                gem_data[key] = top_lps
                cache[key]    = top_lps
                CACHE.write_text(json.dumps(cache))
                print(f'n={len(top_lps)}')
            except Exception as e:
                print(f'ERROR: {e}')

    keys   = [k for k in PROMPTS if k in gpt_data and k in gem_data]
    n_rows = len(keys)

    # ── figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(n_rows, 2,
                             figsize=(12, 4.6 * n_rows),
                             layout='constrained')
    fig.patch.set_facecolor(BG)
    if n_rows == 1:
        axes = [axes]

    # column headers
    col_titles = ['GPT-4o', 'Gemini 2.5 Flash']
    col_colors = ['#5b9bd5', '#e08030']
    for col, (ctitle, cc) in enumerate(zip(col_titles, col_colors)):
        axes[0][col].set_title(ctitle, fontsize=13, fontweight='bold',
                               color=cc, pad=14)

    cmaps = ['Blues_r', 'Oranges_r']   # _r so dark = early, bright = late

    for row, key in enumerate(keys):
        label, kind = LABELS[key]
        H4, v4 = phase(gpt_data[key])
        Hg, vg = phase(gem_data[key])

        draw_portrait(axes[row][0], H4, v4, 'Blues',  label, kind)
        draw_portrait(axes[row][1], Hg, vg, 'Oranges', label, kind)

        # hide x/y labels on all but bottom row
        for col in range(2):
            if row < n_rows - 1:
                axes[row][col].set_xlabel('')
                axes[row][col].tick_params(labelbottom=False)
            else:
                axes[row][col].set_xlabel('entropy  H', fontsize=8, color='#555')
            if col > 0:
                axes[row][col].set_ylabel('')
                axes[row][col].tick_params(labelleft=False)
            else:
                axes[row][col].set_ylabel('dH / dt', fontsize=8, color='#555')

    # overall caption, bottom
    fig.text(0.5, -0.01,
             'Phase portraits of entropy dynamics  ·  σ = 12  ·  top-5 logprobs',
             ha='center', fontsize=8, color='#555', style='italic')

    fig.savefig(OUT, dpi=200, bbox_inches='tight', facecolor=BG)
    print(f'\nSaved: {OUT}')


if __name__ == '__main__':
    main()
