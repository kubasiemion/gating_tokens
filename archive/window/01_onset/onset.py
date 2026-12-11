"""
01 — Interference onset: minimum window size.

Runs NN + synthetic classifier at multiple window sizes on existing raw logprob data.
No new API calls needed.

Usage:
    cd classifier
    python experiments/window/01_onset/onset.py
    python experiments/window/01_onset/onset.py --plot
"""

import argparse, json, sys, numpy as np
from pathlib import Path

HERE  = Path(__file__).parent
ROOT  = HERE.parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))

RAW   = HERE.parent.parent / 'model_comparison_raw.json'
OUT   = HERE / 'onset_results.json'
PLOT  = HERE / 'onset.png'

WINDOWS = [10, 20, 30, 50, 75, 100, 150]
STRIDE  = 5
SIGMA   = 12

PROMPT_LABELS = {
    'perpetuity':  'perpetuity\n(derivation)',
    'action_pot':  'action potentials\n(mechanistic)',
    'forecasting': 'forecasting\n(discourse)',
}

from scipy.ndimage import gaussian_filter1d

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def gs(x, sigma=SIGMA):
    return gaussian_filter1d(np.asarray(x, dtype=float), sigma=sigma)


def load_classifiers():
    import torch, torch.nn.functional as F
    from classifier_combined import CombinedPrototypeClassifier
    from preprocess import make_digest
    from synthetic_classifier import classify as synth_classify

    ckpt = ROOT / 'model' / 'checkpoints_binary' / 'best.pt'
    nn = CombinedPrototypeClassifier(2)
    nn.load_state_dict(torch.load(ckpt, map_location='cpu'))
    nn.eval()
    return nn, make_digest, synth_classify, F, torch


def classify_at_window(logprobs, top_lps, window, nn, make_digest, synth_classify, F, torch):
    n      = len(logprobs)
    starts = list(range(0, n - window + 1, STRIDE))
    if not starts:
        return None

    H_raw = np.array([token_entropy(t) for t in top_lps])

    dig  = make_digest(logprobs, top_lps, max_len=n)
    wins = torch.stack([dig[:, s:s+window] for s in starts])
    with torch.no_grad():
        nn_p = F.softmax(nn(wins), dim=-1).numpy()[:, 1]

    synth_p = np.array([synth_classify(logprobs[s:s+window],
                                       top_lps[s:s+window])['prob']
                        for s in starts])

    return {
        'window':     window,
        'nn_mean':    float(nn_p.mean()),
        'synth_mean': float(synth_p.mean()),
        'frac_above': float((nn_p > 0.5).mean()),
        'n_windows':  len(starts),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()

    raws = json.loads(RAW.read_text())
    print(f'Loaded {len(raws)} raw records.')

    nn, make_digest, synth_classify, F, torch = load_classifiers()

    results = []
    for raw in raws:
        model      = raw['model']
        prompt_key = raw['prompt_key']
        logprobs   = raw['logprobs']
        top_lps    = raw['top_logprobs']
        n          = len(logprobs)
        print(f'{model:<22} {prompt_key:<14} n={n}')

        for w in WINDOWS:
            if w > n:
                continue
            clf = classify_at_window(logprobs, top_lps, w,
                                     nn, make_digest, synth_classify, F, torch)
            if clf:
                results.append({
                    'model':      model,
                    'prompt_key': prompt_key,
                    'source':     raw.get('source', ''),
                    **clf,
                })

    OUT.write_text(json.dumps(results, indent=1))
    print(f'\nSaved {len(results)} records → {OUT}')

    print_summary(results)
    if args.plot:
        plot(results)


def print_summary(results):
    print(f'\n{"window":>6}  {"prompt":<14}  {"model":<22}  {"frac>0.5":>8}  {"nn_mean":>7}')
    print('─' * 70)
    for w in WINDOWS:
        for key in ['perpetuity', 'action_pot', 'forecasting']:
            for model in ['gpt-4o', 'gemini-2.5-flash']:
                grp = [r for r in results
                       if r['window'] == w
                       and r['prompt_key'] == key
                       and r['model'] == model]
                if not grp: continue
                frac = np.mean([r['frac_above'] for r in grp])
                nn_m = np.mean([r['nn_mean']    for r in grp])
                print(f'{w:>6}  {key:<14}  {model:<22}  {frac:>8.3f}  {nn_m:>7.3f}')
        print()


def plot(results):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    BG   = '#0d0d0d'
    FG   = '#e0e0e0'
    GRID = '#1e1e1e'

    prompt_styles = {
        'perpetuity':  ('-',  '#5b9bd5'),
        'action_pot':  ('--', '#4dac26'),
        'forecasting': (':',  '#d6604d'),
    }
    model_alpha = {'gpt-4o': 1.0, 'gemini-2.5-flash': 0.5}
    model_marker = {'gpt-4o': 'o', 'gemini-2.5-flash': 's'}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    fig.patch.set_facecolor(BG)

    for ax, metric, ylabel in zip(axes,
                                  ['frac_above', 'nn_mean'],
                                  ['Frac windows P(reas) > 0.5', 'NN mean P(reasoning)']):
        ax.set_facecolor(BG)
        for model in ['gpt-4o', 'gemini-2.5-flash']:
            for key, (ls, color) in prompt_styles.items():
                xs, ys, errs = [], [], []
                for w in WINDOWS:
                    grp = [r for r in results
                           if r['window'] == w and r['prompt_key'] == key
                           and r['model'] == model]
                    if not grp: continue
                    vals = [r[metric] for r in grp]
                    xs.append(w); ys.append(np.mean(vals)); errs.append(np.std(vals))
                if not xs: continue
                alpha = model_alpha[model]
                marker = model_marker[model]
                label = f'{key} / {model.split("-")[0]}' if metric == 'frac_above' else None
                ax.errorbar(xs, ys, yerr=errs, color=color, ls=ls, alpha=alpha,
                            marker=marker, ms=5, lw=1.5, capsize=3, label=label)

        ax.axhline(0.5, color='#444', lw=0.8, ls='--', alpha=0.6)
        ax.set_xlabel('Window size (tokens)', fontsize=9, color='#888')
        ax.set_ylabel(ylabel, fontsize=9, color='#888')
        ax.set_title(ylabel, fontsize=10, color=FG, pad=8)
        ax.set_xticks(WINDOWS)
        ax.tick_params(colors='#555', labelsize=8)
        for spine in ax.spines.values():
            spine.set_color('#222')
        ax.grid(True, color=GRID, linewidth=0.5, alpha=1.0)
        ax.set_ylim(0, 1)

    axes[0].legend(fontsize=7.5, facecolor='#111', edgecolor='#333',
                   labelcolor=FG, loc='lower right', ncol=2)

    fig.text(0.5, -0.02,
             'Interference onset  ·  stride=5  ·  σ=12  ·  solid=GPT-4o  ·  faded=Gemini',
             ha='center', fontsize=8, color='#555', style='italic')

    fig.savefig(PLOT, dpi=180, bbox_inches='tight', facecolor=BG)
    print(f'Plot saved: {PLOT}')


if __name__ == '__main__':
    main()
