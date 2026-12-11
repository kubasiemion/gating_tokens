"""
Prompt Surprisal Experiment
============================
Hypothesis (Opus): Peak surprisal position in the prompt predicts crossing_token
in the response.

The prompt's per-token surprisal profile locates the world extension boundary —
the point where the prompt enters territory the model cannot ground. If this
boundary position correlates with crossing_token in the response, we have a
purely prompt-side predictor of regime transition, independent of the classifier.

Method:
  - Prompt logprobs: davinci-002, completions API, echo=True, max_tokens=0
    (gpt-4o and gpt-3.5-turbo-instruct do not support echo+logprobs together)
  - Response crossing_token: from deficit_ratings.json (already computed from sweep)
  - Correlation: normalized peak surprisal position in prompt vs crossing_token

Note: gpt-3.5-turbo-instruct logprobs differ in absolute value from gpt-4o.
Peak *position* should be consistent — that is what we test.

Usage:
    python prompt_surprisal.py               # full run
    python prompt_surprisal.py --plot-only   # replot from saved results
"""

import argparse, json, os, sys
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.ndimage import uniform_filter1d
from pathlib import Path

HERE        = Path(__file__).parent
ROOT        = HERE.parent
RATINGS     = HERE / 'deficit_ratings.json'
OUT_JSON    = HERE / 'prompt_surprisal.json'
OUT_PLOT    = HERE / 'prompt_surprisal.png'
OUT_PROFILE = HERE / 'prompt_surprisal_profiles.png'

SMOOTH_WIN  = 5   # tokens, uniform smoothing for profile plot


# ── Prompt logprobs ───────────────────────────────────────────────────────────

def get_prompt_logprobs(client, prompt_text):
    """
    Returns list of (token_str, surprisal) for each prompt token.
    Surprisal = -logprob. First token always has surprisal=None (no context).
    Uses gpt-3.5-turbo-instruct with echo=True, max_tokens=0.
    """
    resp = client.completions.create(
        model='davinci-002',
        prompt=prompt_text,
        max_tokens=0,
        echo=True,
        logprobs=1,
    )
    lp_obj = resp.choices[0].logprobs
    tokens  = lp_obj.tokens
    logprobs = lp_obj.token_logprobs   # None for first token

    result = []
    for tok, lp in zip(tokens, logprobs):
        surprisal = -lp if lp is not None else None
        result.append({'token': tok, 'surprisal': surprisal})
    return result


def profile_stats(token_surprisals):
    """
    From a list of {token, surprisal}, compute surprisal position statistics.

    Three measures of "where surprisal is elevated":
      centroid_pos_norm   : surprise-weighted mean position — sum(i*s_i)/sum(s_i)
                            Center of mass of the surprisal distribution. Primary.
      first_exceed_norm   : first token (smoothed) where s > mean + 1*std.
                            Onset of elevated surprisal.
      peak_pos_norm       : argmax of smoothed surprisal. Kept for reference.
    """
    vals      = [t['surprisal'] for t in token_surprisals if t['surprisal'] is not None]
    positions = [i for i, t in enumerate(token_surprisals) if t['surprisal'] is not None]

    if not vals:
        return None

    arr           = np.array(vals, dtype=float)
    pos_arr       = np.array(positions, dtype=float)
    n_tokens      = len(token_surprisals)
    mean_s        = float(arr.mean())
    std_s         = float(arr.std())

    # ── centroid (primary) ────────────────────────────────────────────────
    centroid_abs  = float((pos_arr * arr).sum() / arr.sum())
    centroid_norm = centroid_abs / max(n_tokens - 1, 1)

    # ── first exceedance of mean + 1σ (smoothed) ──────────────────────────
    full     = np.array([t['surprisal'] if t['surprisal'] is not None else mean_s
                         for t in token_surprisals])
    smoothed = uniform_filter1d(full, size=SMOOTH_WIN)
    threshold = mean_s + std_s
    exceed_idx = np.where(smoothed > threshold)[0]
    first_exceed_abs  = int(exceed_idx[0])  if len(exceed_idx) else n_tokens - 1
    first_exceed_norm = first_exceed_abs / max(n_tokens - 1, 1)

    # ── argmax of smoothed (kept for reference) ───────────────────────────
    peak_pos_abs  = int(np.argmax(smoothed))
    peak_pos_norm = peak_pos_abs / max(n_tokens - 1, 1)
    peak_val      = float(arr.max())

    return {
        'n_tokens':          n_tokens,
        'mean_surprisal':    mean_s,
        'std_surprisal':     std_s,
        'centroid_pos_abs':  centroid_abs,
        'centroid_pos_norm': centroid_norm,
        'first_exceed_abs':  first_exceed_abs,
        'first_exceed_norm': first_exceed_norm,
        'peak_pos_abs':      peak_pos_abs,
        'peak_pos_norm':     peak_pos_norm,
        'peak_val':          peak_val,
        'smoothed':          smoothed.tolist(),
        'raw':               full.tolist(),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def run(api_key):
    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    ratings = json.loads(RATINGS.read_text())
    results = []

    for r in ratings:
        key    = r['key']
        prompt = r['prompt']
        print(f'{key}: getting prompt logprobs...')

        tok_lps = get_prompt_logprobs(client, prompt)
        stats_  = profile_stats(tok_lps)

        if stats_ is None:
            print(f'  skipped (no logprobs)')
            continue

        print(f'  centroid={stats_["centroid_pos_norm"]:.3f}  '
              f'first_exceed={stats_["first_exceed_norm"]:.3f}  '
              f'peak(smooth)={stats_["peak_pos_norm"]:.3f}  '
              f'mean_s={stats_["mean_surprisal"]:.2f}')

        results.append({
            'key':                  key,
            'cat':                  r['cat'],
            'idx':                  r['idx'],
            'prompt':               prompt,
            'deficit_score':        r['deficit_score'],
            'mean_crossing_token':  r['mean_crossing_token'],
            'n_crossings':          r['n_crossings'],
            'n_prompt_tokens':      stats_['n_tokens'],
            'mean_surprisal':       stats_['mean_surprisal'],
            'centroid_pos_norm':    stats_['centroid_pos_norm'],
            'first_exceed_norm':    stats_['first_exceed_norm'],
            'peak_pos_norm':        stats_['peak_pos_norm'],
            'peak_surprisal':       stats_['peak_val'],
            'smoothed_profile':     stats_['smoothed'],
            'raw_profile':          stats_['raw'],
        })

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f'\nSaved to {OUT_JSON}')
    return results


def plot_correlation(results):
    """Scatter: normalised peak surprisal position in prompt vs crossing_token."""
    plotable = [r for r in results
                if r['mean_crossing_token'] is not None and r['n_crossings'] >= 2]

    if len(plotable) < 3:
        print('Too few plotable specimens for correlation.')
        return

    cat_colors = {
        'r_to_b':          '#d6604d',
        'b_to_r':          '#4393c3',
        'osc_to_bullshit': '#f4a582',
        'osc_to_reasoning':'#92c5de',
        'unresolved':      '#aaaaaa',
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ys = np.array([r['mean_crossing_token'] for r in plotable])

    for ax, (xkey, xlabel, title) in zip(axes, [
        ('centroid_pos_norm', 'Surprisal centroid in prompt (normalised)',
         'Centroid (primary) → crossing'),
        ('first_exceed_norm', 'First exceedance position (mean+1σ, normalised)',
         'First exceedance → crossing'),
    ]):
        for r in plotable:
            x = r[xkey]
            y = r['mean_crossing_token']
            c = cat_colors.get(r['cat'], '#888888')
            ax.scatter(x, y, color=c, s=70, zorder=3, alpha=0.85)
            ax.annotate(f"{r['cat'].replace('_',' ')} {r['idx']}",
                        (x, y), textcoords='offset points', xytext=(5, 2),
                        fontsize=6.5, color=c, alpha=0.8)

        xs = np.array([r[xkey] for r in plotable])
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel('Mean R→B crossing token', fontsize=10)
        ax.grid(True, alpha=0.2)
        if len(np.unique(xs)) < 2:
            ax.set_title(f'{title}  [degenerate — all x identical]', fontsize=10)
            print(f'{xkey} vs crossing: degenerate (all x={xs[0]:.3f})')
        else:
            slope, intercept, r_val, p_val, _ = stats.linregress(xs, ys)
            xfit = np.linspace(xs.min() - 0.05, xs.max() + 0.05, 100)
            ax.plot(xfit, slope * xfit + intercept, 'k--', lw=1.2, alpha=0.5,
                    label=f'r={r_val:.3f}, p={p_val:.3f}')
            ax.set_title(title, fontsize=10)
            ax.legend(fontsize=9)
            print(f'{xkey} vs crossing: r={r_val:.3f}, p={p_val:.4f}')

    # category legend
    for cat, color in cat_colors.items():
        axes[0].plot([], [], 'o', color=color, label=cat.replace('_', ' '), ms=7)
    axes[0].legend(fontsize=7, loc='upper left')

    plt.suptitle('Prompt surprisal as predictor of response regime crossing\n'
                 'Logprobs via davinci-002 (base model, echo=True)', fontsize=11)
    plt.tight_layout()
    fig.savefig(OUT_PLOT, dpi=150)
    print(f'Correlation plot saved to {OUT_PLOT}')
    plt.close(fig)


def plot_profiles(results):
    """Per-specimen surprisal profiles, highlighting r_to_b specimens."""
    r_to_b = [r for r in results if r['cat'] == 'r_to_b']
    if not r_to_b:
        return

    fig, axes = plt.subplots(len(r_to_b), 1, figsize=(11, 3.5 * len(r_to_b)))
    if len(r_to_b) == 1:
        axes = [axes]

    for ax, r in zip(axes, r_to_b):
        smoothed = np.array(r['smoothed_profile'])
        raw      = np.array(r['raw_profile'])
        xs       = np.arange(len(smoothed))

        ax.plot(xs, raw,      color='#bbbbbb', lw=0.8, alpha=0.6, label='raw')
        ax.plot(xs, smoothed, color='#333333', lw=1.8, label=f'smoothed (w={SMOOTH_WIN})')

        n = r['n_prompt_tokens']
        c_abs = r['centroid_pos_norm'] * (n - 1)
        e_abs = r['first_exceed_norm'] * (n - 1)
        p_abs = r['peak_pos_norm'] * (n - 1)

        ax.axvline(c_abs, color='#1a6faf', lw=1.8, ls='-',
                   label=f'centroid  {r["centroid_pos_norm"]:.2f}')
        ax.axvline(e_abs, color='#e7871a', lw=1.5, ls='--',
                   label=f'first exceed  {r["first_exceed_norm"]:.2f}')
        ax.axvline(p_abs, color='#d6604d', lw=1.2, ls=':',
                   label=f'peak(smooth)  {r["peak_pos_norm"]:.2f}')

        ct = r['mean_crossing_token']
        if ct is not None:
            ax.set_title(
                f'{r["key"]}  |  deficit={r["deficit_score"]}  |  '
                f'centroid={r["centroid_pos_norm"]:.2f}  '
                f'first_exceed={r["first_exceed_norm"]:.2f}  |  '
                f'crossing_response={ct:.0f}',
                fontsize=9)
        ax.set_xlabel('Prompt token position', fontsize=9)
        ax.set_ylabel('Surprisal (-logprob)', fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    plt.suptitle('Per-token surprisal profiles — r_to_b specimens\n'
                 'Peak marks world extension boundary in prompt', fontsize=10)
    plt.tight_layout()
    fig.savefig(OUT_PROFILE, dpi=150)
    print(f'Profile plot saved to {OUT_PROFILE}')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()

    if args.plot_only:
        if not OUT_JSON.exists():
            print(f'No results at {OUT_JSON}. Run without --plot-only first.')
            sys.exit(1)
        results = json.loads(OUT_JSON.read_text())
        plot_correlation(results)
        plot_profiles(results)
        return

    api_key = os.environ.get('OPENAI_API_KEY', '')
    if not api_key:
        print('Set OPENAI_API_KEY.')
        sys.exit(1)

    results = run(api_key)
    plot_correlation(results)
    plot_profiles(results)


if __name__ == '__main__':
    main()
