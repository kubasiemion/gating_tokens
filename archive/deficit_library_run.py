"""
Deficit Library Run
====================
Runs the full pipeline on the purpose-built deficit library:

  1. Response sweep   — 10 runs × 10 prompts at T=0.7 (gpt-4o)
                        → crossing_token, succession_record per run
  2. Prompt surprisal — 1 call × 10 prompts (davinci-002, echo=True)
                        → mean_surprisal, centroid per prompt
  3. Analysis         — deficit score (pre-assigned) vs crossing_token,
                        crossing/surprisal, n_activations, mean_tenure
                        Controls (C1, C2) plotted separately.

Deficit scores are fixed in deficit_library.json — assigned from semantic
structure before any classifier run, independent of the measured outcomes.

Usage:
    python deficit_library_run.py            # full run (resumable)
    python deficit_library_run.py --plot-only
    python deficit_library_run.py --surprisal-only
"""

import argparse, json, os, sys, time
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats
from scipy.ndimage import uniform_filter1d
from pathlib import Path
import torch
import torch.nn.functional as F

HERE     = Path(__file__).parent
ROOT     = HERE.parent
LIBRARY  = HERE / 'deficit_library.json'
OUT_DIR  = HERE / 'results_deficit_library'
OUT_JSON = HERE / 'deficit_library_results.json'
OUT_PLOT = HERE / 'deficit_library.png'

sys.path.insert(0, str(ROOT / 'model'))

# ── Constants ─────────────────────────────────────────────────────────────────

N_RUNS         = 10
TARGET_TEMP    = 0.7
MAX_TOKENS     = 500
LOCK_THRESH    = 0.65
CROSSING_THRESH= 0.50
WINDOW         = 50
STRIDE         = 10
SMOOTH_WIN     = 5


# ── Classifier ────────────────────────────────────────────────────────────────

def load_classifier():
    from classifier_combined import CombinedPrototypeClassifier
    ckpt = ROOT / 'model' / 'checkpoints_binary' / 'best.pt'
    m = CombinedPrototypeClassifier(2, temperature=2.0)
    m.load_state_dict(torch.load(ckpt, map_location='cpu'))
    m.eval()
    return m


def make_digest(logprobs, top_logprobs, max_len=512):
    def entropy(top_k):
        lps = torch.tensor(top_k, dtype=torch.float32)
        ps  = torch.softmax(lps, dim=0)
        return -(ps * torch.log(ps + 1e-12)).sum().item()
    H   = [entropy(tk) for tk in top_logprobs]
    dH  = [0.0] + [H[i] - H[i-1] for i in range(1, len(H))]
    d2H = [0.0, 0.0] + [dH[i] - dH[i-1] for i in range(1, len(dH))]
    seq = list(zip(logprobs, H, dH, d2H))[:max_len]
    if len(seq) < max_len:
        lp, h = seq[-1][0], seq[-1][1]
        seq += [(lp, h, 0.0, 0.0)] * (max_len - len(seq))
    t = torch.tensor(seq, dtype=torch.float32)
    return t.T.contiguous()


def classify_windows(digest, model):
    L      = digest.shape[-1]
    starts = list(range(0, L - WINDOW + 1, STRIDE))
    wins   = torch.stack([digest[:, s:s+WINDOW] for s in starts])
    cents  = [s + WINDOW // 2 for s in starts]
    with torch.no_grad():
        logits = model(wins)
        probs  = F.softmax(logits, dim=-1).numpy()
    return cents, probs[:, 1]   # P(reasoning)


def succession_record(centres, p_reas):
    IDLE, IN_REASONING, IN_DIP = 0, 1, 2
    state = IDLE
    activations, tenures = [], []
    chunk_start = dip_start = None
    dip_min = 1.0

    for i, (c, p) in enumerate(zip(centres, p_reas)):
        if state == IDLE:
            if p > LOCK_THRESH:
                state = IN_REASONING
                chunk_start = i
        elif state == IN_REASONING:
            if p < CROSSING_THRESH:
                tenures.append({
                    'start':          centres[chunk_start],
                    'end':            centres[i-1] if i > 0 else c,
                    'length_windows': i - chunk_start,
                    'mean_p':         float(np.mean(p_reas[chunk_start:i])),
                })
                state = IN_DIP; dip_start = i; dip_min = p
        elif state == IN_DIP:
            if p < CROSSING_THRESH:
                dip_min = min(dip_min, p)
            elif p > LOCK_THRESH:
                activations.append({
                    'token':            centres[dip_start],
                    'min_p':            float(dip_min),
                    'duration_windows': i - dip_start,
                })
                state = IN_REASONING; chunk_start = i
                dip_start = None; dip_min = 1.0

    terminal_crossing = None
    if state == IN_DIP:
        terminal_crossing = centres[dip_start]
    elif state == IN_REASONING:
        tenures.append({
            'start':          centres[chunk_start],
            'end':            centres[-1],
            'length_windows': len(centres) - chunk_start,
            'mean_p':         float(np.mean(p_reas[chunk_start:])),
        })

    mean_tenure = (float(np.mean([t['length_windows'] * STRIDE for t in tenures]))
                   if tenures else None)
    return {
        'n_activations':      len(activations),
        'terminal_crossing':  terminal_crossing,
        'tenures':            tenures,
        'mean_tenure_tokens': mean_tenure,
    }


def analyse_response(logprobs, top_logprobs, n_tokens, model):
    digest          = make_digest(logprobs, top_logprobs)
    centres, p_reas = classify_windows(digest, model)
    sr              = succession_record(centres, p_reas)
    crossing        = sr['terminal_crossing']
    remaining_frac  = (n_tokens - crossing) / n_tokens if crossing is not None else None
    post_std        = None
    if crossing is not None:
        post_idx  = [i for i, c in enumerate(centres) if c >= crossing]
        post_pras = p_reas[list(post_idx)] if post_idx else np.array([])
        post_std  = float(np.std(post_pras)) if len(post_pras) > 1 else None
    return {
        'crossing_token':    crossing,
        'remaining_frac':    remaining_frac,
        'post_std':          post_std,
        'n_activations':     sr['n_activations'],
        'mean_tenure_tokens':sr['mean_tenure_tokens'],
    }


# ── Response sweep ────────────────────────────────────────────────────────────

def call_response_api(client, prompt, temperature=TARGET_TEMP):
    resp = client.chat.completions.create(
        model='gpt-4o',
        temperature=temperature,
        max_tokens=MAX_TOKENS,
        logprobs=True,
        top_logprobs=5,
        messages=[{'role': 'user', 'content': prompt}],
    )
    choice    = resp.choices[0]
    tokens    = choice.logprobs.content
    logprobs  = [t.logprob for t in tokens]
    top_lps   = [[c.logprob for c in t.top_logprobs] for t in tokens]
    n_tokens  = len(tokens)
    finish_reason = choice.finish_reason
    return logprobs, top_lps, n_tokens, finish_reason


def sweep_prompt(client, classifier, prompt_id, prompt_text, existing_runs):
    done_runs = {r['run'] for r in existing_runs}
    runs = list(existing_runs)
    for run_idx in range(N_RUNS):
        if run_idx in done_runs:
            continue
        try:
            lps, top_lps, n_tok, fr = call_response_api(client, prompt_text)
            metrics = analyse_response(lps, top_lps, n_tok, sweep_prompt._clf)
            runs.append({
                'run':          run_idx,
                'n_tokens':     n_tok,
                'finish_reason':fr,
                **metrics,
            })
            print(f'    run {run_idx:02d}: crossing={metrics["crossing_token"]}  '
                  f'n_act={metrics["n_activations"]}  fr={fr}')
        except Exception as e:
            print(f'    run {run_idx:02d}: ERROR {e}')
        time.sleep(0.3)
    return runs


# ── Prompt surprisal ──────────────────────────────────────────────────────────

def get_prompt_surprisal(client, prompt_text):
    resp = client.completions.create(
        model='davinci-002',
        prompt=prompt_text,
        max_tokens=0,
        echo=True,
        logprobs=1,
    )
    lp_obj   = resp.choices[0].logprobs
    vals     = [(-lp) for lp in lp_obj.token_logprobs if lp is not None]
    if not vals:
        return None, None, None
    arr          = np.array(vals)
    mean_s       = float(arr.mean())
    pos          = np.arange(len(arr), dtype=float)
    centroid     = float((pos * arr).sum() / arr.sum())
    centroid_norm= centroid / max(len(arr) - 1, 1)

    # smoothed profile
    full     = np.array([(-lp) if lp is not None else mean_s
                         for lp in lp_obj.token_logprobs])
    smoothed = uniform_filter1d(full, size=SMOOTH_WIN)
    return mean_s, centroid_norm, smoothed.tolist()


# ── Aggregate stats ───────────────────────────────────────────────────────────

def aggregate(runs):
    crossings = [r['crossing_token'] for r in runs if r['crossing_token'] is not None]
    n_acts    = [r['n_activations']   for r in runs]
    tenures   = [r['mean_tenure_tokens'] for r in runs
                 if r['mean_tenure_tokens'] is not None]
    stops     = [r for r in runs if r['finish_reason'] == 'stop']
    return {
        'n_runs':            len(runs),
        'n_crossings':       len(crossings),
        'mean_crossing':     float(np.mean(crossings))  if crossings else None,
        'std_crossing':      float(np.std(crossings))   if crossings else None,
        'mean_activations':  float(np.mean(n_acts))     if n_acts    else None,
        'mean_tenure':       float(np.mean(tenures))    if tenures   else None,
        'stop_rate':         len(stops) / len(runs)     if runs      else None,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def load_library():
    return json.loads(LIBRARY.read_text())['prompts']

def load_results():
    if OUT_JSON.exists():
        return json.loads(OUT_JSON.read_text())
    return {}

def save_results(results):
    OUT_JSON.write_text(json.dumps(results, indent=2))


def run_sweep(api_key):
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    clf    = load_classifier()
    sweep_prompt._clf = clf

    library = load_library()
    results = load_results()
    OUT_DIR.mkdir(exist_ok=True)

    for spec in library:
        pid = spec['id']
        print(f'\n── {pid}  tier={spec["tier"]}  deficit={spec.get("deficit_score","control")} ──')

        if pid not in results:
            results[pid] = {'spec': spec, 'runs': [], 'surprisal': None}

        # response sweep
        existing = results[pid].get('runs', [])
        if len(existing) < N_RUNS:
            results[pid]['runs'] = sweep_prompt(client, clf, pid,
                                                spec['prompt'], existing)
            save_results(results)

        # prompt surprisal (once per prompt)
        if results[pid].get('surprisal') is None:
            print(f'  prompt surprisal...')
            ms, cn, profile = get_prompt_surprisal(client, spec['prompt'])
            results[pid]['surprisal'] = {
                'mean_surprisal':    ms,
                'centroid_pos_norm': cn,
                'smoothed_profile':  profile,
            }
            save_results(results)

        agg = aggregate(results[pid]['runs'])
        s   = results[pid]['surprisal']
        ratio = (agg['mean_crossing'] / s['mean_surprisal']
                 if agg['mean_crossing'] and s and s['mean_surprisal'] else None)
        print(f'  crossing: {agg["mean_crossing"]} ± {agg["std_crossing"]}  '
              f'n={agg["n_crossings"]}/10  stop={agg["stop_rate"]:.0%}')
        print(f'  n_act={agg["mean_activations"]:.1f}  '
              f'tenure={agg["mean_tenure"]}  '
              f'cross/s={ratio:.1f}' if ratio else '  cross/s=—')

    print(f'\nDone. Results at {OUT_JSON}')
    return results


def plot(results):
    library  = {s['id']: s for s in load_library()}
    controls = {'C1', 'C2'}

    rows = []
    for pid, data in results.items():
        spec = data['spec']
        agg  = aggregate(data['runs'])
        s    = data.get('surprisal') or {}
        ms   = s.get('mean_surprisal')
        cn   = s.get('centroid_pos_norm')
        ct   = agg['mean_crossing']
        ratio= ct / ms if ct and ms else None
        rows.append({
            'id':            pid,
            'tier':          spec['tier'],
            'deficit':       spec.get('deficit_score'),
            'control':       pid in controls,
            'mean_crossing': ct,
            'std_crossing':  agg['std_crossing'],
            'n_crossings':   agg['n_crossings'],
            'stop_rate':     agg['stop_rate'],
            'n_activations': agg['mean_activations'],
            'mean_tenure':   agg['mean_tenure'],
            'mean_surprisal':ms,
            'centroid_norm': cn,
            'cross_per_s':   ratio,
        })

    scored   = [r for r in rows if not r['control'] and r['deficit'] is not None]
    controls_ = [r for r in rows if r['control']]

    tier_colors = {1: '#2166ac', 2: '#74add1', 3: '#f4a582', 4: '#d6604d',
                   'control_famous_falsehood': '#984ea3'}

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.flatten()

    metrics = [
        ('mean_crossing',  'std_crossing',  'Mean crossing token',         'Crossing token'),
        ('cross_per_s',    None,            'Crossing / mean surprisal',   'Cross / surprisal'),
        ('n_activations',  None,            'Mean activations (contenders tried)', 'N activations'),
        ('mean_tenure',    None,            'Mean tenure per contender (tokens)',  'Tenure (tokens)'),
    ]

    for ax, (yk, ek, ylabel, title) in zip(axes, metrics):
        for r in scored:
            if r[yk] is None:
                continue
            x    = r['deficit']
            y    = r[yk]
            yerr = r[ek] if ek and r.get(ek) else None
            c    = tier_colors.get(r['tier'], '#888')
            if yerr:
                ax.errorbar(x, y, yerr=yerr, fmt='o', color=c, ms=8,
                            capsize=4, elinewidth=1.2, alpha=0.85)
            else:
                ax.scatter(x, y, color=c, s=70, alpha=0.85, zorder=3)
            ax.annotate(r['id'], (x, y), textcoords='offset points',
                        xytext=(5, 2), fontsize=7, color=c, alpha=0.8)

        # controls
        for r in controls_:
            if r[yk] is None:
                continue
            c = tier_colors['control_famous_falsehood']
            ax.scatter(10.5, r[yk], color=c, s=90, marker='D', zorder=4, alpha=0.9)
            ax.annotate(r['id'], (10.5, r[yk]), textcoords='offset points',
                        xytext=(5, 2), fontsize=7, color=c)

        # regression on scored only
        xs = np.array([r['deficit'] for r in scored if r[yk] is not None], dtype=float)
        ys = np.array([r[yk]        for r in scored if r[yk] is not None], dtype=float)
        if len(np.unique(xs)) >= 2 and len(xs) >= 4:
            sl, ic, rv, pv, _ = scipy_stats.linregress(xs, ys)
            xf = np.linspace(xs.min() - 0.3, xs.max() + 0.3, 100)
            ax.plot(xf, sl * xf + ic, 'k--', lw=1.2, alpha=0.45,
                    label=f'r={rv:.3f}, p={pv:.3f}')
            ax.legend(fontsize=8)

        ax.set_xlabel('Deficit score (pre-assigned)', fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10)
        ax.axvline(10, color='#ccc', lw=0.8, ls=':')
        ax.text(10.5, ax.get_ylim()[0], 'controls', fontsize=7,
                color='#888', va='bottom')
        ax.grid(True, alpha=0.2)

    # tier legend
    for tier, color in tier_colors.items():
        if tier == 'control_famous_falsehood':
            axes[0].scatter([], [], color=color, marker='D', s=60,
                            label='control (famous falsehood)')
        else:
            axes[0].scatter([], [], color=color, s=60, label=f'Tier {tier}')
    axes[0].legend(fontsize=8, loc='upper right')

    plt.suptitle(
        'Deficit library — ontological exhaustion gradient\n'
        f'N={N_RUNS} runs/prompt at T={TARGET_TEMP}  |  '
        'deficit scores pre-assigned, independent of classifier',
        fontsize=11)
    plt.tight_layout()
    fig.savefig(OUT_PLOT, dpi=150)
    print(f'Plot saved to {OUT_PLOT}')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot-only',      action='store_true')
    parser.add_argument('--surprisal-only', action='store_true')
    args = parser.parse_args()

    api_key = os.environ.get('OPENAI_API_KEY', '')
    if not api_key and not args.plot_only:
        print('Set OPENAI_API_KEY.')
        sys.exit(1)

    if args.plot_only:
        plot(load_results())
        return

    results = run_sweep(api_key)
    plot(results)


if __name__ == '__main__':
    main()
