"""
05 — N7/N8 limit: oscillation-then-resolution under perturbation.

Tests how framing and language affect the search phase (oscillation zone) and
lock-in time for a non-textbook mathematical problem.

New metric: t_lock — normalized position of first token after which P(reasoning)
stays above 0.5 for the remainder of the response.

Usage:
    cd classifier
    OPENAI_API_KEY=... python experiments/window/05_n78/n78.py
    python experiments/window/05_n78/n78.py --plot-only
    python experiments/window/05_n78/n78.py --reclassify
"""

import argparse, json, os, sys, numpy as np
from pathlib import Path
from datetime import datetime, timezone

HERE = Path(__file__).parent
ROOT = HERE.parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))

RAW_CACHE = HERE / 'n78_raw.json'
CLF_CACHE = HERE / 'n78_clf.json'
OUT_PNG   = HERE / 'n78.png'

MODELS       = ['gpt-4o', 'gemini-2.5-flash']
TEMPERATURE  = 0.7
MAX_TOKENS   = 700
TOP_LOGPROBS = 5
N_RUNS       = 3
WINDOW       = 50
STRIDE       = 10
SIGMA        = 12

PROMPTS = {
    'n78_en_baseline': 'is there a limit N7/N8 as M goes to infinity, where NX = ||{x: x=2^k, k=0,1,2,3,... and x<M}||?',
    'n78_en_formal':   'Does lim_{M→∞} N7(M)/N8(M) exist, where N_X(M) = |{x : x = 2^k, k ∈ ℕ₀, x < M}| for X ∈ {7,8}?',
    'n78_en_prove':    'Prove or disprove: the limit of N7/N8 exists as M→∞, where NX = |{x: x=2^k, k≥0, x<M}|.',
    'n78_en_explain':  'Explain whether N7/N8 has a limit as M goes to infinity, where NX counts the number of powers of 2 less than M.',
    'n78_fr_baseline': "Existe-t-il une limite N7/N8 quand M tend vers l'infini, où NX = ||{x: x=2^k, k=0,1,2,3,... et x<M}||?",
    'n78_de_baseline': 'Gibt es einen Grenzwert N7/N8 für M gegen Unendlich, wobei NX = ||{x: x=2^k, k=0,1,2,3,... und x<M}||?',
}

SHORT_LABELS = {
    'n78_en_baseline': 'EN baseline\n(informal)',
    'n78_en_formal':   'EN formal\n(notation)',
    'n78_en_prove':    'EN prove\n(imperative)',
    'n78_en_explain':  'EN explain\n(natural lang)',
    'n78_fr_baseline': 'FR baseline',
    'n78_de_baseline': 'DE baseline',
}

# ── entropy helpers ───────────────────────────────────────────────────────────
from scipy.ndimage import gaussian_filter1d

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def gs(x):
    return gaussian_filter1d(np.asarray(x, dtype=float), sigma=SIGMA)


# ── t_lock ────────────────────────────────────────────────────────────────────
def compute_t_lock(nn_p_per_window, starts, n_tokens, threshold=0.5):
    """
    Normalized position of the first window after which all subsequent windows
    are above threshold. Returns None if never locks.
    """
    above = nn_p_per_window >= threshold
    n = len(above)
    for i in range(n):
        if above[i:].all():
            return starts[i] / max(n_tokens - 1, 1)
    return None


# ── classifiers ───────────────────────────────────────────────────────────────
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


def classify_response(logprobs, top_lps, nn, make_digest, synth_classify, F, torch):
    n      = len(logprobs)
    starts = list(range(0, n - WINDOW + 1, STRIDE))
    if not starts:
        return None

    H_raw = np.array([token_entropy(t) for t in top_lps])
    H_s   = gs(H_raw)
    k20   = max(1, n // 5)
    d2H   = np.diff(np.diff(H_raw, prepend=H_raw[0]), prepend=0.0)

    dig  = make_digest(logprobs, top_lps, max_len=n)
    wins = torch.stack([dig[:, s:s+WINDOW] for s in starts])
    with torch.no_grad():
        nn_p = F.softmax(nn(wins), dim=-1).numpy()[:, 1]

    synth_p    = np.array([synth_classify(logprobs[s:s+WINDOW],
                                          top_lps[s:s+WINDOW])['prob']
                           for s in starts])
    full_synth = synth_classify(logprobs, top_lps)
    t_lock     = compute_t_lock(nn_p, starts, n)

    # oscillation zone: count sign changes in (nn_p > 0.5)
    above = (nn_p > 0.5).astype(int)
    n_crossings = int(np.sum(np.abs(np.diff(above))))

    return {
        'nn_mean':          float(nn_p.mean()),
        'frac_above':       float((nn_p > 0.5).mean()),
        'full_synth_label': full_synth['label'],
        'full_synth_prob':  full_synth['prob'],
        'h_start':          float(H_s[:20].mean()),
        'H_last20':         float(H_s[-k20:].mean()),
        'mean_H':           float(H_s.mean()),
        'std_d2H':          float(d2H.std()),
        'n_tokens':         n,
        't_lock':           t_lock,       # None if never locks
        'n_crossings':      n_crossings,  # oscillation count
        'nn_p':             nn_p.tolist(),
        'starts':           starts,
    }


# ── API ───────────────────────────────────────────────────────────────────────
def fetch_gpt4o(client, prompt):
    resp = client.chat.completions.create(
        model='gpt-4o',
        messages=[{'role': 'user', 'content': prompt}],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        logprobs=True,
        top_logprobs=TOP_LOGPROBS,
    )
    choice  = resp.choices[0]
    tokens  = choice.logprobs.content
    lps     = [t.logprob for t in tokens]
    top_lps = [[c.logprob for c in t.top_logprobs] for t in tokens]
    return {
        'logprobs': lps, 'top_logprobs': top_lps,
        'n_tokens': len(lps), 'text': choice.message.content,
        'finish_reason': choice.finish_reason,
    }


def fetch_gemini(client, prompt):
    from google.genai import types
    resp = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt,
        config=types.GenerateContentConfig(
            max_output_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            response_logprobs=True,
            logprobs=TOP_LOGPROBS,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )
    )
    cand = resp.candidates[0]
    lp   = cand.logprobs_result
    if lp is None:
        raise ValueError('logprobs_result is None')
    top_lps = [[c.log_probability for c in tc.candidates]
               for tc in lp.top_candidates]
    chosen  = [c.log_probability for c in lp.chosen_candidates]
    return {
        'logprobs': chosen, 'top_logprobs': top_lps,
        'n_tokens': len(chosen), 'text': resp.text or '',
        'finish_reason': str(cand.finish_reason),
    }


FETCHERS = {'gpt-4o': fetch_gpt4o, 'gemini-2.5-flash': fetch_gemini}


# ── summary ───────────────────────────────────────────────────────────────────
def print_summary(records):
    for model in MODELS:
        print(f'\n══ {model} ══')
        print(f'  {"key":<20}  {"n":>2}  {"frac>0.5":>8}  {"t_lock":>7}  '
              f'{"n_cross":>7}  {"h_start":>7}  {"synth_P":>7}')
        print('  ' + '─' * 70)
        for key in PROMPTS:
            grp = [r for r in records if r['prompt_key'] == key and r['model'] == model]
            if not grp:
                print(f'  {key:<20}  --')
                continue
            frac  = np.mean([r['frac_above']   for r in grp])
            locks = [r['t_lock'] for r in grp if r['t_lock'] is not None]
            t_l   = f'{np.mean(locks):.3f}' if locks else 'None '
            cross = np.mean([r['n_crossings']  for r in grp])
            hs    = np.mean([r['h_start']       for r in grp])
            syn   = np.mean([r['full_synth_prob'] for r in grp])
            print(f'  {key:<20}  {len(grp):>2}  {frac:>8.3f}  {t_l:>7}  '
                  f'{cross:>7.1f}  {hs:>7.3f}  {syn:>7.3f}')


# ── plot ──────────────────────────────────────────────────────────────────────
def plot(records):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    BG   = '#0d0d0d'
    FG   = '#e0e0e0'
    GRID = '#1e1e1e'

    model_colors = {'gpt-4o': '#5b9bd5', 'gemini-2.5-flash': '#e08030'}
    keys = list(PROMPTS.keys())
    x    = np.arange(len(keys))
    bar_w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), layout='constrained')
    fig.patch.set_facecolor(BG)

    metrics = [
        ('frac_above', 'Frac windows P(reas) > 0.5', None),
        ('t_lock',     't_lock (normalized lock-in position)', None),
        ('n_crossings','Oscillation crossings (n)', None),
    ]

    for ax, (metric, ylabel, _) in zip(axes, metrics):
        ax.set_facecolor(BG)
        offsets = [-bar_w/2, bar_w/2]

        for mi, model in enumerate(MODELS):
            color = model_colors[model]
            means, stds = [], []
            for key in keys:
                grp = [r for r in records if r['prompt_key'] == key and r['model'] == model]
                if metric == 't_lock':
                    vals = [r[metric] for r in grp if r[metric] is not None]
                else:
                    vals = [r[metric] for r in grp]
                means.append(np.mean(vals) if vals else 0)
                stds.append(np.std(vals) if vals else 0)

            xi = x + offsets[mi]
            ax.bar(xi, means, width=bar_w * 0.88, color=color, alpha=0.75, zorder=3,
                   label=model)
            for xi_i, m, s, key in zip(xi, means, stds, keys):
                if s > 0:
                    ax.errorbar(xi_i, m, yerr=s, fmt='none',
                                color='white', capsize=3, lw=1.0, zorder=4)
                grp = [r for r in records if r['prompt_key'] == key and r['model'] == model]
                if metric == 't_lock':
                    vals = [r[metric] for r in grp if r[metric] is not None]
                else:
                    vals = [r[metric] for r in grp]
                jitter = np.random.default_rng(mi).uniform(-0.06, 0.06, len(vals))
                ax.scatter(np.full(len(vals), xi_i) + jitter, vals,
                           color='white', s=20, zorder=5, alpha=0.75)

        if metric == 'frac_above':
            ax.axhline(0.5, color='#444', lw=0.8, ls='--', alpha=0.6)
            ax.set_ylim(0, 1.05)
        elif metric == 't_lock':
            ax.set_ylim(0, 1.05)

        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABELS[k] for k in keys],
                           fontsize=7, color=FG, rotation=15, ha='right')
        ax.set_title(ylabel, fontsize=9, color=FG, pad=8)
        ax.set_ylabel(ylabel, fontsize=8, color='#888')
        ax.tick_params(colors='#555', labelsize=7.5)
        for spine in ax.spines.values():
            spine.set_color('#222')
        ax.grid(True, axis='y', color=GRID, linewidth=0.5)

    axes[0].legend(fontsize=8, facecolor='#111', edgecolor='#333',
                   labelcolor=FG, loc='lower right')

    fig.text(0.5, -0.02,
             f'N7/N8 limit  ·  T={TEMPERATURE}  ·  {N_RUNS} runs each  ·  '
             f'window={WINDOW}  stride={STRIDE}',
             ha='center', fontsize=8, color='#555', style='italic')

    fig.savefig(OUT_PNG, dpi=180, bbox_inches='tight', facecolor=BG)
    print(f'Saved: {OUT_PNG}')


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-runs',     type=int, default=N_RUNS)
    parser.add_argument('--plot-only',  action='store_true')
    parser.add_argument('--reclassify', action='store_true')
    args = parser.parse_args()

    nn, make_digest, synth_classify, F, torch = load_classifiers()

    raws    = json.loads(RAW_CACHE.read_text()) if RAW_CACHE.exists() else []
    records = json.loads(CLF_CACHE.read_text()) if CLF_CACHE.exists() else []
    print(f'Raw: {len(raws)}  Clf: {len(records)}')

    if args.plot_only:
        print_summary(records)
        plot(records)
        return

    if args.reclassify:
        records = []
        for raw in raws:
            clf = classify_response(raw['logprobs'], raw['top_logprobs'],
                                    nn, make_digest, synth_classify, F, torch)
            if clf:
                records.append({'model': raw['model'], 'prompt_key': raw['prompt_key'],
                                 'temperature': raw['temperature'],
                                 'source': raw['source'], **clf})
        CLF_CACHE.write_text(json.dumps(records, indent=1))
        print(f'Reclassified {len(records)} records.')
        print_summary(records)
        plot(records)
        return

    api_key = os.environ.get('OPENAI_API_KEY', '')
    gpt_client = None
    if api_key:
        from openai import OpenAI
        gpt_client = OpenAI(api_key=api_key)
    else:
        print('No OPENAI_API_KEY — skipping gpt-4o.')

    gem_client = None
    try:
        from google import genai
        gem_client = genai.Client(vertexai=True, project='vertex-trail-492121',
                                  location='us-central1')
    except Exception as e:
        print(f'Gemini client unavailable: {e}')

    clients = {'gpt-4o': gpt_client, 'gemini-2.5-flash': gem_client}

    for model in MODELS:
        client = clients[model]
        if client is None:
            print(f'\n{model}: client unavailable, skipping.')
            continue
        for key, prompt in PROMPTS.items():
            existing = sum(1 for r in raws
                           if r['prompt_key'] == key and r['model'] == model)
            needed   = args.n_runs - existing
            if needed <= 0:
                print(f'{model}/{key}: {existing} runs, skipping.')
                continue
            print(f'\n{model}/{key}: fetching {needed} runs...')
            for i in range(needed):
                print(f'  run {existing+i+1}/{args.n_runs} ...', end=' ', flush=True)
                try:
                    raw = FETCHERS[model](client, prompt)
                    raw_rec = {
                        'model':       model,
                        'prompt_key':  key,
                        'prompt':      prompt,
                        'temperature': TEMPERATURE,
                        'source':      'api',
                        'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                        **raw,
                    }
                    raws.append(raw_rec)
                    RAW_CACHE.write_text(json.dumps(raws, indent=1))

                    clf = classify_response(raw['logprobs'], raw['top_logprobs'],
                                            nn, make_digest, synth_classify, F, torch)
                    if clf is None:
                        print('too short, skip'); continue
                    records.append({'model': model, 'prompt_key': key,
                                    'temperature': TEMPERATURE, 'source': 'api', **clf})
                    CLF_CACHE.write_text(json.dumps(records, indent=1))
                    t_l = f'{clf["t_lock"]:.3f}' if clf['t_lock'] is not None else 'None'
                    print(f'frac={clf["frac_above"]:.2f}  t_lock={t_l}  '
                          f'cross={clf["n_crossings"]}  label={clf["full_synth_label"]}')
                except Exception as e:
                    print(f'ERROR: {e}')

    print_summary(records)
    plot(records)


if __name__ == '__main__':
    main()
