"""
04 — Single-shadow vs multi-shadow: constraint effect direction.

Tests whether a constraint prompt helps single-shadow problems and hurts
multi-shadow problems, as predicted from experiment 03.

Usage:
    cd classifier
    OPENAI_API_KEY=... python experiments/window/04_shadow_structure/shadow_structure.py
    python experiments/window/04_shadow_structure/shadow_structure.py --plot-only
    python experiments/window/04_shadow_structure/shadow_structure.py --reclassify
"""

import argparse, json, os, sys, numpy as np
from pathlib import Path
from datetime import datetime, timezone

HERE = Path(__file__).parent
ROOT = HERE.parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))

RAW_CACHE = HERE / 'shadow_structure_raw.json'
CLF_CACHE = HERE / 'shadow_structure_clf.json'
OUT_PNG   = HERE / 'shadow_structure.png'

MODELS       = ['gpt-4o', 'gemini-2.5-flash']
TEMPERATURE  = 0.7
MAX_TOKENS   = 700
TOP_LOGPROBS = 5
N_RUNS       = 3
WINDOW       = 50
STRIDE       = 10
SIGMA        = 12

PROMPTS = {
    'primes_baseline':    'Explain why there are infinitely many prime numbers.',
    'primes_constrained': "Using Euclid's proof by contradiction, show that there are infinitely many prime numbers.",
    'natsel_baseline':    'Explain why natural selection leads to adaptation.',
    'natsel_constrained': 'Using the concept of heritable variation, explain why natural selection leads to adaptation.',
}

GROUPS = {
    'primes (single-shadow)':           ['primes_baseline', 'primes_constrained'],
    'natural selection (multi-shadow)':  ['natsel_baseline',  'natsel_constrained'],
}

SHORT_LABELS = {
    'primes_baseline':    'Explain why...\n(baseline)',
    'primes_constrained': "Euclid's proof by\ncontradiction...",
    'natsel_baseline':    'Explain why...\n(baseline)',
    'natsel_constrained': 'Using heritable\nvariation...',
}

# ── entropy helpers ───────────────────────────────────────────────────────────
from scipy.ndimage import gaussian_filter1d

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def gs(x):
    return gaussian_filter1d(np.asarray(x, dtype=float), sigma=SIGMA)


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
        for group, keys in GROUPS.items():
            print(f'\n  ── {group} ──')
            print(f'  {"key":<22}  {"n":>2}  {"frac>0.5":>8}  {"h_start":>7}  '
                  f'{"synth_P":>7}  {"std_d2H":>7}')
            print('  ' + '─' * 62)
            vals = {}
            for key in keys:
                grp = [r for r in records if r['prompt_key'] == key and r['model'] == model]
                if not grp:
                    print(f'  {key:<22}  --')
                    continue
                frac = np.mean([r['frac_above']     for r in grp])
                hs   = np.mean([r['h_start']         for r in grp])
                syn  = np.mean([r['full_synth_prob'] for r in grp])
                d2h  = np.mean([r['std_d2H']         for r in grp])
                vals[key] = frac
                print(f'  {key:<22}  {len(grp):>2}  {frac:>8.3f}  {hs:>7.3f}  '
                      f'{syn:>7.3f}  {d2h:>7.3f}')
            if len(vals) == 2:
                baseline, constrained = keys
                if baseline in vals and constrained in vals:
                    delta = vals[constrained] - vals[baseline]
                    direction = '↑ HELPS' if delta > 0 else '↓ HURTS'
                    print(f'  Δ(constrained − baseline) = {delta:+.3f}  {direction}')


# ── plot ──────────────────────────────────────────────────────────────────────
def plot(records):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    BG   = '#0d0d0d'
    FG   = '#e0e0e0'
    GRID = '#1e1e1e'

    model_colors = {'gpt-4o': '#5b9bd5', 'gemini-2.5-flash': '#e08030'}
    bar_alpha     = {'baseline': 0.85, 'constrained': 0.45}

    metric = 'frac_above'
    ylabel = 'Frac windows P(reas) > 0.5'

    all_groups  = list(GROUPS.items())
    group_gap   = 3.0
    model_gap   = 0.4
    bar_w       = 0.32

    fig, ax = plt.subplots(figsize=(13, 5.5), layout='constrained')
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    xtick_pos, xtick_labels = [], []

    for gi, (group_name, keys) in enumerate(all_groups):
        for mi, model in enumerate(MODELS):
            color = model_colors[model]
            x_model = gi * group_gap + mi * model_gap

            for bi, key in enumerate(keys):
                grp  = [r for r in records
                        if r['prompt_key'] == key and r['model'] == model]
                vals = [r[metric] for r in grp]
                mean = np.mean(vals) if vals else 0
                std  = np.std(vals)  if vals else 0
                xi   = x_model + bi * bar_w
                alpha = 0.85 if bi == 0 else 0.45
                hatch = '' if bi == 0 else '//'

                ax.bar(xi, mean, width=bar_w * 0.88, color=color, alpha=alpha,
                       hatch=hatch, zorder=3)
                if std > 0:
                    ax.errorbar(xi, mean, yerr=std, fmt='none',
                                color='white', capsize=3, lw=1.0, zorder=4)
                jitter = np.random.default_rng(gi*10+mi).uniform(-0.05, 0.05, len(vals))
                ax.scatter(np.full(len(vals), xi) + jitter, vals,
                           color='white', s=18, zorder=5, alpha=0.75)

            # delta arrow between baseline and constrained for this model
            grp_b = [r for r in records if r['prompt_key'] == keys[0] and r['model'] == model]
            grp_c = [r for r in records if r['prompt_key'] == keys[1] and r['model'] == model]
            if grp_b and grp_c:
                yb = np.mean([r[metric] for r in grp_b])
                yc = np.mean([r[metric] for r in grp_c])
                ax.annotate('', xy=(x_model + bar_w, yc), xytext=(x_model, yb),
                            arrowprops=dict(arrowstyle='->', color=color,
                                            lw=1.3, alpha=0.7))

            xtick_pos.append(x_model + bar_w / 2)
            xtick_labels.append(model.split('-')[0])

        # group label
        x_mid = gi * group_gap + (len(MODELS) - 1) * model_gap / 2 + bar_w / 2
        ax.text(x_mid, 1.02, group_name, ha='center', va='bottom',
                fontsize=8.5, color='#aaa', style='italic',
                transform=ax.get_xaxis_transform())

        # vertical separator
        if gi < len(all_groups) - 1:
            ax.axvline(gi * group_gap + len(MODELS) * model_gap + bar_w * 0.5,
                       color='#2a2a2a', lw=1.0, zorder=1)

    ax.axhline(0.5, color='#444', lw=0.8, ls='--', alpha=0.6)
    ax.set_ylim(0, 1.08)
    ax.set_xticks(xtick_pos)
    ax.set_xticklabels(xtick_labels, fontsize=8, color=FG)
    ax.set_ylabel(ylabel, fontsize=9, color='#888')
    ax.set_title('Single-shadow vs multi-shadow: constraint effect by model',
                 fontsize=11, color=FG, pad=10)
    ax.tick_params(colors='#555', labelsize=8)
    for spine in ax.spines.values():
        spine.set_color('#222')
    ax.grid(True, axis='y', color=GRID, linewidth=0.5)

    # legend
    handles = []
    for model, color in model_colors.items():
        handles.append(plt.Rectangle((0,0),1,1, color=color, alpha=0.85,
                                      label=f'{model} baseline'))
        handles.append(plt.Rectangle((0,0),1,1, color=color, alpha=0.45,
                                      hatch='//', label=f'{model} constrained'))
    ax.legend(handles=handles, fontsize=7.5, facecolor='#111', edgecolor='#333',
              labelcolor=FG, loc='upper right', ncol=2)

    fig.text(0.5, -0.02,
             f'T={TEMPERATURE}  ·  solid=baseline  ·  hatched=constrained  ·  '
             f'arrow shows Δ  ·  {N_RUNS} runs each',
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
                    print(f'frac={clf["frac_above"]:.2f}  h_start={clf["h_start"]:.3f}  '
                          f'label={clf["full_synth_label"]}')
                except Exception as e:
                    print(f'ERROR: {e}')

    print_summary(records)
    plot(records)


if __name__ == '__main__':
    main()
