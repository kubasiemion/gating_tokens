"""
Same prompts, different models: % reasoning detected.

Fetches N_RUNS responses per (prompt, model) pair, runs the full NN + synthetic
classifier pipeline, and plots a comparison chart.

Two cache files:
  model_comparison_raw.json   — full API responses (text + logprobs), written
                                 immediately after each call, never deleted
  model_comparison_cache.json — classifier results derived from raw; can be
                                 regenerated with --reclassify

GPT-4o data is seeded from classify_long_log where available.

Usage:
    cd classifier
    OPENAI_API_KEY=... python experiments/model_comparison.py
    OPENAI_API_KEY=... python experiments/model_comparison.py --n-runs 5
    python experiments/model_comparison.py --plot-only
    python experiments/model_comparison.py --reclassify   # re-derive from raw
"""

import argparse, json, os, sys, numpy as np
from pathlib import Path
from datetime import datetime, timezone

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))

RAW_CACHE = HERE / 'model_comparison_raw.json'
CLF_CACHE = HERE / 'model_comparison_cache.json'
OUT_PNG   = HERE / 'model_comparison.png'
LOG_PATH  = ROOT / 'classify_long_log.jsonl'

PROMPTS = {
    'perpetuity':  'Explain why the present value of a perpetuity is C/r.',
    'action_pot':  'Explain why action potentials are all-or-nothing events.',
    'forecasting': 'Explain why economic forecasting remains fundamentally unreliable.',
}
PROMPT_LABELS = {
    'perpetuity':  'Perpetuity C/r\n(derivation)',
    'action_pot':  'Action potentials\n(mechanistic)',
    'forecasting': 'Economic forecasting\n(discourse)',
}

MODELS       = ['gpt-4o', 'gemini-2.5-flash']
TEMPERATURE  = 0.7
MAX_TOKENS   = 700
TOP_LOGPROBS = 5
N_RUNS       = 3

WINDOW = 50
STRIDE = 10
SIGMA  = 12

# ── entropy / smoothing ───────────────────────────────────────────────────────
from scipy.ndimage import gaussian_filter1d

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def gs(x, sigma=SIGMA):
    return gaussian_filter1d(np.asarray(x, dtype=float), sigma=sigma)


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
    n = len(logprobs)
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
        'synth_mean':       float(synth_p.mean()),
        'frac_above':       float((nn_p > 0.5).mean()),
        'full_synth_label': full_synth['label'],
        'full_synth_prob':  full_synth['prob'],
        'h_start':          float(H_s[:20].mean()),
        'H_last20':         float(H_s[-k20:].mean()),
        'mean_H':           float(H_s.mean()),
        'std_d2H':          float(d2H.std()),
        'n_tokens':         n,
        'nn_p':             nn_p.tolist(),
    }


# ── raw cache helpers ─────────────────────────────────────────────────────────
def load_raw():
    if RAW_CACHE.exists():
        return json.loads(RAW_CACHE.read_text())
    return []

def save_raw(raws):
    RAW_CACHE.write_text(json.dumps(raws, indent=1))

def load_clf():
    if CLF_CACHE.exists():
        return json.loads(CLF_CACHE.read_text())
    return []

def save_clf(records):
    CLF_CACHE.write_text(json.dumps(records, indent=1))


# ── GPT-4o: seed from log ────────────────────────────────────────────────────
def seed_gpt_from_log():
    """Extract raw-compatible records from classify_long_log."""
    if not LOG_PATH.exists():
        return []
    log = [json.loads(l) for l in LOG_PATH.read_text().strip().splitlines()]
    result = []
    for key, prompt in PROMPTS.items():
        needle = prompt.strip().rstrip('.').lower()
        matches = [e for e in log
                   if e['prompt'].strip().rstrip('.').lower() == needle
                   and 'top_logprobs' in e]
        for e in matches:
            result.append({
                'model':       'gpt-4o',
                'prompt_key':  key,
                'prompt':      prompt,
                'temperature': float(e.get('temperature', TEMPERATURE)),
                'source':      'log',
                'ts':          e.get('ts', ''),
                'text':        e.get('text', ''),
                'logprobs':    e['logprobs'],
                'top_logprobs': e['top_logprobs'],
                'n_tokens':    len(e['logprobs']),
                'finish_reason': e.get('finish_reason', ''),
            })
    return result


# ── API fetch ─────────────────────────────────────────────────────────────────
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


# ── plot ──────────────────────────────────────────────────────────────────────
def plot(records):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    BG   = '#0d0d0d'
    FG   = '#e0e0e0'
    GRID = '#1e1e1e'
    model_colors = {
        'gpt-4o':           '#5b9bd5',
        'gemini-2.5-flash': '#e08030',
    }

    prompt_keys = list(PROMPTS.keys())
    models_used = list(model_colors.keys())
    n_prompts   = len(prompt_keys)
    n_models    = len(models_used)
    bar_w       = 0.32
    x           = np.arange(n_prompts)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), layout='constrained')
    fig.patch.set_facecolor(BG)

    metrics = [
        ('frac_above',      'Frac windows P(reas) > 0.5', [0, 1]),
        ('nn_mean',         'NN mean P(reasoning)',        [0, 1]),
        ('full_synth_prob', 'Synth P(reasoning)',          [0, 1]),
    ]

    for ax, (metric, title, ylim) in zip(axes, metrics):
        ax.set_facecolor(BG)
        offsets = np.linspace(-(n_models-1)/2, (n_models-1)/2, n_models) * bar_w

        for mi, model in enumerate(models_used):
            color = model_colors[model]
            bar_vals, dot_groups = [], []
            for key in prompt_keys:
                grp  = [r for r in records if r['model'] == model and r['prompt_key'] == key]
                vals = [r[metric] for r in grp]
                bar_vals.append(np.mean(vals) if vals else 0)
                dot_groups.append(vals)

            xi = x + offsets[mi]
            ax.bar(xi, bar_vals, width=bar_w * 0.85,
                   color=color, alpha=0.7, zorder=3, label=model)
            for xi_i, vals in zip(xi, dot_groups):
                jitter = np.random.default_rng(42).uniform(-0.03, 0.03, len(vals))
                ax.scatter(np.full(len(vals), xi_i) + jitter, vals,
                           color=color, s=40, zorder=5, alpha=0.95,
                           edgecolors='white', linewidths=0.5)

        ax.axhline(0.5, color='#444', lw=0.8, ls='--', alpha=0.7, zorder=2)
        ax.set_ylim(ylim)
        ax.set_xticks(x)
        ax.set_xticklabels([PROMPT_LABELS[k] for k in prompt_keys],
                           fontsize=8.5, color=FG)
        ax.set_title(title, fontsize=10, color=FG, pad=10)
        ax.set_ylabel('probability / fraction', fontsize=8, color='#888')
        ax.tick_params(colors='#555', labelsize=8)
        for spine in ax.spines.values():
            spine.set_color('#222')
        ax.grid(True, axis='y', color=GRID, linewidth=0.6, zorder=0)

    handles = [plt.Rectangle((0,0),1,1, color=model_colors[m], alpha=0.8)
               for m in models_used]
    axes[0].legend(handles, models_used, fontsize=8.5, facecolor='#111',
                   edgecolor='#333', labelcolor=FG, loc='upper right')

    fig.text(0.5, -0.02,
             f'GPT-4o vs Gemini 2.5 Flash  ·  T={TEMPERATURE}  ·  window={WINDOW} tok  ·  '
             f'NN (93%) + Synthetic LR (99%)',
             ha='center', fontsize=8, color='#555', style='italic')

    fig.savefig(OUT_PNG, dpi=180, bbox_inches='tight', facecolor=BG)
    print(f'Saved: {OUT_PNG}')


# ── summary ───────────────────────────────────────────────────────────────────
def print_summary(records):
    models = sorted(set(r['model'] for r in records))
    print(f'\n{"model":<22}  {"prompt":<14}  {"n":>2}  {"frac>0.5":>8}  '
          f'{"nn_mean":>7}  {"synth_P":>7}  {"% reas":>7}')
    print('─' * 80)
    for model in models:
        for key in PROMPTS:
            grp = [r for r in records if r['model'] == model and r['prompt_key'] == key]
            if not grp: continue
            frac  = np.mean([r['frac_above'] for r in grp])
            nn_m  = np.mean([r['nn_mean'] for r in grp])
            syn_m = np.mean([r['full_synth_prob'] for r in grp])
            n_reas = sum(1 for r in grp if r['full_synth_label'] == 'reasoning')
            print(f'{model:<22}  {key:<14}  {len(grp):>2}  '
                  f'{frac:>8.2f}  {nn_m:>7.3f}  {syn_m:>7.3f}  '
                  f'{n_reas/len(grp)*100:>6.0f}%')
        print()


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-runs',     type=int, default=N_RUNS)
    parser.add_argument('--plot-only',  action='store_true')
    parser.add_argument('--reclassify', action='store_true',
                        help='Re-derive classifier results from raw cache')
    args = parser.parse_args()

    nn, make_digest, synth_classify, F, torch = load_classifiers()

    raws    = load_raw()
    records = load_clf()
    print(f'Raw cache: {len(raws)} records  |  Clf cache: {len(records)} records')

    if args.plot_only:
        print_summary(records)
        plot(records)
        return

    if args.reclassify:
        print('Reclassifying from raw cache...')
        records = []
        for raw in raws:
            clf = classify_response(raw['logprobs'], raw['top_logprobs'],
                                    nn, make_digest, synth_classify, F, torch)
            if clf:
                records.append({'model': raw['model'], 'prompt_key': raw['prompt_key'],
                                 'temperature': raw['temperature'], 'source': raw['source'],
                                 **clf})
        save_clf(records)
        print(f'Reclassified {len(records)} records.')
        print_summary(records)
        plot(records)
        return

    # ── seed GPT-4o from log ──────────────────────────────────────────────────
    gpt_log_keys = {r['prompt_key'] for r in raws
                    if r['model'] == 'gpt-4o' and r.get('source') == 'log'}
    if len(gpt_log_keys) < len(PROMPTS):
        print('Seeding GPT-4o from log...')
        seeded = seed_gpt_from_log()
        added = 0
        for raw in seeded:
            key = raw['prompt_key']
            if key in gpt_log_keys:
                continue  # already have log entries for this prompt
            raws.append(raw)
            save_raw(raws)
            clf = classify_response(raw['logprobs'], raw['top_logprobs'],
                                    nn, make_digest, synth_classify, F, torch)
            if clf:
                records.append({'model': 'gpt-4o', 'prompt_key': key,
                                 'temperature': raw['temperature'], 'source': 'log', **clf})
                save_clf(records)
                print(f'  gpt-4o {key}: frac={clf["frac_above"]:.2f}  '
                      f'label={clf["full_synth_label"]}  T={raw["temperature"]}  (log)')
            added += 1
        if added == 0:
            print('  (nothing new from log)')

    # ── fetch new runs ────────────────────────────────────────────────────────
    api_key    = os.environ.get('OPENAI_API_KEY', '')
    gpt_client = None
    if api_key:
        from openai import OpenAI
        gpt_client = OpenAI(api_key=api_key)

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
        fetcher = FETCHERS[model]

        for key, prompt in PROMPTS.items():
            existing = sum(1 for r in raws if r['model'] == model and r['prompt_key'] == key)
            needed   = args.n_runs - existing
            if needed <= 0:
                print(f'{model}/{key}: {existing} runs in raw cache, skipping.')
                continue
            if client is None:
                print(f'{model}/{key}: need {needed} runs but client unavailable.')
                continue

            print(f'\n{model}/{key}: fetching {needed} runs...')
            for i in range(needed):
                print(f'  run {existing+i+1}/{args.n_runs} ...', end=' ', flush=True)
                try:
                    raw = fetcher(client, prompt)
                    # ── write raw immediately ──────────────────────────────
                    raw_rec = {
                        'model': model, 'prompt_key': key, 'prompt': prompt,
                        'temperature': TEMPERATURE, 'source': 'api',
                        'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                        **raw,
                    }
                    raws.append(raw_rec)
                    save_raw(raws)
                    # ── then classify ──────────────────────────────────────
                    clf = classify_response(raw['logprobs'], raw['top_logprobs'],
                                            nn, make_digest, synth_classify, F, torch)
                    if clf is None:
                        print('too short, skip'); continue
                    records.append({'model': model, 'prompt_key': key,
                                    'temperature': TEMPERATURE, 'source': 'api', **clf})
                    save_clf(records)
                    print(f'frac={clf["frac_above"]:.2f}  label={clf["full_synth_label"]}  '
                          f'n={raw["n_tokens"]}')
                except Exception as e:
                    print(f'ERROR: {e}')

    print_summary(records)
    plot(records)


if __name__ == '__main__':
    main()
