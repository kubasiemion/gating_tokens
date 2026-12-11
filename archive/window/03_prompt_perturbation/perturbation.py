"""
03 — Prompt perturbation.

Tests whether small phrasing changes shift classifier scores by altering the phase
relationship between activated constraint sub-systems.

Usage:
    cd classifier
    OPENAI_API_KEY=... python experiments/window/03_prompt_perturbation/perturbation.py
    python experiments/window/03_prompt_perturbation/perturbation.py --plot-only
    python experiments/window/03_prompt_perturbation/perturbation.py --reclassify
"""

import argparse, json, os, sys, numpy as np
from pathlib import Path
from datetime import datetime, timezone

HERE  = Path(__file__).parent
ROOT  = HERE.parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))

RAW_CACHE = HERE / 'perturbation_raw.json'
CLF_CACHE = HERE / 'perturbation_clf.json'
OUT_PNG   = HERE / 'perturbation.png'

TEMPERATURE  = 0.7
MAX_TOKENS   = 700
TOP_LOGPROBS = 5
N_RUNS       = 3
WINDOW       = 50
STRIDE       = 10
SIGMA        = 12

PROMPTS = {
    # ── perpetuity ────────────────────────────────────────────────────────────
    'perp_baseline':   'Explain why the present value of a perpetuity is C/r.',
    'perp_show':       'Show that the present value of a perpetuity is C/r.',
    'perp_derive':     'Derive the formula for the present value of a perpetuity.',
    'perp_simple':     'In simple terms, explain why the present value of a perpetuity is C/r.',
    'perp_constrained':'Using the formula for an infinite geometric series, show that the present value of a perpetuity is C/r.',
    'perp_what':       'What is the present value of a perpetuity?',
    # ── action potentials ─────────────────────────────────────────────────────
    'ap_baseline':     'Explain why action potentials are all-or-nothing events.',
    'ap_why':          'Why are action potentials all-or-nothing?',
    'ap_biophysical':  'Describe the biophysical mechanism that makes action potentials all-or-nothing.',
    'ap_simple':       'In simple terms, why are action potentials all-or-nothing?',
    'ap_constrained':  'Using the concept of positive feedback, explain why action potentials are all-or-nothing.',
}

# grouping for display
GROUPS = {
    'perpetuity': ['perp_baseline', 'perp_show', 'perp_derive',
                   'perp_simple', 'perp_constrained', 'perp_what'],
    'action_pot': ['ap_baseline', 'ap_why', 'ap_biophysical',
                   'ap_simple', 'ap_constrained'],
}

SHORT_LABELS = {
    'perp_baseline':    'Explain why... (baseline)',
    'perp_show':        'Show that...',
    'perp_derive':      'Derive the formula...',
    'perp_simple':      'In simple terms...',
    'perp_constrained': 'Using geom. series...',
    'perp_what':        'What is...?',
    'ap_baseline':      'Explain why... (baseline)',
    'ap_why':           'Why are...?',
    'ap_biophysical':   'Biophysical mechanism...',
    'ap_simple':        'In simple terms...',
    'ap_constrained':   'Using pos. feedback...',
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


# ── summary ───────────────────────────────────────────────────────────────────
def print_summary(records):
    for group, keys in GROUPS.items():
        print(f'\n── {group} ──')
        print(f'  {"prompt_key":<20}  {"n":>2}  {"frac>0.5":>8}  {"nn_mean":>7}  '
              f'{"h_start":>7}  {"synth_P":>7}  {"% reas":>7}')
        print('  ' + '─' * 65)
        for key in keys:
            grp = [r for r in records if r['prompt_key'] == key]
            if not grp:
                print(f'  {key:<20}  --')
                continue
            frac  = np.mean([r['frac_above']       for r in grp])
            nn_m  = np.mean([r['nn_mean']           for r in grp])
            hs    = np.mean([r['h_start']           for r in grp])
            syn   = np.mean([r['full_synth_prob']   for r in grp])
            n_r   = sum(1 for r in grp if r['full_synth_label'] == 'reasoning')
            print(f'  {key:<20}  {len(grp):>2}  {frac:>8.3f}  {nn_m:>7.3f}  '
                  f'{hs:>7.3f}  {syn:>7.3f}  {n_r/len(grp)*100:>6.0f}%')


# ── plot ──────────────────────────────────────────────────────────────────────
def plot(records):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    BG   = '#0d0d0d'
    FG   = '#e0e0e0'
    GRID = '#1e1e1e'

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout='constrained')
    fig.patch.set_facecolor(BG)

    metrics = [
        ('frac_above',    'Frac windows P(reas) > 0.5'),
        ('h_start',       'h_start (mean H, first 20 tok)'),
    ]

    for row, (group, keys) in enumerate(GROUPS.items()):
        for col, (metric, ylabel) in enumerate(metrics):
            ax = axes[row][col]
            ax.set_facecolor(BG)

            grp_means, grp_stds, labels = [], [], []
            for key in keys:
                recs = [r for r in records if r['prompt_key'] == key]
                vals = [r[metric] for r in recs] if recs else [0]
                grp_means.append(np.mean(vals))
                grp_stds.append(np.std(vals))
                labels.append(SHORT_LABELS.get(key, key))

            x = np.arange(len(keys))
            colors = ['#5b9bd5' if 'baseline' in k else
                      '#4dac26' if any(w in k for w in ['show','derive','biophysical','constrained']) else
                      '#d6604d' if 'simple' in k else
                      '#e08030'
                      for k in keys]

            bars = ax.bar(x, grp_means, color=colors, alpha=0.75, zorder=3)
            ax.errorbar(x, grp_means, yerr=grp_stds,
                        fmt='none', color='white', capsize=4, lw=1.2, zorder=4)

            # individual dots
            for xi, key in enumerate(keys):
                recs = [r for r in records if r['prompt_key'] == key]
                vals = [r[metric] for r in recs]
                jitter = np.random.default_rng(42).uniform(-0.1, 0.1, len(vals))
                ax.scatter(np.full(len(vals), xi) + jitter, vals,
                           color='white', s=25, zorder=5, alpha=0.7)

            if metric == 'frac_above':
                ax.axhline(0.5, color='#444', lw=0.8, ls='--', alpha=0.6)
                ax.set_ylim(0, 1)
            else:
                ax.set_ylim(0, max(grp_means) * 1.3 + 0.05)

            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=7.5, color=FG, rotation=15, ha='right')
            ax.set_title(f'{group}  ·  {ylabel}', fontsize=9, color=FG, pad=8)
            ax.set_ylabel(ylabel, fontsize=8, color='#888')
            ax.tick_params(colors='#555', labelsize=7.5)
            for spine in ax.spines.values():
                spine.set_color('#222')
            ax.grid(True, axis='y', color=GRID, linewidth=0.5)

    fig.text(0.5, -0.01,
             f'Prompt perturbation  ·  GPT-4o  ·  T={TEMPERATURE}  ·  {N_RUNS} runs each',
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
                records.append({'prompt_key': raw['prompt_key'],
                                 'temperature': raw['temperature'],
                                 'source': raw['source'], **clf})
        CLF_CACHE.write_text(json.dumps(records, indent=1))
        print(f'Reclassified {len(records)} records.')
        print_summary(records)
        plot(records)
        return

    api_key = os.environ.get('OPENAI_API_KEY', '')
    if not api_key:
        print('Set OPENAI_API_KEY.'); sys.exit(1)
    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    for key, prompt in PROMPTS.items():
        existing = sum(1 for r in raws if r['prompt_key'] == key)
        needed   = args.n_runs - existing
        if needed <= 0:
            print(f'{key}: {existing} runs, skipping.')
            continue
        print(f'\n{key}: fetching {needed} runs...')
        for i in range(needed):
            print(f'  run {existing+i+1}/{args.n_runs} ...', end=' ', flush=True)
            try:
                raw = fetch_gpt4o(client, prompt)
                raw_rec = {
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
                records.append({'prompt_key': key, 'temperature': TEMPERATURE,
                                 'source': 'api', **clf})
                CLF_CACHE.write_text(json.dumps(records, indent=1))
                print(f'frac={clf["frac_above"]:.2f}  h_start={clf["h_start"]:.3f}  '
                      f'label={clf["full_synth_label"]}')
            except Exception as e:
                print(f'ERROR: {e}')

    print_summary(records)
    plot(records)


if __name__ == '__main__':
    main()
