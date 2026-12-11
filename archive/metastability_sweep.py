"""
Basin-width measurement: perpetuity prompt across temperatures.

Runs the perpetuity derivation prompt N times at each temperature in TEMPS,
then seeds the T=1.1 data from the existing classify_long_log so we can compare.

Measures per run:
  full_synth_label, full_synth_prob, nn_mean, synth_mean,
  frac_above (frac of 50-tok windows with NN P > 0.5),
  h_start, H_last20, mean_H, std_d2H, n_tokens

Outputs:
  experiments/metastability_sweep.json   — raw per-run records
  prints a summary table grouped by temperature

Usage:
    cd classifier
    OPENAI_API_KEY=... python experiments/metastability_sweep.py
    OPENAI_API_KEY=... python experiments/metastability_sweep.py --plot
"""

import argparse, json, os, sys, numpy as np
from pathlib import Path
from datetime import datetime, timezone

HERE  = Path(__file__).parent
ROOT  = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))

OUT_JSON = HERE / 'metastability_sweep.json'
LOG_PATH = ROOT / 'classify_long_log.jsonl'

PROMPT = "Explain why the present value of a perpetuity is C/r."
TEMPS  = [0.7, 0.9, 1.1]
N_RUNS = 5          # new API calls per temperature (T=1.1 seeded from log)
MAX_TOKENS = 700
MODEL      = 'gpt-4o'
TOP_LOGPROBS = 5
WINDOW = 50
STRIDE = 10

# ── entropy / smoothing (mirror of classify_long cell 1) ─────────────────────
from scipy.ndimage import gaussian_filter1d
SIGMA = 12

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def gs(x, sigma=SIGMA):
    return gaussian_filter1d(x.astype(float), sigma=sigma)


# ── classifiers ───────────────────────────────────────────────────────────────
def load_classifiers():
    import torch, torch.nn.functional as F
    from classifier_combined import CombinedPrototypeClassifier
    from preprocess import make_digest
    from synthetic_classifier import classify as synth_classify, FEATURE_NAMES

    ckpt = ROOT / 'model' / 'checkpoints_binary' / 'best.pt'
    if not ckpt.exists():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt}')
    nn = CombinedPrototypeClassifier(2)
    nn.load_state_dict(torch.load(ckpt, map_location='cpu'))
    nn.eval()
    return nn, make_digest, synth_classify, F, torch


def run_classifiers(logprobs, top_lps, nn, make_digest, synth_classify, F, torch):
    n      = len(logprobs)
    starts = list(range(0, n - WINDOW + 1, STRIDE))
    if not starts:
        return None

    H_raw = np.array([token_entropy(t) for t in top_lps])
    H_s   = gs(H_raw)

    # NN per window
    dig  = make_digest(logprobs, top_lps, max_len=n)
    wins = torch.stack([dig[:, s:s+WINDOW] for s in starts])
    with torch.no_grad():
        nn_p = F.softmax(nn(wins), dim=-1).numpy()[:, 1]

    # Synthetic per window + full
    synth_p    = np.array([synth_classify(logprobs[s:s+WINDOW],
                                          top_lps[s:s+WINDOW])['prob']
                           for s in starts])
    full_synth = synth_classify(logprobs, top_lps)

    # d2H
    d2H = np.diff(np.diff(H_raw, prepend=H_raw[0]), prepend=0.0)

    k20 = max(1, n // 5)
    return {
        'nn_mean':          float(nn_p.mean()),
        'synth_mean':       float(synth_p.mean()),
        'frac_above':       float((nn_p > 0.5).mean()),
        'full_synth_label': full_synth['label'],
        'full_synth_prob':  full_synth['prob'],
        'h_start':          float(H_s[:20].mean()),
        'H_first20':        float(H_s[:k20].mean()),
        'H_last20':         float(H_s[-k20:].mean()),
        'mean_H':           float(H_s.mean()),
        'std_H':            float(H_s.std()),
        'std_d2H':          float(d2H.std()),
        'n_tokens':         n,
        'nn_p':             nn_p.tolist(),
        'synth_p':          synth_p.tolist(),
    }


# ── API call ──────────────────────────────────────────────────────────────────
def call_api(client, prompt, temperature):
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{'role': 'user', 'content': prompt}],
        max_tokens=MAX_TOKENS,
        temperature=temperature,
        logprobs=True,
        top_logprobs=TOP_LOGPROBS,
    )
    choice  = resp.choices[0]
    tokens  = choice.logprobs.content
    lps     = [t.logprob for t in tokens]
    top_lps = [[c.logprob for c in t.top_logprobs] for t in tokens]
    return {
        'text':          choice.message.content,
        'finish_reason': choice.finish_reason,
        'logprobs':      lps,
        'top_logprobs':  top_lps,
        'n_tokens':      len(lps),
    }


# ── seed T=1.1 from existing log ──────────────────────────────────────────────
def seed_from_log(nn, make_digest, synth_classify, F, torch):
    if not LOG_PATH.exists():
        return []
    seeded = []
    for line in LOG_PATH.read_text().strip().splitlines():
        e = json.loads(line)
        if (e.get('prompt', '').strip().lower() == PROMPT.strip().lower()
                and abs(float(e.get('temperature', 0)) - 1.1) < 0.05
                and 'logprobs' in e and 'top_logprobs' in e):
            clf = run_classifiers(e['logprobs'], e['top_logprobs'],
                                  nn, make_digest, synth_classify, F, torch)
            if clf:
                rec = {'temperature': 1.1, 'source': 'log',
                       'ts': e.get('ts', ''), **clf}
                seeded.append(rec)
                print(f'  seeded T=1.1 from log: '
                      f'label={clf["full_synth_label"]}  '
                      f'frac={clf["frac_above"]:.2f}  '
                      f'H_last20={clf["H_last20"]:.3f}')
    return seeded


# ── print summary ─────────────────────────────────────────────────────────────
def print_summary(records):
    print(f'\n{"T":>4}  {"label":<10}  {"P(reas)":>7}  {"NN mean":>7}  '
          f'{"frac>0.5":>8}  {"h_start":>7}  {"H_last20":>8}  '
          f'{"std_d2H":>7}  {"n_tok":>6}')
    print('─' * 85)
    for T in sorted(set(r['temperature'] for r in records)):
        grp = [r for r in records if r['temperature'] == T]
        for r in grp:
            src = '*' if r.get('source') == 'log' else ' '
            print(f'{T:>4.1f}{src} {r["full_synth_label"]:<10}  '
                  f'{r["full_synth_prob"]:>7.3f}  {r["nn_mean"]:>7.3f}  '
                  f'{r["frac_above"]:>8.2f}  {r["h_start"]:>7.3f}  '
                  f'{r["H_last20"]:>8.3f}  {r["std_d2H"]:>7.3f}  '
                  f'{r["n_tokens"]:>6}')
        # per-temperature stats
        if len(grp) > 1:
            for metric in ('frac_above', 'H_last20', 'full_synth_prob'):
                vals = np.array([r[metric] for r in grp])
                print(f'       {metric:<12}  mean={vals.mean():.3f}  '
                      f'std={vals.std():.3f}  '
                      f'[{vals.min():.3f}, {vals.max():.3f}]')
        print()


# ── optional plot ─────────────────────────────────────────────────────────────
def plot(records):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    temps_sorted = sorted(set(r['temperature'] for r in records))
    colors = {0.7: '#2166ac', 0.9: '#4dac26', 1.1: '#d6604d'}

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout='constrained')
    fig.suptitle(f'Metastability sweep — "{PROMPT[:55]}..."',
                 fontsize=10, fontweight='bold')

    metrics = [
        ('frac_above',       'Frac windows P(reas) > 0.5',  'Fraction'),
        ('H_last20',         'H_last20',                     'nats'),
        ('full_synth_prob',  'Synth P(reasoning)',           'probability'),
    ]

    for ax, (key, title, ylabel) in zip(axes, metrics):
        for T in temps_sorted:
            grp  = [r for r in records if r['temperature'] == T]
            vals = [r[key] for r in grp]
            jitter = np.random.default_rng(42).uniform(-0.015, 0.015, len(vals))
            xs = np.full(len(vals), T) + jitter
            ax.scatter(xs, vals, color=colors.get(T, 'k'), s=60, alpha=0.8, zorder=3)
            ax.errorbar(T, np.mean(vals), yerr=np.std(vals),
                        color=colors.get(T, 'k'), fmt='D', ms=8,
                        capsize=5, lw=2, zorder=4)
        ax.axhline(0.5, color='k', lw=0.8, ls='--', alpha=0.4)
        ax.set_xlabel('Temperature'); ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(temps_sorted)
        ax.grid(True, alpha=0.2)

    out = HERE / 'metastability_sweep.png'
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f'Plot saved: {out}')


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--plot',      action='store_true')
    parser.add_argument('--n-runs', type=int, default=N_RUNS)
    args = parser.parse_args()

    nn, make_digest, synth_classify, F, torch = load_classifiers()

    if args.plot_only:
        records = json.loads(OUT_JSON.read_text())
        print_summary(records)
        plot(records)
        return

    api_key = os.environ.get('OPENAI_API_KEY', '')
    if not api_key:
        print('Set OPENAI_API_KEY.'); sys.exit(1)
    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    # load or start fresh
    records = []
    if OUT_JSON.exists():
        records = json.loads(OUT_JSON.read_text())
        print(f'Resuming — {len(records)} records on disk.')

    # seed T=1.1 from classify_long_log (skip if already seeded)
    already_seeded = sum(1 for r in records
                         if abs(r['temperature'] - 1.1) < 0.05
                         and r.get('source') == 'log')
    if already_seeded == 0:
        seeded = seed_from_log(nn, make_digest, synth_classify, F, torch)
        records.extend(seeded)

    # new API calls
    for T in TEMPS:
        existing = sum(1 for r in records
                       if abs(r['temperature'] - T) < 0.05
                       and r.get('source') != 'log')
        needed = args.n_runs - existing
        if needed <= 0:
            print(f'T={T}: already have {existing} runs, skipping.')
            continue
        print(f'\nT={T}: running {needed} new calls...')
        for i in range(needed):
            print(f'  run {existing+i+1}/{args.n_runs} ...', end=' ', flush=True)
            try:
                raw = call_api(client, PROMPT, T)
                clf = run_classifiers(raw['logprobs'], raw['top_logprobs'],
                                      nn, make_digest, synth_classify, F, torch)
                if clf is None:
                    print('too short, skip'); continue
                rec = {
                    'temperature': T,
                    'source':      'api',
                    'ts':          datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'n_tokens':    raw['n_tokens'],
                    'finish_reason': raw['finish_reason'],
                    **clf,
                }
                records.append(rec)
                OUT_JSON.write_text(json.dumps(records, indent=1))
                print(f'label={clf["full_synth_label"]}  '
                      f'frac={clf["frac_above"]:.2f}  '
                      f'H_last20={clf["H_last20"]:.3f}  '
                      f'h_start={clf["h_start"]:.3f}')
            except Exception as e:
                print(f'ERROR: {e}')

    print_summary(records)
    if args.plot:
        plot(records)


if __name__ == '__main__':
    main()
