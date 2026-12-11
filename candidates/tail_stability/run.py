"""
tail_stability/run.py — test whether Flash's hidden contender pool is structural or noise.

For each prompt × model, fetches N_RUNS independent responses and computes
tail mass statistics per run, split by H-stratum (committed / transitional / vacuum).

Writes results.jsonl — one record per (prompt_key, model, run_idx).

Usage:
    cd classifier
    OPENAI_API_KEY=... python experiments/tail_stability/run.py
    python experiments/tail_stability/run.py --analyse-only
"""

import argparse, json, os, sys, time, numpy as np
from pathlib import Path
from datetime import datetime, timezone

HERE = Path(__file__).parent
ROOT = HERE.parent.parent.parent
RESULTS = HERE / 'results.jsonl'

MODELS       = ['gpt-4o', 'gemini-2.5-flash']
TEMPERATURE  = 0.7
MAX_TOKENS   = 600
TOP_LOGPROBS = 5
N_RUNS       = 5

# Prompts span committed (derivation) and uncommitted (discourse) regimes.
# Reused from prior experiments where possible.
PROMPTS = {
    # Strong single-shadow — expect Flash wired_tight sections
    'perpetuity':    'Explain why the present value of a perpetuity is C/r.',
    'primes':        'Explain why there are infinitely many prime numbers.',
    'euler_char':    'Compute the Euler characteristic of the torus.',
    'bayes':         'Derive Bayes theorem from the definition of conditional probability.',
    # Multi-shadow / discourse — expect Flash to stay uncommitted
    'transport':     'Tell me about the advantages, disadvantages, and specificities of public transport vs individual transport.',
    'natsel':        'Explain why natural selection leads to adaptation.',
    'action_pot':    'Explain why action potentials are all-or-nothing events.',
    # Boundary case — weak shadow, GPT-4o searches, Flash locks (possibly wrong)
    'n78':           'is there a limit N7/N8 as M goes to infinity, where NX = ||{x: x=2^k, k=0,1,2,3,... and x<M}||?',
}

H_COMMITTED    = 0.30
H_TRANSITIONAL = 0.80   # committed: H<0.30, transitional: 0.30–0.80, vacuum: ≥0.80


# ── token-level helpers ───────────────────────────────────────────────────────

def token_H(top_lps):
    lps = np.array(top_lps, dtype=float)
    lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def tail_mass(top_lps):
    return max(0.0, 1.0 - sum(np.exp(v) for v in top_lps))

def p54_ratio(top_lps):
    """p5/p4 ratio (last two visible tokens, normalised)."""
    probs = np.exp(np.array(top_lps, dtype=float))
    probs /= probs.sum()
    return float(probs[4] / (probs[3] + 1e-12))

def stratum(h):
    if h < H_COMMITTED:    return 'committed'
    if h < H_TRANSITIONAL: return 'transitional'
    return 'vacuum'

def summarise(top_lps_list):
    """Aggregate token-level stats across a response."""
    by_stratum = {'committed': [], 'transitional': [], 'vacuum': []}
    ratios_by_stratum = {'committed': [], 'transitional': [], 'vacuum': []}
    for t in top_lps_list:
        h  = token_H(t)
        tm = tail_mass(t)
        r  = p54_ratio(t)
        s  = stratum(h)
        by_stratum[s].append(tm)
        ratios_by_stratum[s].append(r)

    result = {}
    for s, tms in by_stratum.items():
        if tms:
            tms = np.array(tms)
            rats = np.array(ratios_by_stratum[s])
            from scipy.stats import spearmanr
            corr = float(spearmanr(rats, tms).statistic) if len(tms) >= 5 and tms.std() > 1e-8 and rats.std() > 1e-8 else float('nan')
            result[s] = {
                'n':         int(len(tms)),
                'mean_tail': float(tms.mean()),
                'std_tail':  float(tms.std()),
                'p95_tail':  float(np.percentile(tms, 95)),
                'corr_p54':  corr,
            }
        else:
            result[s] = {'n': 0, 'mean_tail': float('nan'), 'std_tail': float('nan'),
                         'p95_tail': float('nan'), 'corr_p54': float('nan')}
    return result


# ── API fetchers ──────────────────────────────────────────────────────────────

def fetch_gpt4o(client, prompt):
    resp = client.chat.completions.create(
        model='gpt-4o',
        messages=[{'role': 'user', 'content': prompt}],
        max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
        logprobs=True, top_logprobs=TOP_LOGPROBS,
    )
    choice  = resp.choices[0]
    tokens  = choice.logprobs.content
    lps     = [t.logprob for t in tokens]
    top_lps = [[c.logprob for c in t.top_logprobs] for t in tokens]
    return {'logprobs': lps, 'top_logprobs': top_lps,
            'n_tokens': len(lps), 'finish_reason': choice.finish_reason}


def fetch_gemini(client, prompt):
    from google.genai import types
    resp = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt,
        config=types.GenerateContentConfig(
            max_output_tokens=MAX_TOKENS, temperature=TEMPERATURE,
            response_logprobs=True, logprobs=TOP_LOGPROBS,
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
    return {'logprobs': chosen, 'top_logprobs': top_lps,
            'n_tokens': len(chosen), 'finish_reason': str(cand.finish_reason)}

FETCHERS = {'gpt-4o': fetch_gpt4o, 'gemini-2.5-flash': fetch_gemini}


# ── ICC (one-way random, consistency) ────────────────────────────────────────

def icc(values_by_group):
    """
    values_by_group: dict {group_key: [v1, v2, ...]}
    Returns ICC(1,1) — one-way random effects, single measures, consistency.
    """
    groups = [np.array(v) for v in values_by_group.values() if len(v) >= 2]
    if len(groups) < 2:
        return float('nan')
    k = min(len(g) for g in groups)  # runs per group
    groups = [g[:k] for g in groups]
    n = len(groups)
    grand_mean = np.mean([v for g in groups for v in g])
    ss_between = k * sum((g.mean() - grand_mean)**2 for g in groups)
    ss_within  = sum(((g - g.mean())**2).sum() for g in groups)
    ms_between = ss_between / (n - 1)
    ms_within  = ss_within  / (n * (k - 1))
    denom = ms_between + (k - 1) * ms_within
    return float((ms_between - ms_within) / denom) if denom > 1e-12 else float('nan')


# ── main ──────────────────────────────────────────────────────────────────────

def run_fetch(args):
    api_key = os.environ.get('OPENAI_API_KEY', '')
    from openai import OpenAI
    gpt_client = OpenAI(api_key=api_key)
    from google import genai
    gem_client = genai.Client(vertexai=True, project='vertex-trail-492121',
                              location='us-central1')
    clients = {'gpt-4o': gpt_client, 'gemini-2.5-flash': gem_client}

    # load already-done records to allow resuming
    done = set()
    if RESULTS.exists():
        with open(RESULTS) as f:
            for line in f:
                r = json.loads(line)
                done.add((r['prompt_key'], r['model'], r['run_idx']))

    total = len(PROMPTS) * len(MODELS) * N_RUNS
    done_count = len(done)
    print(f'Total calls planned: {total}  Already done: {done_count}')

    with open(RESULTS, 'a') as out:
        for prompt_key, prompt_text in PROMPTS.items():
            for model in MODELS:
                fetcher = FETCHERS[model]
                client  = clients[model]
                for run_idx in range(N_RUNS):
                    if (prompt_key, model, run_idx) in done:
                        print(f'  skip {prompt_key}/{model}/{run_idx}')
                        continue
                    try:
                        raw = fetcher(client, prompt_text)
                        stats = summarise(raw['top_logprobs'])
                        record = {
                            'ts':         datetime.now(timezone.utc).isoformat(),
                            'prompt_key': prompt_key,
                            'model':      model,
                            'run_idx':    run_idx,
                            'n_tokens':   raw['n_tokens'],
                            'finish_reason': str(raw['finish_reason']),
                            'strata':     stats,
                        }
                        out.write(json.dumps(record) + '\n')
                        out.flush()
                        ct = stats['committed']['n']
                        mt = stats['committed']['mean_tail']
                        print(f'  {prompt_key:<14} {model:<22} run={run_idx}'
                              f'  committed_n={ct:>3}  mean_tail={mt:.4f}')
                        time.sleep(0.3)
                    except Exception as e:
                        print(f'  ERROR {prompt_key}/{model}/{run_idx}: {e}')


def analyse():
    if not RESULTS.exists():
        print('No results.jsonl found. Run without --analyse-only first.')
        return

    records = []
    with open(RESULTS) as f:
        for line in f:
            records.append(json.loads(line))

    print(f'Loaded {len(records)} records')
    print()

    # ICC per model per stratum
    strata = ['committed', 'transitional', 'vacuum']
    print('=== ICC (intraclass correlation) on mean_tail ===')
    print(f'{"model":<25} {"stratum":<14} {"ICC":>7}  interpretation')
    for model in MODELS:
        for s in strata:
            by_prompt = {}
            for r in records:
                if r['model'] != model: continue
                v = r['strata'][s]['mean_tail']
                if not np.isnan(v):
                    by_prompt.setdefault(r['prompt_key'], []).append(v)
            ic = icc(by_prompt)
            interp = ('structural (>0.5)' if not np.isnan(ic) and ic > 0.5
                      else 'noise (<0.2)'  if not np.isnan(ic) and ic < 0.2
                      else 'intermediate' if not np.isnan(ic)
                      else 'n/a')
            print(f'  {model:<23} {s:<14} {ic:>7.3f}  {interp}')
        print()

    # Per-prompt mean_tail in committed stratum, across runs
    print('=== mean_tail (committed) per prompt — across runs ===')
    print(f'{"prompt":<16} ', end='')
    for model in MODELS:
        print(f'  {model[:20]:<22}', end='')
    print()
    for pk in PROMPTS:
        print(f'{pk:<16} ', end='')
        for model in MODELS:
            vals = [r['strata']['committed']['mean_tail']
                    for r in records
                    if r['prompt_key']==pk and r['model']==model
                    and not np.isnan(r['strata']['committed']['mean_tail'])]
            if vals:
                print(f'  {np.mean(vals):.4f}±{np.std(vals):.4f} (n={len(vals)})  ', end='')
            else:
                print(f'  {"---":<25}', end='')
        print()

    print()
    # Correlation p54 vs tail — is the anti-correlation stable across runs?
    print('=== mean within-run corr(p5/p4, tail) in committed stratum ===')
    print(f'{"model":<25} {"mean_corr":>10} {"std_corr":>9} {"n_runs":>7}')
    for model in MODELS:
        vals = [r['strata']['committed']['corr_p54']
                for r in records
                if r['model']==model
                and not np.isnan(r['strata']['committed']['corr_p54'])]
        if vals:
            print(f'  {model:<23} {np.mean(vals):>10.3f} {np.std(vals):>9.3f} {len(vals):>7}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--analyse-only', action='store_true')
    args = ap.parse_args()
    if args.analyse_only:
        analyse()
    else:
        run_fetch(args)
        print()
        analyse()
