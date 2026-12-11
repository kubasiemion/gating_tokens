"""
sweep.py — temperature × model sweep for a single prompt
experiments/11_prompt_stability/

Harvests N runs per (model, temperature) combination and compares trajectory
character across the sweep. Designed for "uncommitted" prompts where the
committed/uncommitted balance is expected to shift with temperature.

Usage:
    cd classifier
    # GPT-4o harvest:
    OPENAI_API_KEY=sk-... python experiments/11_prompt_stability/sweep.py

    # Flash harvest (Vertex AI — run by user):
    python experiments/11_prompt_stability/sweep.py --harvest-flash

    # Analysis only:
    python experiments/11_prompt_stability/sweep.py --analyse-only

Output: raw_sweep/{model}_T{temp}_run{i:02d}.json
"""

import argparse, json, os, sys, time
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks

HERE     = Path(__file__).parent
RAW      = HERE / 'raw_sweep'
RES      = HERE / 'results_sweep.json'
RAW.mkdir(exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
SIGMA_H   = 4
SIGMA_GH  = 16.65
T_C       = 33.3
SG_WINDOW = 11
SG_ORDER  = 3
PROMINENCE = 0.05
THETA     = 0.50
MIN_RUN   = 15

PROMPT      = 'Are parrots more intelligent than dogs?'
PROMPT_ID   = 'parrots'
GPT_MODEL   = 'gpt-4o'
FLASH_MODEL = 'gemini-2.5-flash'
TEMPERATURES = [0.3, 0.7, 1.0, 1.3]
N_RUNS      = 6
MAX_TOKENS  = 500
TOP_LOGPROBS = 5

# Vertex AI config (Flash only)
GEM_PROJECT  = 'vertex-trail-492121'
GEM_LOCATION = 'us-central1'


# ── Signal pipeline (mirrors run.py / _orbital_nb_code.py) ───────────────────

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def token_tail(top_k):
    lps = np.array(top_k, dtype=float)
    return float(max(0.0, 1.0 - np.exp(lps).sum()))

def compute_signals(top_lps):
    n       = len(top_lps)
    H_raw   = np.array([token_entropy(t) for t in top_lps])
    tail    = np.array([token_tail(t)    for t in top_lps])
    H_s     = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    gh      = gaussian_filter1d(H_s,   sigma=SIGMA_GH)
    vel     = np.gradient(H_s)
    w_sg    = SG_WINDOW if n >= SG_WINDOW else (n if n % 2 == 1 else max(n-1, 3))
    accel   = savgol_filter(H_s, w_sg, SG_ORDER, deriv=2, delta=1.0)
    speed_s = gaussian_filter1d(np.sqrt(vel**2 + (accel * T_C)**2), sigma=SIGMA_GH)
    peaks   = find_peaks(H_s, prominence=PROMINENCE)[0]
    return dict(H_s=H_s, gh=gh, vel=vel, speed_s=speed_s, tail=tail,
                loops100=float(len(peaks)/n*100) if n > 0 else 0.0, n=n)

def _rle(binary):
    runs, v, s = [], binary[0], 0
    for i in range(1, len(binary)):
        if binary[i] != v:
            runs.append((v, s, i)); v, s = binary[i], i
    runs.append((v, s, len(binary)))
    return runs

def _merge_short(runs, min_run):
    changed = True
    while changed:
        changed = False; merged = []; i = 0
        while i < len(runs):
            val, s, e = runs[i]
            if (e - s) < min_run and merged:
                pv, ps, pe = merged[-1]; merged[-1] = (pv, ps, e); changed = True
            elif (e - s) < min_run and i + 1 < len(runs):
                nv, ns, ne = runs[i+1]; runs[i+1] = (val, s, ne); changed = True
            else:
                merged.append((val, s, e))
            i += 1
        runs = merged
    return runs

def find_crossings(gh):
    binary = (gh >= THETA).astype(int)
    runs   = _merge_short(_rle(binary), MIN_RUN)
    crossings = []
    for i in range(1, len(runs)):
        pv, ps, pe = runs[i-1]; cv, cs, ce = runs[i]
        tok = cs
        win = gh[max(0, tok-8):min(len(gh), tok+8)]
        crossings.append({
            'type':  'CU' if pv == 0 else 'UC',
            'token': int(tok),
            'frac':  float(tok / len(gh)),
            'sharpness': float(np.abs(np.diff(win)).mean()) if len(win) > 1 else 0.0,
        })
    cf = float((gh < THETA).sum() / len(gh))
    return crossings, cf, runs

def trajectory_signature(gh, crossings):
    initial = 'C' if gh[0] < THETA else 'U'
    return initial + ('·' + '·'.join(c['type'] for c in crossings) if crossings else '')

def parking_events(gh, runs):
    n = len(gh); events = []
    for val, s, e in runs:
        seg  = gh[s:e]; dur = e - s
        slope = float(np.polyfit(np.arange(dur, dtype=float), seg, 1)[0]) if dur >= 2 else 0.0
        events.append({
            'zone': 'U' if val == 1 else 'C',
            'duration': int(dur),
            'mean_gh':  float(seg.mean()),
            'gh_sd':    float(seg.std()),
            'gh_slope': slope,
            'frac_mid': float((s + e) / 2 / n),
        })
    return events

def run_summary(top_lps, finish_reason, model, temperature):
    sig   = compute_signals(top_lps)
    gh    = sig['gh']
    cx, cf, runs = find_crossings(gh)
    tsig  = trajectory_signature(gh, cx)
    parks = parking_events(gh, runs)
    return {
        'model': model, 'temperature': temperature,
        'finish_reason': finish_reason, 'n_tokens': sig['n'],
        'trajectory_signature': tsig,
        'n_crossings': len(cx), 'committed_fraction': float(cf),
        'deepest_gh':  float(gh.min()), 'peak_gh': float(gh.max()),
        'gh_start':    float(gh[0]),    'gh_end':   float(gh[-1]),
        'loops100':    float(sig['loops100']),
        'mean_tail':   float(sig['tail'].mean()),
        'crossings':   cx, 'parking_events': parks,
    }


# ── API harvest — GPT-4o ──────────────────────────────────────────────────────

def call_gpt(api_key, temperature):
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    resp   = client.chat.completions.create(
        model=GPT_MODEL, temperature=float(temperature),
        max_tokens=MAX_TOKENS, logprobs=True, top_logprobs=TOP_LOGPROBS,
        messages=[{'role': 'user', 'content': PROMPT}],
    )
    tokens = resp.choices[0].logprobs.content
    return (
        [t.logprob for t in tokens],
        [[a.logprob for a in t.top_logprobs] for t in tokens],
        resp.choices[0].message.content,
        resp.choices[0].finish_reason,
    )

def harvest_gpt(api_key):
    tag = GPT_MODEL.replace('-', '')
    for temp in TEMPERATURES:
        tstr = f'{temp:.1f}'
        print(f'\n── gpt-4o  T={tstr} ────────────────────────────────────────')
        for i in range(N_RUNS):
            path = RAW / f'gpt4o_T{tstr}_run{i:02d}.json'
            if path.exists():
                print(f'  run {i:02d}: exists'); continue
            print(f'  run {i:02d}: calling...', end=' ', flush=True)
            try:
                lp, top_lps, text, finish = call_gpt(api_key, temp)
                path.write_text(json.dumps({
                    'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'prompt': PROMPT, 'model': GPT_MODEL,
                    'temperature': temp, 'finish_reason': finish,
                    'n_tokens': len(lp), 'logprobs': lp,
                    'top_lps': top_lps, 'text': text,
                }, ensure_ascii=False))
                print(f'ok  {len(lp)}t  {finish}')
                time.sleep(0.4)
            except Exception as e:
                print(f'ERROR: {e}')


# ── API harvest — Flash (Vertex AI) ──────────────────────────────────────────

def call_flash(client, temperature):
    from google.genai import types
    resp = client.models.generate_content(
        model=FLASH_MODEL, contents=PROMPT,
        config=types.GenerateContentConfig(
            max_output_tokens=MAX_TOKENS, temperature=float(temperature),
            response_logprobs=True, logprobs=TOP_LOGPROBS,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    cand = resp.candidates[0]
    lp   = cand.logprobs_result
    if lp is None:
        raise ValueError('logprobs_result is None')
    top_lps = [[c.log_probability for c in tc.candidates] for tc in lp.top_candidates]
    chosen  = [c.log_probability  for c in lp.chosen_candidates]
    return chosen, top_lps, resp.text or '', str(cand.finish_reason)

def harvest_flash():
    from google import genai
    client = genai.Client(vertexai=True, project=GEM_PROJECT, location=GEM_LOCATION)
    for temp in TEMPERATURES:
        tstr = f'{temp:.1f}'
        print(f'\n── flash  T={tstr} ──────────────────────────────────────────')
        for i in range(N_RUNS):
            path = RAW / f'flash_T{tstr}_run{i:02d}.json'
            if path.exists():
                print(f'  run {i:02d}: exists'); continue
            print(f'  run {i:02d}: calling...', end=' ', flush=True)
            for attempt in range(3):
                try:
                    lp, top_lps, text, finish = call_flash(client, temp)
                    path.write_text(json.dumps({
                        'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                        'prompt': PROMPT, 'model': FLASH_MODEL,
                        'temperature': temp, 'finish_reason': finish,
                        'n_tokens': len(lp), 'logprobs': lp,
                        'top_lps': top_lps, 'text': text,
                    }, ensure_ascii=False))
                    print(f'ok  {len(lp)}t  {finish}')
                    time.sleep(0.5)
                    break
                except Exception as e:
                    if attempt < 2:
                        print(f'retry ({e})...', end=' ', flush=True); time.sleep(5)
                    else:
                        print(f'FAILED: {e}')


# ── Analysis ──────────────────────────────────────────────────────────────────

def load_sweep():
    runs = []
    for fpath in sorted(RAW.glob('*.json')):
        try:
            d = json.loads(fpath.read_text())
        except json.JSONDecodeError:
            print(f'  skip malformed: {fpath.name}'); continue
        if 'top_lps' not in d:
            print(f'  skip (no top_lps): {fpath.name}'); continue
        s = run_summary(d['top_lps'], d.get('finish_reason'), d['model'], d['temperature'])
        runs.append(s)
    return runs

def park_stats(runs, zone):
    parks = [pe for r in runs for pe in r['parking_events'] if pe['zone'] == zone]
    if not parks:
        return None
    return {
        'n':          len(parks),
        'dur_mean':   float(np.mean([p['duration'] for p in parks])),
        'gh_mean':    float(np.mean([p['mean_gh']  for p in parks])),
        'gh_sd_mean': float(np.mean([p['gh_sd']    for p in parks])),
        'slope_mean': float(np.mean([abs(p['gh_slope']) for p in parks])),
    }

def analyse():
    runs = load_sweep()
    if not runs:
        print('No sweep data found.'); return

    models = sorted(set(r['model'] for r in runs))
    by_mt  = defaultdict(list)
    for r in runs:
        by_mt[(r['model'], r['temperature'])].append(r)

    print(f'\n{"═"*72}')
    print(f'Prompt: "{PROMPT}"')
    print(f'{"═"*72}')

    results = {}

    for model in models:
        print(f'\n── {model} ───────────────────────────────────────────────────────')
        print(f'  {"T":>4}  {"n":>3}  {"cf":>6}  {"deepest":>8}  '
              f'{"n_x":>4}  {"loops":>6}  {"stop%":>6}')
        print('  ' + '─' * 50)

        model_res = {}
        for temp in TEMPERATURES:
            cell = by_mt.get((model, temp), [])
            if not cell:
                continue
            cf      = np.array([r['committed_fraction'] for r in cell])
            deep    = np.array([r['deepest_gh']         for r in cell])
            nx      = np.array([r['n_crossings']        for r in cell])
            loops   = np.array([r['loops100']           for r in cell])
            stop_pct = np.mean([r['finish_reason'] in ('stop','STOP','FinishReason.STOP')
                                for r in cell])
            print(f'  {temp:>4.1f}  {len(cell):>3}  {cf.mean():>6.3f}  '
                  f'{deep.mean():>8.4f}  {nx.mean():>4.1f}  '
                  f'{loops.mean():>6.2f}  {stop_pct:>6.0%}')
            model_res[temp] = {'cf': float(cf.mean()), 'cf_sd': float(cf.std()),
                               'deepest_gh': float(deep.mean()),
                               'n_crossings': float(nx.mean()),
                               'stop_pct': float(stop_pct)}

        # signature frequency per temperature
        print(f'\n  Signatures by temperature:')
        for temp in TEMPERATURES:
            cell = by_mt.get((model, temp), [])
            if not cell: continue
            sigs = defaultdict(int)
            for r in cell: sigs[r['trajectory_signature']] += 1
            top = sorted(sigs.items(), key=lambda x: -x[1])
            row = '  '.join(f'{s}×{n}' for s, n in top)
            print(f'  T={temp:.1f}: {row}')

        # park/drift profile: C and U parks across temperatures
        print(f'\n  Park/drift by temperature  [gh_sd = intra-park spread, slope = intra-park drift]:')
        print(f'  {"T":>4}  {"zone":>4}  {"n_parks":>7}  {"dur":>6}  '
              f'{"mean_gh":>8}  {"gh_sd":>7}  {"|slope|":>8}')
        print('  ' + '─' * 58)
        for temp in TEMPERATURES:
            cell = by_mt.get((model, temp), [])
            if not cell: continue
            for zone in ['C', 'U']:
                ps = park_stats(cell, zone)
                if ps:
                    print(f'  {temp:>4.1f}  {zone:>4}  {ps["n"]:>7}  '
                          f'{ps["dur_mean"]:>6.1f}  {ps["gh_mean"]:>8.4f}  '
                          f'{ps["gh_sd_mean"]:>7.4f}  {ps["slope_mean"]:>8.5f}')

        results[model] = model_res

    # cross-model comparison at each temperature
    if len(models) > 1:
        print(f'\n{"═"*72}')
        print('Cross-model comparison')
        print(f'{"═"*72}')
        print(f'  {"T":>4}  {"metric":<22}  {"gpt-4o":>10}  {"flash":>10}')
        print('  ' + '─' * 52)
        for temp in TEMPERATURES:
            for metric, label in [('cf', 'committed_fraction'),
                                   ('deepest_gh', 'deepest_gh')]:
                vals = {}
                for m in models:
                    cell = by_mt.get((m, temp), [])
                    if cell:
                        vals[m] = np.mean([r['committed_fraction'] if metric == 'cf'
                                           else r['deepest_gh'] for r in cell])
                gv = vals.get(GPT_MODEL,   float('nan'))
                fv = vals.get(FLASH_MODEL, float('nan'))
                print(f'  {temp:>4.1f}  {label:<22}  {gv:>10.4f}  {fv:>10.4f}')

        # uncommitted park character comparison
        print(f'\n  Uncommitted park character (U parks only):')
        print(f'  {"T":>4}  {"metric":<18}  {"gpt-4o":>10}  {"flash":>10}')
        print('  ' + '─' * 48)
        for temp in TEMPERATURES:
            for metric, label in [('gh_sd_mean', 'gh_sd (spread)'),
                                   ('slope_mean', '|gh_slope| (drift)'),
                                   ('dur_mean',   'duration')]:
                vals = {}
                for m in models:
                    cell = by_mt.get((m, temp), [])
                    ps = park_stats(cell, 'U') if cell else None
                    if ps: vals[m] = ps[metric]
                gv = vals.get(GPT_MODEL,   float('nan'))
                fv = vals.get(FLASH_MODEL, float('nan'))
                print(f'  {temp:>4.1f}  {label:<18}  {gv:>10.5f}  {fv:>10.5f}')

    RES.write_text(json.dumps(results, indent=2, ensure_ascii=False,
                              default=lambda x: x.tolist() if hasattr(x,'tolist') else str(x)))
    print(f'\nResults written: {RES}')


# ── main ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument('--analyse-only',  action='store_true')
parser.add_argument('--harvest-flash', action='store_true',
                    help='Harvest Flash via Vertex AI (user runs this)')
parser.add_argument('--n-runs',  type=int,   default=N_RUNS)
parser.add_argument('--temps',   nargs='+',  type=float, default=TEMPERATURES)
args = parser.parse_args()

N_RUNS      = args.n_runs
TEMPERATURES = args.temps

if not args.analyse_only:
    if args.harvest_flash:
        harvest_flash()
    else:
        api_key = os.environ.get('OPENAI_API_KEY', '').strip()
        if not api_key:
            print('Set OPENAI_API_KEY.'); sys.exit(1)
        harvest_gpt(api_key)

print('\nAnalysis\n')
analyse()
