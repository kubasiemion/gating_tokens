"""
run.py — prompt stability: trajectory pattern reproducibility
experiments/11_prompt_stability/

Calls the API N times per prompt, extracts trajectory signatures (park/drift
sequences), and reports pattern frequency and positional variance.

Usage:
    cd classifier
    OPENAI_API_KEY=sk-... python experiments/11_prompt_stability/run.py
    GEMINI_API_KEY=... python experiments/11_prompt_stability/run.py --model flash

    # analyse only (no API calls):
    python experiments/11_prompt_stability/run.py --analyse-only
    python experiments/11_prompt_stability/run.py --analyse-only --compare-models
"""

import argparse, json, os, sys, time
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks

HERE  = Path(__file__).parent
RAW   = HERE / 'raw'
RES   = HERE / 'results.json'
RAW.mkdir(exist_ok=True)

# ── Constants (exp 08-10) ─────────────────────────────────────────────────────
SIGMA_H    = 4
SIGMA_GH   = 16.65
T_C        = 33.3
SG_WINDOW  = 11
SG_ORDER   = 3
PROMINENCE = 0.05
THETA      = 0.50
MIN_RUN    = 15

N_RUNS     = 12
TEMPERATURE = 0.7
MODEL       = 'gpt-4o'
MAX_TOKENS  = 500
TOP_LOGPROBS = 5

PROMPTS = {
    'euler':    'Demonstrate that the Euler index of a donut is different from the one of a ball',
    'torus':    'Compare the geometrical and topological properties of a torus and a sphere',
    'automaton':'Can a set of forbidden words in Solid Dynamics approximate an automaton?',
}

# ── Signal computation (mirrors _orbital_nb_code.py) ─────────────────────────

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def token_tail(top_k):
    lps = np.array(top_k, dtype=float)
    return float(max(0.0, 1.0 - np.exp(lps).sum()))

def compute_signals(top_lps):
    n      = len(top_lps)
    H_raw  = np.array([token_entropy(t) for t in top_lps])
    tail   = np.array([token_tail(t)    for t in top_lps])
    H_s    = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    gh     = gaussian_filter1d(H_s,   sigma=SIGMA_GH)
    vel    = np.gradient(H_s)
    w_sg   = SG_WINDOW if n >= SG_WINDOW else (n if n % 2 == 1 else max(n-1, 3))
    accel  = savgol_filter(H_s, w_sg, SG_ORDER, deriv=2, delta=1.0)
    speed  = np.sqrt(vel**2 + (accel * T_C)**2)
    speed_s = gaussian_filter1d(speed, sigma=SIGMA_GH)
    peaks   = find_peaks(H_s, prominence=PROMINENCE)[0]
    loops100 = float(len(peaks) / n * 100) if n > 0 else 0.0
    return dict(H_raw=H_raw, H_s=H_s, gh=gh, vel=vel,
                speed_s=speed_s, tail=tail, loops100=loops100, n=n)

# ── Crossing / signature ──────────────────────────────────────────────────────

def _rle(binary):
    runs, cur_val, cur_start = [], binary[0], 0
    for i in range(1, len(binary)):
        if binary[i] != cur_val:
            runs.append((cur_val, cur_start, i)); cur_val, cur_start = binary[i], i
    runs.append((cur_val, cur_start, len(binary)))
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
            'pre_mean_gh':  float(gh[ps:pe].mean()),
            'post_mean_gh': float(gh[cs:ce].mean()),
            'pre_duration':  int(pe - ps),
            'post_duration': int(ce - cs),
            'sharpness': float(np.abs(np.diff(win)).mean()) if len(win) > 1 else 0.0,
        })
    committed_fraction = float((gh < THETA).sum() / len(gh))
    return crossings, committed_fraction, runs

def trajectory_signature(gh, crossings):
    """
    Abstract trajectory as: initial_zone + crossing_type_sequence.
    e.g. 'C·CU·UC·CU'  (starts committed, three crossings)
    """
    initial = 'C' if gh[0] < THETA else 'U'
    if crossings:
        sig = initial + '·' + '·'.join(c['type'] for c in crossings)
    else:
        sig = initial
    return sig

def parking_events(gh, crossings, runs):
    """
    Decompose trajectory into parking events (one per sustained run).
    gh_sd and gh_slope measure intra-park drift: low = parked, high = drifting.
    """
    events = []
    n = len(gh)
    for val, s, e in runs:
        zone = 'U' if val == 1 else 'C'
        seg  = gh[s:e]
        dur  = e - s
        if dur >= 2:
            xs    = np.arange(dur, dtype=float)
            slope = float(np.polyfit(xs, seg, 1)[0])
        else:
            slope = 0.0
        events.append({
            'zone':      zone,
            'start':     int(s),
            'end':       int(e),
            'duration':  int(dur),
            'mean_gh':   float(seg.mean()),
            'gh_sd':     float(seg.std()),    # intra-park spread
            'gh_slope':  slope,               # intra-park drift direction
            'min_gh':    float(seg.min()),
            'max_gh':    float(seg.max()),
            'frac_mid':  float((s + e) / 2 / n),
        })
    return events

# ── Orbital summary per run ───────────────────────────────────────────────────

def run_summary(top_lps, text, finish_reason, prompt_id, run_idx, temperature):
    sig_d   = compute_signals(top_lps)
    gh      = sig_d['gh']
    n       = sig_d['n']
    crossings, cf, runs = find_crossings(gh)
    tsig    = trajectory_signature(gh, crossings)
    parks   = parking_events(gh, crossings, runs)
    n_cu    = sum(1 for c in crossings if c['type'] == 'CU')
    n_uc    = sum(1 for c in crossings if c['type'] == 'UC')
    return {
        'prompt_id':          prompt_id,
        'run_idx':            run_idx,
        'temperature':        temperature,
        'model':              MODEL,
        'finish_reason':      finish_reason,
        'n_tokens':           n,
        'trajectory_signature': tsig,
        'n_crossings':        len(crossings),
        'n_CU':               n_cu,
        'n_UC':               n_uc,
        'committed_fraction': float(cf),
        'deepest_gh':         float(gh.min()),
        'peak_gh':            float(gh.max()),
        'gh_start':           float(gh[0]),
        'gh_end':             float(gh[-1]),
        'loops100':           float(sig_d['loops100']),
        'mean_tail':          float(sig_d['tail'].mean()),
        'mean_speed':         float(sig_d['speed_s'].mean()),
        'crossings':          crossings,
        'parking_events':     parks,
    }

# ── API harvest ───────────────────────────────────────────────────────────────

def call_api(api_key, prompt, temperature):
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    resp   = client.chat.completions.create(
        model=MODEL, temperature=float(temperature),
        max_tokens=MAX_TOKENS, logprobs=True, top_logprobs=TOP_LOGPROBS,
        messages=[{'role': 'user', 'content': prompt}],
    )
    tokens = resp.choices[0].logprobs.content
    return (
        [t.logprob for t in tokens],
        [[a.logprob for a in t.top_logprobs] for t in tokens],
        resp.choices[0].message.content,
        resp.choices[0].finish_reason,
    )

def harvest(api_key, n_runs=N_RUNS, temperature=TEMPERATURE):
    total = len(PROMPTS) * n_runs
    done  = 0
    for pid, prompt in PROMPTS.items():
        print(f'\n── Prompt: {pid} ─────────────────────────────────────────────')
        print(f'   "{prompt}"')
        for i in range(n_runs):
            raw_path = RAW / f'{pid}_run{i:02d}.json'
            if raw_path.exists():
                print(f'  run {i:02d}: already exists, skipping')
                done += 1; continue
            print(f'  run {i:02d}: calling API...', end=' ', flush=True)
            try:
                logprobs, top_lps, text, finish = call_api(api_key, prompt, temperature)
                record = {
                    'ts':           datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'prompt_id':    pid,
                    'prompt':       prompt,
                    'run_idx':      i,
                    'temperature':  temperature,
                    'model':        MODEL,
                    'finish_reason': finish,
                    'n_tokens':     len(logprobs),
                    'logprobs':     logprobs,
                    'top_lps':      top_lps,
                    'text':         text,
                }
                raw_path.write_text(json.dumps(record, ensure_ascii=False))
                print(f'ok  {len(logprobs)} tokens  finish={finish}')
                done += 1
                time.sleep(0.4)
            except Exception as e:
                print(f'ERROR: {e}')
        print(f'  ({done}/{total} total)')

# ── Analysis ──────────────────────────────────────────────────────────────────

def load_raw_dir(raw_dir, model_tag):
    """Load all runs from a raw directory, tagging each with model_tag."""
    runs = []
    for fpath in sorted(raw_dir.glob('*.json')):
        try:
            d = json.loads(fpath.read_text())
        except json.JSONDecodeError:
            print(f'  skip malformed: {fpath.name}'); continue
        if 'top_lps' not in d:
            print(f'  skip (no top_lps): {fpath.name}'); continue
        s = run_summary(d['top_lps'], d.get('text', ''),
                        d.get('finish_reason'), d['prompt_id'],
                        d.get('run_idx', 0), d.get('temperature', TEMPERATURE))
        s['model'] = model_tag
        runs.append(s)
    return runs


def park_drift_table(runs, zone_filter, label):
    """
    For all parking events of a given zone across runs, report
    mean_gh, gh_sd (spread within park), |gh_slope| (intra-park drift).
    gh_sd and gh_slope are the key Flash-vs-GPT4o discriminators.
    """
    segs = []
    for r in runs:
        for pe in r['parking_events']:
            if pe['zone'] == zone_filter:
                segs.append(pe)
    if not segs:
        return
    dur   = np.array([p['duration']  for p in segs])
    mgh   = np.array([p['mean_gh']   for p in segs])
    sd    = np.array([p['gh_sd']     for p in segs])
    slope = np.array([abs(p['gh_slope']) for p in segs])
    print(f'  {label}  (n_parks={len(segs)}):')
    print(f'    duration    mean={dur.mean():.1f}  SD={dur.std():.1f}  '
          f'p25={np.percentile(dur,25):.0f}  p75={np.percentile(dur,75):.0f}')
    print(f'    mean_gh     mean={mgh.mean():.4f}  SD={mgh.std():.4f}')
    print(f'    gh_sd       mean={sd.mean():.4f}  SD={sd.std():.4f}   ← intra-park spread')
    print(f'    |gh_slope|  mean={slope.mean():.5f}  SD={slope.std():.5f}  ← intra-park drift')


def analyse():
    runs_all = []
    for raw_dir, tag in [(RAW, 'gpt-4o'), (HERE / 'raw_flash', 'flash')]:
        if raw_dir.exists():
            batch = load_raw_dir(raw_dir, tag)
            print(f'Loaded {len(batch)} runs from {raw_dir.name}/ (model={tag})')
            runs_all.extend(batch)

    if not runs_all:
        print('No raw files found. Run harvest first.')
        return {}

    # group by (prompt_id, model)
    by_pm = defaultdict(list)
    for r in runs_all:
        by_pm[(r['prompt_id'], r['model'])].append(r)

    results = {}

    for pid in sorted(PROMPTS.keys()):
        print(f'\n════════════════════════════════════════════════════════════════')
        print(f'Prompt: {pid}')
        print(f'  "{PROMPTS.get(pid, "?")}"')
        print('════════════════════════════════════════════════════════════════')

        models_present = [m for (p, m) in by_pm if p == pid]
        results[pid] = {}

        for model_tag in sorted(models_present):
            runs = by_pm[(pid, model_tag)]
            print(f'\n  ── model={model_tag}  (n={len(runs)}) ───────────────────────────')

            # ── trajectory signature frequency ────────────────────────────────
            sig_groups = defaultdict(list)
            for r in runs:
                sig_groups[r['trajectory_signature']].append(r)

            print(f'\n  Trajectory signatures:')
            print(f'  {"signature":<24}  {"n":>3}  {"frac":>6}  {"cf_mean":>8}  {"cf_sd":>7}')
            print('  ' + '-' * 58)
            sig_rows = []
            for sig, sg in sorted(sig_groups.items(), key=lambda x: -len(x[1])):
                cfs = np.array([r['committed_fraction'] for r in sg])
                sig_rows.append({
                    'signature': sig, 'n': len(sg), 'fraction': len(sg)/len(runs),
                    'cf_mean': float(cfs.mean()), 'cf_sd': float(cfs.std()),
                })
                print(f'  {sig:<24}  {len(sg):>3}  {len(sg)/len(runs):>6.1%}  '
                      f'{cfs.mean():>8.3f}  {cfs.std():>7.3f}')

            # ── scalar summary ────────────────────────────────────────────────
            print(f'\n  Scalars:')
            for key, label in [
                ('committed_fraction', 'committed_fraction'),
                ('deepest_gh',         'deepest_gh'),
                ('loops100',           'carrier loops/100t'),
                ('mean_tail',          'mean_tail'),
            ]:
                vals = np.array([r[key] for r in runs])
                print(f'  {label:<24}  mean={vals.mean():.4f}  SD={vals.std():.4f}')

            # ── park/drift characterisation ───────────────────────────────────
            # KEY COMPARISON: are uncommitted parks stable (low gh_sd) or drifting?
            print(f'\n  Park/drift characterisation:')
            park_drift_table(runs, 'C', 'Committed  parks  (C)')
            park_drift_table(runs, 'U', 'Uncommitted parks (U)')

            results[pid][model_tag] = {
                'n_runs': len(runs),
                'signatures': sig_rows,
                'scalar_stats': {
                    key: {'mean': float(np.mean([r[key] for r in runs])),
                          'sd':   float(np.std( [r[key] for r in runs]))}
                    for key in ['committed_fraction', 'deepest_gh',
                                'loops100', 'mean_tail']
                },
            }

        # ── cross-model comparison for this prompt ────────────────────────────
        if len(models_present) > 1:
            print(f'\n  ── Cross-model summary for {pid} ─────────────────────────────')
            print(f'  {"metric":<30}  {"gpt-4o":>10}  {"flash":>10}')
            print('  ' + '-' * 55)
            for key, label in [
                ('committed_fraction', 'committed_fraction'),
                ('deepest_gh',         'deepest_gh (min committed)'),
                ('loops100',           'carrier loops/100t'),
                ('mean_tail',          'mean_tail'),
            ]:
                vals = {}
                for m in ['gpt-4o', 'flash']:
                    r_list = by_pm.get((pid, m), [])
                    vals[m] = np.mean([r[key] for r in r_list]) if r_list else float('nan')
                print(f'  {label:<30}  {vals.get("gpt-4o", float("nan")):>10.4f}  '
                      f'{vals.get("flash", float("nan")):>10.4f}')

            # uncommitted park drift: the key conjecture
            print(f'\n  Uncommitted park intra-drift comparison:')
            print(f'  {"metric":<20}  {"gpt-4o":>10}  {"flash":>10}')
            print('  ' + '-' * 45)
            for m in ['gpt-4o', 'flash']:
                r_list = by_pm.get((pid, m), [])
                u_parks = [pe for r in r_list for pe in r['parking_events'] if pe['zone'] == 'U']
                if u_parks:
                    results[pid].setdefault('uncommitted_parks', {})[m] = {
                        'gh_sd_mean':    float(np.mean([p['gh_sd']           for p in u_parks])),
                        'gh_slope_mean': float(np.mean([abs(p['gh_slope'])   for p in u_parks])),
                        'duration_mean': float(np.mean([p['duration']        for p in u_parks])),
                    }
            for metric, label in [('gh_sd_mean', 'gh_sd (spread)'),
                                   ('gh_slope_mean', '|gh_slope| (drift)'),
                                   ('duration_mean', 'duration (tokens)')]:
                gv = results[pid].get('uncommitted_parks', {}).get('gpt-4o', {}).get(metric, float('nan'))
                fv = results[pid].get('uncommitted_parks', {}).get('flash',  {}).get(metric, float('nan'))
                print(f'  {label:<20}  {gv:>10.5f}  {fv:>10.5f}')

    RES.write_text(json.dumps(results, indent=2, ensure_ascii=False,
                              default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    print(f'\nResults written: {RES}')
    return results


# ── main ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument('--analyse-only', action='store_true',
                    help='Skip API calls; analyse existing raw/ files only')
parser.add_argument('--n-runs',    type=int, default=N_RUNS)
parser.add_argument('--temp',      type=float, default=TEMPERATURE)
parser.add_argument('--prompt-ids', nargs='+', default=list(PROMPTS.keys()),
                    help='Subset of prompt ids to run (default: all)')
args = parser.parse_args()

# filter PROMPTS to requested subset
if args.prompt_ids != list(PROMPTS.keys()):
    PROMPTS = {k: v for k, v in PROMPTS.items() if k in args.prompt_ids}

if not args.analyse_only:
    api_key = os.environ.get('OPENAI_API_KEY', '').strip()
    if not api_key:
        print('Set OPENAI_API_KEY environment variable.')
        sys.exit(1)
    harvest(api_key, n_runs=args.n_runs, temperature=args.temp)

print('\n\nAnalysis\n')
analyse()
