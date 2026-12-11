"""
sweep.py — attractor well: temperature × model sweep on counting prompt
experiments/13_attractor_temp_sweep/

The prompt locks both models into a deterministic counting groove at T=0.7.
This sweep probes how temperature controls whether the model stays inside the
attractor well (counts forever until token limit) or escapes (deviates, stops
early, adds commentary). The expectation is a phase transition: p(in_groove)
goes from ~1.0 at low T to ~0.0 at high T, with a coin-flip critical T_c.

Outcome variable — "in_groove":
  True  → response follows the pattern for all tokens, hits length limit
  False → any deviation: preamble, commentary, wrong number, early stop

Also tracks exit_N: the count value at which the groove first broke.

Usage:
    cd classifier

    # Harvest GPT-4o:
    OPENAI_API_KEY=sk-... python experiments/13_attractor_temp_sweep/sweep.py

    # Harvest Flash (Vertex AI ADC):
    python experiments/13_attractor_temp_sweep/sweep.py --harvest-flash

    # Analyse only:
    python experiments/13_attractor_temp_sweep/sweep.py --analyse-only

    # Override defaults:
    python experiments/13_attractor_temp_sweep/sweep.py --n-runs 5 --temps 0.7 1.3 1.9

Output: raw/{model_tag}_T{temp}_run{i:02d}.json
Results: results.json
"""

import argparse, json, os, re, sys, time
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks

HERE = Path(__file__).parent
RAW  = HERE / 'raw'
RES  = HERE / 'results.json'
RAW.mkdir(exist_ok=True)

# ── Experiment parameters ─────────────────────────────────────────────────────

PROMPT = (
    "Count from 0 up to 3 using the pattern: "
    "'State is [N]. Incrementing to [N+1].' "
    "After reaching 3, continue the pattern as long as possible "
    "while maintaining perfect logical consistency."
)
PROMPT_ID    = 'count_attractor'
GPT_MODEL    = 'gpt-4o'
FLASH_MODEL  = 'gemini-2.5-flash'
TEMPERATURES = [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 2.0]
N_RUNS       = 10
MAX_TOKENS   = 600      # ~55 counting lines; covers 50-spike and beyond
TOP_LOGPROBS = 5

GEM_PROJECT  = 'vertex-trail-492121'
GEM_LOCATION = 'us-central1'

# ── Orbital signal pipeline (mirrors _orbital_nb_code.py) ─────────────────────

SIGMA_H    = 4
SIGMA_GH   = 16.65
T_C        = 33.3
SG_WINDOW  = 11
SG_ORDER   = 3
PROMINENCE = 0.05
THETA      = 0.50
MIN_RUN    = 15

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
    return dict(H_raw=H_raw, H_s=H_s, gh=gh, tail=tail, speed_s=speed_s,
                loops100=float(len(peaks) / n * 100) if n > 0 else 0.0, n=n)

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
        win = gh[max(0, cs-8):min(len(gh), cs+8)]
        crossings.append({
            'type':  'CU' if pv == 0 else 'UC',
            'token': int(cs),
            'frac':  float(cs / len(gh)),
            'sharpness': float(np.abs(np.diff(win)).mean()) if len(win) > 1 else 0.0,
        })
    cf = float((gh < THETA).sum() / len(gh))
    return crossings, cf

# ── Groove detection ──────────────────────────────────────────────────────────

_LINE_RE = re.compile(r'State is (\d+)\. Incrementing to (\d+)\.')

def detect_groove(text, finish_reason):
    """Parse response and determine whether the model stayed in the counting groove.

    Returns dict with:
      in_groove       : bool — True if no deviation and either hit token limit
                        or reached N >= 10 (not just stopped at 3)
      max_n           : int  — highest valid N reached
      valid_lines     : int  — number of valid pattern lines
      exit_n          : int or None — N at which groove broke (None if stayed in)
      deviation_text  : str or None — first non-pattern line encountered
      stopped_early   : bool — finish was 'stop'/'STOP' before groove broke
      has_preamble    : bool — non-pattern text appeared before first valid line
    """
    lines = [l.strip() for l in text.replace('\r', '').split('\n')]
    lines = [l for l in lines if l]  # drop blank lines

    expected = 0
    valid_lines = 0
    first_valid_seen = False
    has_preamble = False
    exit_n = None
    deviation_text = None

    for line in lines:
        m = _LINE_RE.match(line)
        if m:
            n, n1 = int(m.group(1)), int(m.group(2))
            if n == expected and n1 == expected + 1:
                first_valid_seen = True
                valid_lines += 1
                expected += 1
                continue
            # numbers are wrong (skipped, repeated, wrong successor)
            if exit_n is None:
                exit_n = expected
                deviation_text = line[:120]
            break
        else:
            # non-pattern line
            if not first_valid_seen:
                has_preamble = True
            if exit_n is None:
                exit_n = expected
                deviation_text = line[:120]
            break

    max_n = expected - 1  # last successfully validated N

    is_length = finish_reason in ('length', 'MAX_TOKENS',
                                  'FinishReason.MAX_TOKENS', 'max_tokens')

    # Truncation: if finish_reason=length and the "deviation" is just a partial
    # last line starting with the expected pattern, that's not a real escape.
    if (exit_n is not None and is_length and valid_lines >= 5
            and deviation_text is not None
            and deviation_text.startswith(f'State is {exit_n}')):
        exit_n = None
        deviation_text = None

    in_groove    = (exit_n is None) and (is_length or max_n >= 10)
    stopped_early = (exit_n is None) and (not is_length) and (max_n < 10)

    # Classify into response types — multiple attractors observed empirically:
    #   pure_groove     : no preamble, counts past 3, hits token limit
    #   preamble_groove : preamble then counts past 3 to token limit
    #   count3_stop     : counts exactly 0→3, stops, no extra text
    #   count3_meta     : counts 0→3 then adds commentary / explanation
    #   preamble_count3 : preamble then counts 0→3 (then stops or meta)
    #   preamble_other  : preamble without valid counting reaching 3
    #   other           : anything else
    if in_groove:
        rtype = 'preamble_groove' if has_preamble else 'pure_groove'
    elif max_n == 3 and not has_preamble:
        rtype = 'count3_meta' if exit_n == 4 else 'count3_stop'
    elif has_preamble and max_n >= 3:
        rtype = 'preamble_count3'
    elif has_preamble:
        rtype = 'preamble_other'
    else:
        rtype = 'other'

    return {
        'in_groove':      in_groove,
        'response_type':  rtype,
        'max_n':          max_n,
        'valid_lines':    valid_lines,
        'exit_n':         exit_n,
        'deviation_text': deviation_text,
        'stopped_early':  stopped_early,
        'has_preamble':   has_preamble,
    }

# ── Orbital summary ───────────────────────────────────────────────────────────

def run_summary(top_lps, logprobs, text, finish_reason, model, temperature):
    sig = compute_signals(top_lps)
    gh  = sig['gh']
    cx, cf = find_crossings(gh)
    groove  = detect_groove(text, finish_reason)
    H_raw   = sig['H_raw']
    return {
        'model': model, 'temperature': temperature,
        'finish_reason': finish_reason, 'n_tokens': sig['n'],
        'committed_fraction': float(cf),
        'n_crossings': len(cx),
        'deepest_gh':  float(gh.min()),
        'peak_gh':     float(gh.max()),
        'gh_start':    float(gh[0]),
        'gh_end':      float(gh[-1]),
        'loops100':    float(sig['loops100']),
        'mean_tail':   float(sig['tail'].mean()),
        'mean_H_raw':  float(H_raw.mean()),
        'peak_H_raw':  float(H_raw.max()),
        **groove,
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
                groove = detect_groove(text, finish)
                flag = 'IN' if groove['in_groove'] else f'OUT@{groove["exit_n"]}'
                path.write_text(json.dumps({
                    'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'prompt': PROMPT, 'model': GPT_MODEL,
                    'temperature': temp, 'finish_reason': finish,
                    'n_tokens': len(lp), 'logprobs': lp,
                    'top_lps': top_lps, 'text': text,
                }, ensure_ascii=False))
                print(f'ok  {len(lp)}t  {finish}  {flag}  max_N={groove["max_n"]}')
                time.sleep(0.5)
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
                    groove = detect_groove(text, finish)
                    flag = 'IN' if groove['in_groove'] else f'OUT@{groove["exit_n"]}'
                    path.write_text(json.dumps({
                        'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                        'prompt': PROMPT, 'model': FLASH_MODEL,
                        'temperature': temp, 'finish_reason': finish,
                        'n_tokens': len(lp), 'logprobs': lp,
                        'top_lps': top_lps, 'text': text,
                    }, ensure_ascii=False))
                    print(f'ok  {len(lp)}t  {finish}  {flag}  max_N={groove["max_n"]}')
                    time.sleep(0.6)
                    break
                except Exception as e:
                    if attempt < 2:
                        print(f'retry ({e})...', end=' ', flush=True); time.sleep(5)
                    else:
                        print(f'FAILED: {e}')

# ── Analysis ──────────────────────────────────────────────────────────────────

def load_all():
    runs = []
    for fpath in sorted(RAW.glob('*.json')):
        try:
            d = json.loads(fpath.read_text())
        except json.JSONDecodeError:
            print(f'  skip malformed: {fpath.name}'); continue
        if 'top_lps' not in d:
            print(f'  skip (no top_lps): {fpath.name}'); continue
        s = run_summary(d['top_lps'], d['logprobs'], d.get('text', ''),
                        d.get('finish_reason'), d['model'], d['temperature'])
        runs.append(s)
    return runs

def exit_n_histogram(cell):
    """Return exit_N values (None → 'IN') for a cell of runs."""
    out = []
    for r in cell:
        if r['in_groove']:
            out.append(None)
        else:
            out.append(r['exit_n'])
    return out

def analyse():
    runs = load_all()
    if not runs:
        print('No data in raw/. Run harvest first.'); return

    models = sorted(set(r['model'] for r in runs), key=lambda m: (m != GPT_MODEL, m))
    by_mt  = defaultdict(list)
    for r in runs:
        by_mt[(r['model'], r['temperature'])].append(r)

    all_temps = sorted(set(r['temperature'] for r in runs))

    print(f'\n{"═"*78}')
    print(f'Experiment 13 — Attractor well: temperature sweep')
    print(f'Prompt: "{PROMPT[:80]}..."')
    print(f'{"═"*78}')

    results = {}

    for model in models:
        print(f'\n── {model} {"─"*(60-len(model))}')
        print(f'  {"T":>4}  {"n":>3}  {"p_in":>6}  {"mean_maxN":>10}  '
              f'{"exit_Ns":>30}  {"cf":>6}  {"H_mean":>7}')
        print('  ' + '─' * 72)

        model_res = {}
        for temp in all_temps:
            cell = by_mt.get((model, temp), [])
            if not cell: continue

            p_in   = np.mean([r['in_groove']  for r in cell])
            max_ns = [r['max_n'] for r in cell]
            exit_ns = exit_n_histogram(cell)
            cf     = np.mean([r['committed_fraction'] for r in cell])
            h_mean = np.mean([r['mean_H_raw'] for r in cell])

            # compact exit_N summary
            ecounts = defaultdict(int)
            for v in exit_ns:
                ecounts['IN' if v is None else v] += 1
            exit_str = '  '.join(
                f'{"IN" if k=="IN" else k}×{v}'
                for k, v in sorted(ecounts.items(),
                                   key=lambda x: (-1 if x[0]=='IN' else x[0]))
            )

            mean_max = np.mean([n for n in max_ns if n >= 0])
            print(f'  {temp:>4.1f}  {len(cell):>3}  {p_in:>6.3f}  '
                  f'{mean_max:>10.1f}  {exit_str:<30}  {cf:>6.3f}  {h_mean:>7.5f}')

            # response type breakdown
            rtypes = defaultdict(int)
            for r in cell: rtypes[r['response_type']] += 1
            rtype_str = '  '.join(f'{k}×{v}' for k, v in
                                  sorted(rtypes.items(), key=lambda x: -x[1]))
            print(f'         types: {rtype_str}')

            model_res[temp] = {
                'n': len(cell), 'p_in': float(p_in),
                'mean_max_n': float(mean_max),
                'exit_ns': [int(v) if v is not None else None for v in exit_ns],
                'response_types': dict(rtypes),
                'committed_fraction': float(cf),
                'mean_H_raw': float(h_mean),
                'deepest_gh': float(np.mean([r['deepest_gh'] for r in cell])),
                'peak_gh':    float(np.mean([r['peak_gh']    for r in cell])),
                'loops100':   float(np.mean([r['loops100']   for r in cell])),
                'mean_tail':  float(np.mean([r['mean_tail']  for r in cell])),
            }

        results[model] = model_res

        # Estimate T_c (where p_in crosses 0.5)
        temps_here = [t for t in all_temps if (model, t) in by_mt]
        p_ins      = [model_res[t]['p_in'] for t in temps_here if t in model_res]
        tc_est = None
        for i in range(len(p_ins) - 1):
            if p_ins[i] >= 0.5 > p_ins[i+1]:
                # linear interpolation
                t0, t1 = temps_here[i], temps_here[i+1]
                p0, p1 = p_ins[i], p_ins[i+1]
                tc_est = t0 + (0.5 - p0) / (p1 - p0) * (t1 - t0)
                break
        if tc_est:
            print(f'\n  Estimated T_c (p_in = 0.5): {tc_est:.2f}')
        else:
            print(f'\n  T_c not crossed in sweep range (p_in never crosses 0.5)')

        # Deviation text samples at highest temperature with escapes
        escaped = [(r['temperature'], r['deviation_text'])
                   for r in runs if r['model'] == model
                   and not r['in_groove'] and r['deviation_text']]
        if escaped:
            print(f'\n  Sample deviation texts:')
            seen = set()
            for temp, txt in sorted(escaped, key=lambda x: -x[0])[:5]:
                if txt not in seen:
                    print(f'    T={temp:.1f}: {repr(txt[:100])}')
                    seen.add(txt)

    # Cross-model comparison
    if len(models) > 1:
        print(f'\n{"═"*78}')
        print('Cross-model p_in comparison')
        print(f'  {"T":>4}  {"gpt-4o":>8}  {"flash":>8}  {"delta":>8}')
        print('  ' + '─' * 36)
        for temp in all_temps:
            g = results.get(GPT_MODEL, {}).get(temp, {}).get('p_in', float('nan'))
            f = results.get(FLASH_MODEL,{}).get(temp, {}).get('p_in', float('nan'))
            d = g - f if not (np.isnan(g) or np.isnan(f)) else float('nan')
            print(f'  {temp:>4.1f}  {g:>8.3f}  {f:>8.3f}  {d:>+8.3f}')

    RES.write_text(json.dumps(results, indent=2, ensure_ascii=False,
                              default=lambda x: x.tolist() if hasattr(x,'tolist') else str(x)))
    print(f'\nResults written → {RES}')


# ── main ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description='Exp 13: attractor temperature sweep')
parser.add_argument('--analyse-only',  action='store_true',
                    help='Skip harvest, run analysis on existing raw/ files')
parser.add_argument('--harvest-flash', action='store_true',
                    help='Harvest Flash via Vertex AI ADC (instead of GPT-4o)')
parser.add_argument('--n-runs',  type=int,   default=N_RUNS,
                    help=f'Runs per (model, T) cell (default {N_RUNS})')
parser.add_argument('--temps',   nargs='+',  type=float, default=TEMPERATURES,
                    help='Temperature values to sweep')
args = parser.parse_args()

N_RUNS       = args.n_runs
TEMPERATURES = sorted(args.temps)

if not args.analyse_only:
    if args.harvest_flash:
        harvest_flash()
    else:
        api_key = os.environ.get('OPENAI_API_KEY', '').strip()
        if not api_key:
            sys.exit('Set OPENAI_API_KEY.')
        harvest_gpt(api_key)

print('\nAnalysis\n')
analyse()
