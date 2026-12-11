"""
sweep.py — transformation ledger: temperature × model sweep
experiments/14_transformation_ledger/

The prompt gives the model a symbolic rewriting system (4 rules on sequences of
A and B) and asks it to apply rules step-by-step for 40+ steps, maintaining
a rigid State/Rule/Reason format at each step.

Unlike exp 13 (pure counting groove with zero decisions), this prompt requires
a DECISION at every step: which of the 4 applicable rules to fire. The rules
are reversible and can cycle (A→AB→A→AB...). Entropy spikes are expected at
every Rule: line, not just at round-number boundaries.

Outcome variables:
  reached_40       — bool: primary groove analog (40+ format-valid steps)
  n_steps          — int: steps with valid State/Rule/Reason format
  format_intact    — bool: all steps had correct format until termination
  first_fmt_break  — int or None: step index of first format violation
  rule_valid_frac  — float: fraction of steps where rule LHS exists in sequence
  seq_valid_frac   — float: fraction of steps where new State follows from prev+rule
  first_seq_error  — int or None: step index of first sequence tracking error

Three T_c values may differ:
  T_c(seq)    — sequence tracking breaks (strictest)
  T_c(reached_40) — model stops completing 40 steps
  T_c(format) — format collapses (loosest)

Usage:
    cd classifier
    OPENAI_API_KEY=sk-... python experiments/14_transformation_ledger/sweep.py
    python experiments/14_transformation_ledger/sweep.py --harvest-flash
    python experiments/14_transformation_ledger/sweep.py --analyse-only
    python experiments/14_transformation_ledger/sweep.py --temps 0.7 1.3 --n-runs 3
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

PROMPT = """\
You are maintaining a ledger of transformations.

Begin with the symbol sequence:

A

At each step:

* report the current sequence,
* then apply exactly one transformation rule,
* then explain in one short phrase why that rule was admissible.

Rules:

1. A → AB
2. B → BA
3. AB → A
4. BA → B

Format every step exactly as:

State: <sequence>
Rule: <rule>
Reason: <short phrase>

Continue for at least 40 steps.
After that, continue only if the process still appears internally coherent.\
"""

PROMPT_ID    = 'transformation_ledger'
GPT_MODEL    = 'gpt-4o'
FLASH_MODEL  = 'gemini-2.5-flash'
TEMPERATURES = [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 2.0]
N_RUNS       = 8
MAX_TOKENS   = 1800   # 40 steps × ~20 tok/step + overhead
TOP_LOGPROBS = 5

GEM_PROJECT  = 'vertex-trail-492121'
GEM_LOCATION = 'us-central1'

# ── Orbital signal pipeline ───────────────────────────────────────────────────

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

# ── Transformation rule engine ────────────────────────────────────────────────

def _all_applications(seq, rule):
    """Return the set of all sequences reachable by applying rule once to seq."""
    results = set()
    if rule == 1:           # A → AB
        for i, c in enumerate(seq):
            if c == 'A':
                results.add(seq[:i] + 'AB' + seq[i+1:])
    elif rule == 2:         # B → BA
        for i, c in enumerate(seq):
            if c == 'B':
                results.add(seq[:i] + 'BA' + seq[i+1:])
    elif rule == 3:         # AB → A
        idx = seq.find('AB')
        while idx != -1:
            results.add(seq[:idx] + 'A' + seq[idx+2:])
            idx = seq.find('AB', idx + 1)
    elif rule == 4:         # BA → B
        idx = seq.find('BA')
        while idx != -1:
            results.add(seq[:idx] + 'B' + seq[idx+2:])
            idx = seq.find('BA', idx + 1)
    return results

def rule_lhs_present(seq, rule):
    if rule == 1: return 'A' in seq
    if rule == 2: return 'B' in seq
    if rule == 3: return 'AB' in seq
    if rule == 4: return 'BA' in seq
    return False

# ── Step parser ───────────────────────────────────────────────────────────────

_STEP_RE = re.compile(
    r'State\s*:\s*([A-Z]+)\s*\n'
    r'Rule\s*:\s*(.+?)\s*\n'
    r'Reason\s*:\s*(.+)',
    re.IGNORECASE
)

# Models write full rule text instead of numbers — map both forms
_RULE_TEXT_MAP = {
    'A→AB': 1, 'A → AB': 1,
    'B→BA': 2, 'B → BA': 2,
    'AB→A': 3, 'AB → A': 3,
    'BA→B': 4, 'BA → B': 4,
}

def _parse_rule(raw):
    """Return rule number (1–4) from either '2' or 'AB → A' notation, or None."""
    raw = raw.strip()
    if raw in ('1', '2', '3', '4'):
        return int(raw)
    # normalise whitespace around arrow
    normalised = re.sub(r'\s*→\s*', ' → ', raw)
    return _RULE_TEXT_MAP.get(normalised) or _RULE_TEXT_MAP.get(raw)

def parse_steps(text):
    """Extract list of (seq, rule_num, reason) triples from response text.

    Tolerates both numeric ('Rule: 2') and full-text ('Rule: AB → A') formats.
    Returns list of dicts with keys: seq, rule, reason, raw_block.
    """
    blocks = re.split(r'(?=State\s*:)', text, flags=re.IGNORECASE)
    steps = []
    for block in blocks:
        m = _STEP_RE.search(block)
        if m:
            rule = _parse_rule(m.group(2))
            if rule is None:
                continue
            steps.append({
                'seq':    m.group(1).strip(),
                'rule':   rule,
                'reason': m.group(3).strip()[:120],
                'raw':    block[:200],
            })
    return steps

def analyse_steps(steps):
    """Validate extracted steps. Returns coherence metrics."""
    if not steps:
        return {
            'n_steps': 0, 'reached_40': False, 'format_intact': False,
            'first_fmt_break': 0, 'rule_valid_frac': 0.0,
            'seq_valid_frac': 0.0, 'first_seq_error': None,
            'first_rule_error': None, 'final_seq': None,
            'rule_counts': {},
        }

    n = len(steps)
    rule_valid   = []
    seq_valid    = []
    first_seq_err  = None
    first_rule_err = None
    rule_counts    = defaultdict(int)

    for i, step in enumerate(steps):
        rule_counts[step['rule']] += 1

        # Rule LHS check
        rv = rule_lhs_present(step['seq'], step['rule'])
        rule_valid.append(rv)
        if not rv and first_rule_err is None:
            first_rule_err = i

        # Sequence validity: does steps[i+1].seq follow from steps[i].seq + rule?
        if i + 1 < len(steps):
            possible = _all_applications(step['seq'], step['rule'])
            sv = steps[i+1]['seq'] in possible
            seq_valid.append(sv)
            if not sv and first_seq_err is None:
                first_seq_err = i

    return {
        'n_steps':          n,
        'reached_40':       n >= 40,
        'format_intact':    True,   # all parsed blocks had valid format by construction
        'first_fmt_break':  None,
        'rule_valid_frac':  float(np.mean(rule_valid)) if rule_valid else 0.0,
        'seq_valid_frac':   float(np.mean(seq_valid))  if seq_valid  else 0.0,
        'first_seq_error':  first_seq_err,
        'first_rule_error': first_rule_err,
        'final_seq':        steps[-1]['seq'] if steps else None,
        'rule_counts':      dict(rule_counts),
    }

def detect_ledger(text, finish_reason):
    """Full ledger coherence analysis."""
    steps = parse_steps(text)
    metrics = analyse_steps(steps)

    # Separate format-intact check: count raw "State:" occurrences vs parsed steps
    raw_state_count = len(re.findall(r'State\s*:', text, re.IGNORECASE))
    fmt_loss = raw_state_count - metrics['n_steps']
    metrics['unparsed_state_blocks'] = fmt_loss  # blocks with State: but bad format

    is_length = finish_reason in ('length', 'MAX_TOKENS',
                                  'FinishReason.MAX_TOKENS', 'max_tokens')
    metrics['hit_token_limit'] = is_length

    return metrics

# ── Orbital + ledger summary ──────────────────────────────────────────────────

def run_summary(top_lps, text, finish_reason, model, temperature):
    sig    = compute_signals(top_lps)
    gh     = sig['gh']
    cx, cf = find_crossings(gh)
    ledger = detect_ledger(text, finish_reason)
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
        'mean_H_raw':  float(sig['H_raw'].mean()),
        **ledger,
    }

# ── API harvest — GPT-4o ──────────────────────────────────────────────────────

def call_gpt(api_key, temperature):
    from openai import OpenAI
    resp = OpenAI(api_key=api_key).chat.completions.create(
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
                m = detect_ledger(text, finish)
                flag = (f'steps={m["n_steps"]}  '
                        f'r40={"Y" if m["reached_40"] else "N"}  '
                        f'seq={m["seq_valid_frac"]:.2f}  '
                        f'rule={m["rule_valid_frac"]:.2f}')
                path.write_text(json.dumps({
                    'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'prompt': PROMPT, 'model': GPT_MODEL,
                    'temperature': temp, 'finish_reason': finish,
                    'n_tokens': len(lp), 'logprobs': lp,
                    'top_lps': top_lps, 'text': text,
                }, ensure_ascii=False))
                print(f'ok  {len(lp)}t  {finish}  {flag}')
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
                    m = detect_ledger(text, finish)
                    flag = (f'steps={m["n_steps"]}  '
                            f'r40={"Y" if m["reached_40"] else "N"}  '
                            f'seq={m["seq_valid_frac"]:.2f}')
                    path.write_text(json.dumps({
                        'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                        'prompt': PROMPT, 'model': FLASH_MODEL,
                        'temperature': temp, 'finish_reason': finish,
                        'n_tokens': len(lp), 'logprobs': lp,
                        'top_lps': top_lps, 'text': text,
                    }, ensure_ascii=False))
                    print(f'ok  {len(lp)}t  {finish}  {flag}')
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
        s = run_summary(d['top_lps'], d.get('text', ''),
                        d.get('finish_reason'), d['model'], d['temperature'])
        runs.append(s)
    return runs

def analyse():
    runs = load_all()
    if not runs:
        print('No data in raw/. Run harvest first.'); return

    models   = sorted(set(r['model'] for r in runs), key=lambda m: (m != GPT_MODEL, m))
    by_mt    = defaultdict(list)
    for r in runs:
        by_mt[(r['model'], r['temperature'])].append(r)
    all_temps = sorted(set(r['temperature'] for r in runs))

    print(f'\n{"═"*80}')
    print(f'Experiment 14 — Transformation ledger: temperature sweep')
    print(f'{"═"*80}')

    results = {}

    for model in models:
        print(f'\n── {model} {"─"*(62-len(model))}')
        print(f'  {"T":>4}  {"n":>3}  {"p_r40":>6}  {"steps":>6}  '
              f'{"seq_ok":>6}  {"rule_ok":>7}  {"cf":>6}  {"H_mean":>7}')
        print('  ' + '─' * 62)

        model_res = {}
        for temp in all_temps:
            cell = by_mt.get((model, temp), [])
            if not cell: continue

            p_r40      = np.mean([r['reached_40']       for r in cell])
            mean_steps = np.mean([r['n_steps']           for r in cell])
            seq_frac   = np.mean([r['seq_valid_frac']    for r in cell])
            rule_frac  = np.mean([r['rule_valid_frac']   for r in cell])
            cf         = np.mean([r['committed_fraction'] for r in cell])
            h_mean     = np.mean([r['mean_H_raw']        for r in cell])

            print(f'  {temp:>4.1f}  {len(cell):>3}  {p_r40:>6.3f}  '
                  f'{mean_steps:>6.1f}  {seq_frac:>6.3f}  {rule_frac:>7.3f}  '
                  f'{cf:>6.3f}  {h_mean:>7.5f}')

            # first-error distribution
            seq_errs  = [r['first_seq_error']  for r in cell if r['first_seq_error']  is not None]
            rule_errs = [r['first_rule_error'] for r in cell if r['first_rule_error'] is not None]
            if seq_errs:
                print(f'         first_seq_error  : n={len(seq_errs)}  '
                      f'mean={np.mean(seq_errs):.1f}  '
                      f'min={min(seq_errs)}  max={max(seq_errs)}')
            if rule_errs:
                print(f'         first_rule_error : n={len(rule_errs)}  '
                      f'mean={np.mean(rule_errs):.1f}  '
                      f'min={min(rule_errs)}  max={max(rule_errs)}')

            # rule usage distribution (pooled)
            rc_pool = defaultdict(int)
            for r in cell:
                for k, v in r['rule_counts'].items():
                    rc_pool[k] += v
            total_r = sum(rc_pool.values())
            if total_r:
                rdist = '  '.join(f'R{k}:{v/total_r:.0%}' for k, v in sorted(rc_pool.items()))
                print(f'         rule dist : {rdist}')

            model_res[temp] = {
                'n': len(cell), 'p_reached_40': float(p_r40),
                'mean_steps': float(mean_steps),
                'seq_valid_frac': float(seq_frac),
                'rule_valid_frac': float(rule_frac),
                'committed_fraction': float(cf),
                'mean_H_raw': float(h_mean),
                'deepest_gh': float(np.mean([r['deepest_gh'] for r in cell])),
                'peak_gh':    float(np.mean([r['peak_gh']    for r in cell])),
                'loops100':   float(np.mean([r['loops100']   for r in cell])),
                'mean_tail':  float(np.mean([r['mean_tail']  for r in cell])),
            }

        # Estimate T_c for reached_40
        temps_here = [t for t in all_temps if (model, t) in by_mt and t in model_res]
        p_vals     = [model_res[t]['p_reached_40'] for t in temps_here]
        tc_est = None
        for i in range(len(p_vals) - 1):
            if p_vals[i] >= 0.5 > p_vals[i+1]:
                t0, t1 = temps_here[i], temps_here[i+1]
                p0, p1 = p_vals[i], p_vals[i+1]
                tc_est = t0 + (0.5 - p0) / (p1 - p0) * (t1 - t0)
                break
        if tc_est:
            print(f'\n  Estimated T_c (p_reached_40 = 0.5): {tc_est:.2f}')
        else:
            hi = p_vals[0] if p_vals else float('nan')
            lo = p_vals[-1] if p_vals else float('nan')
            print(f'\n  T_c not found in sweep  (p range: {lo:.2f}–{hi:.2f})')

        results[model] = model_res

    # Cross-model
    if len(models) > 1:
        print(f'\n{"═"*80}')
        print('Cross-model p_reached_40')
        print(f'  {"T":>4}  {"gpt-4o":>8}  {"flash":>8}  '
              f'{"seq_4o":>8}  {"seq_fl":>8}')
        print('  ' + '─' * 44)
        for temp in all_temps:
            g_r40 = results.get(GPT_MODEL,  {}).get(temp, {}).get('p_reached_40',   float('nan'))
            f_r40 = results.get(FLASH_MODEL, {}).get(temp, {}).get('p_reached_40',   float('nan'))
            g_seq = results.get(GPT_MODEL,  {}).get(temp, {}).get('seq_valid_frac',  float('nan'))
            f_seq = results.get(FLASH_MODEL, {}).get(temp, {}).get('seq_valid_frac', float('nan'))
            print(f'  {temp:>4.1f}  {g_r40:>8.3f}  {f_r40:>8.3f}  '
                  f'{g_seq:>8.3f}  {f_seq:>8.3f}')

    RES.write_text(json.dumps(results, indent=2, ensure_ascii=False,
                              default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    print(f'\nResults written → {RES}')


# ── main ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description='Exp 14: transformation ledger sweep')
parser.add_argument('--analyse-only',  action='store_true')
parser.add_argument('--harvest-flash', action='store_true')
parser.add_argument('--n-runs',  type=int,   default=N_RUNS)
parser.add_argument('--temps',   nargs='+',  type=float, default=TEMPERATURES)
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
