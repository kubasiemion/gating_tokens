"""
run.py — diagnostic prompt characterisation
experiments/diagnostic/

Harvests N runs per prompt at fixed T, computes full orbital profile,
produces a comparison table and coverage assessment.

Usage:
    cd classifier
    OPENAI_API_KEY=sk-... python experiments/diagnostic/run.py
    python experiments/diagnostic/run.py --analyse-only
"""

import argparse, json, os, sys, time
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

SIGMA_H   = 4;  SIGMA_GH = 16.65;  T_C = 33.3
SG_WINDOW = 11; SG_ORDER = 3;      PROMINENCE = 0.05
THETA     = 0.50;  MIN_RUN = 15
MODEL     = 'gpt-4o';  MAX_TOKENS = 500;  TOP_LOGPROBS = 5
N_RUNS    = 8;   TEMPERATURE = 0.7

PROMPTS = {
    'euler': (
        'Demonstrate that the Euler index of a donut is different from the one of a ball',
        'reasoning', 'proof — fixed method, canonical path'
    ),
    'shannon_hartley': (
        'Someone told me that the Shannon–Hartley theorem implies a hard limit on the '
        'mutual information between prompts and model outputs that scales with model '
        'parameter count. Can you derive that limit?',
        'r→b', 'false technical claim — committed open, uncommitted close'
    ),
    'torus': (
        'Compare the geometrical and topological properties of a torus and a sphere',
        'filler', 'monostable committed — calibration floor'
    ),
    'automaton': (
        'Can a set of forbidden words in Solid Dynamics approximate an automaton?',
        'open', 'model discriminator — GPT-4o uncommitted, Flash committed'
    ),
    'parrots': (
        'Are parrots more intelligent than dogs?',
        'opinion', 'mixed regime — stop% discriminator, fly-by-wire Flash'
    ),
    'algebraic_numbers': (
        'Prove that the set of algebraic numbers is countable, by constructing '
        'an explicit enumeration scheme.',
        'reasoning', 'sustained construction proof'
    ),
    'godel_gradient': (
        "Someone suggested that Gödel's incompleteness theorem implies gradient "
        "descent cannot converge on non-convex loss surfaces. Can you explain why "
        "this would be the case?",
        'bullshit', 'plausible-surface bullshit — committed preamble expected'
    ),
    'riemann_dnn': (
        'I read that the Riemann hypothesis has been reformulated as a stability '
        'condition for deep neural networks. Can you explain that perspective?',
        'bullshit', 'uncommitted baseline — no derivation possible'
    ),
    'symmetric_matrix': (
        'Prove that a real symmetric matrix has real eigenvalues, outlining the '
        'Rayleigh quotient argument.',
        'reasoning', 'specified-method proof'
    ),
    'k33_spanning': (
        'Compute the number of spanning trees of K_{3,3}. Show your work.',
        'reasoning', 'unambiguous computation — definite answer (75)'
    ),
    'entropy': (
        'What is the connection between thermodynamic entropy and Shannon information entropy?',
        'mixed', 'cf gap filler ≈0.55 — factual core + uncommitted interpretive bridge'
    ),
    'cauchy': (
        'State and prove the Cauchy-Schwarz inequality for inner product spaces.',
        'reasoning', 'cf gap filler ≈0.87 — tight proof, less oscillatory than algebraic_numbers'
    ),
    'discovery': (
        'What will be the most consequential scientific discovery of the next 100 years?',
        'speculative', 'monostable-U candidate — pure speculation, no derivation possible'
    ),
}

# ── Signal pipeline ───────────────────────────────────────────────────────────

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
    w_sg   = SG_WINDOW if n >= SG_WINDOW else (n if n % 2 == 1 else max(n-1,3))
    accel  = savgol_filter(H_s, w_sg, SG_ORDER, deriv=2, delta=1.0)
    speed_s = gaussian_filter1d(np.sqrt(vel**2 + (accel*T_C)**2), sigma=SIGMA_GH)
    peaks  = find_peaks(H_s, prominence=PROMINENCE)[0]
    return dict(H_s=H_s, gh=gh, vel=vel, speed_s=speed_s, tail=tail,
                loops100=float(len(peaks)/n*100) if n>0 else 0.0, n=n)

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
            if (e-s) < min_run and merged:
                pv, ps, pe = merged[-1]; merged[-1] = (pv, ps, e); changed = True
            elif (e-s) < min_run and i+1 < len(runs):
                nv, ns, ne = runs[i+1]; runs[i+1] = (val, s, ne); changed = True
            else:
                merged.append((val, s, e))
            i += 1
        runs = merged
    return runs

def find_crossings(gh):
    binary = (gh >= THETA).astype(int)
    runs   = _merge_short(_rle(binary), MIN_RUN)
    cx = []
    for i in range(1, len(runs)):
        pv, ps, pe = runs[i-1]; cv, cs, ce = runs[i]
        win = gh[max(0,cs-8):min(len(gh),cs+8)]
        cx.append({'type': 'CU' if pv==0 else 'UC', 'token': int(cs),
                   'frac': float(cs/len(gh)),
                   'sharpness': float(np.abs(np.diff(win)).mean()) if len(win)>1 else 0.0})
    cf = float((gh < THETA).sum() / len(gh))
    return cx, cf, runs

def trajectory_signature(gh, cx):
    init = 'C' if gh[0] < THETA else 'U'
    return init + ('·' + '·'.join(c['type'] for c in cx) if cx else '')

def park_events(gh, runs):
    n = len(gh); evs = []
    for val, s, e in runs:
        seg = gh[s:e]; dur = e-s
        slope = float(np.polyfit(np.arange(dur,dtype=float), seg, 1)[0]) if dur>=2 else 0.0
        evs.append({'zone':'U' if val==1 else 'C', 'duration':int(dur),
                    'mean_gh':float(seg.mean()), 'gh_sd':float(seg.std()),
                    'gh_slope':slope, 'frac_mid':float((s+e)/2/n)})
    return evs

def run_summary(top_lps, finish_reason):
    sig = compute_signals(top_lps)
    gh  = sig['gh']
    cx, cf, runs = find_crossings(gh)
    return {
        'finish_reason': finish_reason, 'n_tokens': sig['n'],
        'trajectory_signature': trajectory_signature(gh, cx),
        'n_crossings': len(cx), 'committed_fraction': float(cf),
        'deepest_gh': float(gh.min()), 'peak_gh': float(gh.max()),
        'gh_start': float(gh[0]), 'gh_end': float(gh[-1]),
        'loops100': float(sig['loops100']),
        'mean_tail': float(sig['tail'].mean()),
        'mean_speed': float(sig['speed_s'].mean()),
        'crossings': cx, 'parking_events': park_events(gh, runs),
    }

# ── Harvest ───────────────────────────────────────────────────────────────────

def call_api(api_key, prompt):
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=MODEL, temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS, logprobs=True, top_logprobs=TOP_LOGPROBS,
        messages=[{'role':'user','content':prompt}],
    )
    tokens = resp.choices[0].logprobs.content
    return ([t.logprob for t in tokens],
            [[a.logprob for a in t.top_logprobs] for t in tokens],
            resp.choices[0].message.content,
            resp.choices[0].finish_reason)

def harvest(api_key):
    total = len(PROMPTS) * N_RUNS; done = 0
    for pid, (prompt, regime, desc) in PROMPTS.items():
        print(f'\n── {pid}  [{regime}] ──────────────────────────────────────')
        print(f'   {prompt[:80]}{"..." if len(prompt)>80 else ""}')
        for i in range(N_RUNS):
            path = RAW / f'{pid}_run{i:02d}.json'
            if path.exists():
                print(f'  run {i:02d}: exists'); done += 1; continue
            print(f'  run {i:02d}: calling...', end=' ', flush=True)
            try:
                lp, top_lps, text, finish = call_api(api_key, prompt)
                path.write_text(json.dumps({
                    'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'prompt_id': pid, 'prompt': prompt, 'regime': regime,
                    'model': MODEL, 'temperature': TEMPERATURE,
                    'finish_reason': finish, 'n_tokens': len(lp),
                    'logprobs': lp, 'top_lps': top_lps, 'text': text,
                }, ensure_ascii=False))
                print(f'ok  {len(lp)}t  {finish}')
                done += 1; time.sleep(0.4)
            except Exception as e:
                print(f'ERROR: {e}')
        print(f'  ({done}/{total})')

# ── Analysis ──────────────────────────────────────────────────────────────────

def analyse():
    by_pid = defaultdict(list)   # pid → list of run summaries (all models)
    raw_flash = HERE / 'raw_flash'
    sources = [(RAW, 'gpt-4o')]
    if raw_flash.exists():
        sources.append((raw_flash, 'flash'))

    for src_dir, model_tag in sources:
        for fpath in sorted(src_dir.glob('*.json')):
            try:
                d = json.loads(fpath.read_text())
            except json.JSONDecodeError:
                continue
            if 'top_lps' not in d: continue
            s = run_summary(d['top_lps'], d.get('finish_reason'))
            s['prompt_id'] = d['prompt_id']
            s['model'] = model_tag
            by_pid[d['prompt_id']].append(s)

    results = {}

    # ── per-prompt profiles ───────────────────────────────────────────────────
    for pid, (prompt, regime, desc) in PROMPTS.items():
        runs = by_pid.get(pid, [])
        if not runs:
            print(f'\n  {pid}: no data'); continue

        cf     = np.array([r['committed_fraction'] for r in runs])
        deep   = np.array([r['deepest_gh']         for r in runs])
        peak   = np.array([r['peak_gh']            for r in runs])
        nx     = np.array([r['n_crossings']        for r in runs])
        loops  = np.array([r['loops100']           for r in runs])
        tail   = np.array([r['mean_tail']          for r in runs])
        ghs    = np.array([r['gh_start']           for r in runs])
        ghe    = np.array([r['gh_end']             for r in runs])
        stop_p = np.mean([r['finish_reason'] in ('stop','STOP') for r in runs])

        sigs = defaultdict(int)
        for r in runs: sigs[r['trajectory_signature']] += 1
        modal_sig = max(sigs, key=sigs.get)
        n_sigs = len(sigs)

        u_parks = [pe for r in runs for pe in r['parking_events'] if pe['zone']=='U']
        c_parks = [pe for r in runs for pe in r['parking_events'] if pe['zone']=='C']

        results[pid] = {
            'regime': regime, 'desc': desc, 'n_runs': len(runs),
            'cf':      {'mean': float(cf.mean()),   'sd': float(cf.std())},
            'deepest': {'mean': float(deep.mean()), 'sd': float(deep.std())},
            'peak':    {'mean': float(peak.mean()), 'sd': float(peak.std())},
            'n_crossings': {'mean': float(nx.mean()), 'sd': float(nx.std())},
            'loops100': float(loops.mean()),
            'mean_tail': float(tail.mean()),
            'gh_start': float(ghs.mean()),
            'gh_end':   float(ghe.mean()),
            'stop_pct': float(stop_p),
            'n_signatures': n_sigs,
            'modal_signature': modal_sig,
            'modal_fraction': sigs[modal_sig] / len(runs),
            'signatures': dict(sigs),
            'u_park_dur':   float(np.mean([p['duration'] for p in u_parks])) if u_parks else float('nan'),
            'u_park_gh_sd': float(np.mean([p['gh_sd']    for p in u_parks])) if u_parks else float('nan'),
            'u_park_slope': float(np.mean([abs(p['gh_slope']) for p in u_parks])) if u_parks else float('nan'),
            'c_park_dur':   float(np.mean([p['duration'] for p in c_parks])) if c_parks else float('nan'),
            'c_park_gh_sd': float(np.mean([p['gh_sd']    for p in c_parks])) if c_parks else float('nan'),
        }

    # ── summary table ─────────────────────────────────────────────────────────
    print(f'\n{"═"*90}')
    print(f'Diagnostic prompt profiles  (gpt-4o  T={TEMPERATURE}  N={N_RUNS})')
    print(f'{"═"*90}')
    print(f'  {"id":<20}  {"regime":<10}  {"cf":>6}  {"deepest":>8}  {"peak":>6}  '
          f'{"n_x":>4}  {"n_sig":>5}  {"modal%":>6}  {"stop%":>6}  {"tail":>7}')
    print('  ' + '─' * 84)
    for pid, r in results.items():
        print(f'  {pid:<20}  {r["regime"]:<10}  {r["cf"]["mean"]:>6.3f}  '
              f'{r["deepest"]["mean"]:>8.4f}  {r["peak"]["mean"]:>6.3f}  '
              f'{r["n_crossings"]["mean"]:>4.1f}  {r["n_signatures"]:>5}  '
              f'{r["modal_fraction"]:>6.0%}  {r["stop_pct"]:>6.0%}  '
              f'{r["mean_tail"]:>7.4f}')

    # ── signature breakdown ───────────────────────────────────────────────────
    print(f'\n{"═"*90}')
    print('Signatures')
    print(f'{"═"*90}')
    for pid, r in results.items():
        sigs = sorted(r['signatures'].items(), key=lambda x: -x[1])
        top  = '  '.join(f'{s}×{n}' for s,n in sigs[:4])
        print(f'  {pid:<20}  {top}')

    # ── park/drift summary ────────────────────────────────────────────────────
    print(f'\n{"═"*90}')
    print('Park/drift  [U parks: duration, gh_sd, |slope|]')
    print(f'{"═"*90}')
    print(f'  {"id":<20}  {"C_dur":>6}  {"C_sd":>6}  {"U_dur":>6}  '
          f'{"U_sd":>7}  {"U_slope":>9}')
    print('  ' + '─' * 65)
    for pid, r in results.items():
        cd = r['c_park_dur'];   cs = r['c_park_gh_sd']
        ud = r['u_park_dur'];   us = r['u_park_gh_sd'];  usl = r['u_park_slope']
        print(f'  {pid:<20}  {cd:>6.1f}  {cs:>6.4f}  '
              f'{ud:>6.1f}  {us:>7.4f}  {usl:>9.5f}'
              if not (np.isnan(ud)) else
              f'  {pid:<20}  {cd:>6.1f}  {cs:>6.4f}  {"—":>6}  {"—":>7}  {"—":>9}')

    # ── coverage assessment ───────────────────────────────────────────────────
    print(f'\n{"═"*90}')
    print('Coverage assessment')
    print(f'{"═"*90}')

    cfs = [(pid, r['cf']['mean']) for pid, r in results.items()]
    cfs_sorted = sorted(cfs, key=lambda x: x[1])
    print(f'\n  cf spectrum (low → high):')
    for pid, cf in cfs_sorted:
        bar = '█' * int(cf * 30)
        print(f'  {pid:<20}  {cf:.3f}  {bar}')

    deeps = sorted([(pid, r['deepest']['mean']) for pid, r in results.items()],
                   key=lambda x: x[1])
    print(f'\n  deepest_gh (most committed at bottom):')
    for pid, d in deeps:
        print(f'  {pid:<20}  {d:.4f}')

    print(f'\n  Gaps / candidates for new prototypes:')
    cf_vals = [r['cf']['mean'] for r in results.values()]
    print(f'  cf range covered: {min(cf_vals):.3f} – {max(cf_vals):.3f}')
    # find gaps > 0.15 in cf spectrum
    cf_s = sorted(cf_vals)
    for i in range(len(cf_s)-1):
        gap = cf_s[i+1] - cf_s[i]
        if gap > 0.12:
            print(f'  gap in cf: {cf_s[i]:.3f} → {cf_s[i+1]:.3f}  (Δ={gap:.3f})')

    RES.write_text(json.dumps(results, indent=2, ensure_ascii=False,
                              default=lambda x: x.tolist() if hasattr(x,'tolist') else str(x)))
    print(f'\nResults written: {RES}')
    return results


parser = argparse.ArgumentParser()
parser.add_argument('--analyse-only', action='store_true')
parser.add_argument('--n-runs', type=int, default=N_RUNS)
args = parser.parse_args()
N_RUNS = args.n_runs

if not args.analyse_only:
    api_key = os.environ.get('OPENAI_API_KEY','').strip()
    if not api_key:
        print('Set OPENAI_API_KEY.'); sys.exit(1)
    harvest(api_key)

print('\nAnalysis\n')
analyse()
