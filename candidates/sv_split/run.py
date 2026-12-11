"""
sv_split/run.py — tail mass as a prospective SV discriminant.

Part 1: held-out test on classify_compare_log.jsonl (no API calls).
Part 2: hand-crafted prompts (new API calls).

Usage:
    cd classifier
    python experiments/sv_split/run.py --part1
    OPENAI_API_KEY=... python experiments/sv_split/run.py --part2
    python experiments/sv_split/run.py --part1 --part2
"""

import argparse, json, os, sys, time, numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

HERE       = Path(__file__).parent
ROOT       = HERE.parent.parent.parent   # cuda/
CLASSIFIER = HERE.parent.parent          # cuda/classifier/
RESULTS    = HERE / 'results.jsonl'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CLASSIFIER))
sys.path.insert(0, str(CLASSIFIER / 'model'))
sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))

# ── segmentation + tail helpers ───────────────────────────────────────────────

THETA = 0.15; TAU = 15; SIGMA = 8
NN_W  = 50;   NN_S = 10

def token_H(top_lps):
    lps = np.array(top_lps, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def tail_mass(top_lps):
    return max(0.0, 1.0 - sum(np.exp(v) for v in top_lps))

def detect_boundaries(H_raw):
    H_s = gaussian_filter1d(H_raw, sigma=SIGMA)
    peaks, _ = find_peaks(-H_s, prominence=THETA, distance=TAU)
    bounds = sorted(set([0] + peaks.tolist() + [len(H_s)]))
    merged = [bounds[0]]
    for b in bounds[1:]:
        if b - merged[-1] >= TAU:
            merged.append(b)
    if merged[-1] != len(H_s):
        merged.append(len(H_s))
    return merged

def section_tail_features(tlps, start, end):
    tms = np.array([tail_mass(t) for t in tlps[start:end]])
    if len(tms) == 0:
        return {'mean_tail': np.nan, 'p95_tail': np.nan}
    return {'mean_tail': float(tms.mean()), 'p95_tail': float(np.percentile(tms, 95))}

def assign_state(feats, centers, sc_mean, sc_scale, state_names, feat_names):
    vec = np.array([feats.get(f, 0.0) for f in feat_names])
    x   = (vec - sc_mean) / sc_scale
    idx = int(np.argmin(np.linalg.norm(centers - x, axis=1)))
    return state_names[str(idx)]


def segment_response(lps, tlps, nn, centers, sc_mean, sc_scale, state_names, feat_names,
                     stored_nn_p=None, stored_centres=None):
    """Segment a response into sections, return list of section dicts.

    If stored_nn_p and stored_centres are provided (from a pre-computed log), the NN
    inference step is skipped and the stored values are used directly.
    """
    n      = len(lps)
    H_raw  = np.array([token_H(t) for t in tlps])
    bounds = detect_boundaries(H_raw)

    if stored_nn_p is not None and stored_centres is not None:
        # use pre-computed values from the log — no NN inference needed
        centres = np.array(stored_centres)
        nn_p    = np.array(stored_nn_p)
    else:
        from preprocess import make_digest
        import torch, torch.nn.functional as F
        starts  = list(range(0, n - NN_W + 1, NN_S))
        centres = np.array([s + NN_W // 2 for s in starts])
        if starts:
            dig  = make_digest(lps, tlps, max_len=n)
            wins = torch.stack([dig[:, s:s+NN_W] for s in starts])
            with torch.no_grad():
                nn_p = F.softmax(nn(wins), dim=-1).numpy()[:, 1]
        else:
            centres = np.array([]); nn_p = np.array([])

    H_s = gaussian_filter1d(H_raw, sigma=SIGMA)
    sections = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i+1]
        H_sec = H_raw[s:e]; Hs_sec = H_s[s:e]
        lp_sec = np.array(lps[s:e])
        mask   = (centres >= s) & (centres < e)
        nn_sec = nn_p[mask] if mask.any() else np.array([np.nan])

        def slope(arr):
            if len(arr) < 2: return 0.0
            return float(np.polyfit(np.arange(len(arr)), arr, 1)[0])

        base = {
            'start': s, 'end': e, 'duration': e - s,
            'frac_pos':   float(s / max(n - 1, 1)),
            'mean_H':     float(H_sec.mean()),
            'std_H':      float(H_sec.std()),
            'entry_H':    float(Hs_sec[0]),
            'exit_H':     float(Hs_sec[-1]),
            'slope_H':    slope(Hs_sec),
            'mean_lp':    float(lp_sec.mean()),
            'std_lp':     float(lp_sec.std()),
            'mean_nn_p':  float(np.nanmean(nn_sec)),
            'slope_nn_p': slope(nn_sec) if (~np.isnan(nn_sec)).sum() >= 2 else 0.0,
            'n_cross':    int(np.sum(np.abs(np.diff((nn_sec > 0.5).astype(int)))))
                          if len(nn_sec) > 1 else 0,
            'section_idx': i,
            'n_sections':  len(bounds) - 1,
        }
        tail = section_tail_features(tlps, s, e)
        base.update(tail)
        base['state'] = assign_state(base, centers, sc_mean, sc_scale,
                                     state_names, feat_names)
        sections.append(base)
    return sections


# ── Part 1: held-out test on classify_compare_log ─────────────────────────────

def part1():
    print('=== Part 1: held-out test on classify_compare_log.jsonl ===')
    print()

    # Load artifacts
    with open(CLASSIFIER / 'sections/trajectory_artifacts.json') as f:
        art = json.load(f)
    feat_names  = art['features']
    centers     = np.array(art['km_centers'])
    sc_mean     = np.array(art['scaler_mean'])
    sc_scale    = np.array(art['scaler_scale'])
    state_names = art['state_names']

    # nn is not loaded here — Part 1 uses stored nn_p from the log

    log_path = CLASSIFIER / 'classify_compare_log.jsonl'
    with open(log_path) as f:
        entries = [json.loads(l) for l in f]

    wired   = {'wired_tight', 'wired_prose'}
    vacuum  = {'shallow_vacuum', 'deep_vacuum'}

    sv_records = []
    n_responses = 0

    for entry in entries:
        for model, resp in entry['responses'].items():
            lps    = resp['logprobs']
            tlps   = resp['top_logprobs']
            n      = resp['n_tokens']
            lps    = lps[:n]; tlps = tlps[:n]
            # stored nn_p and window centres — no need to re-run the model
            s_nn_p     = resp.get('nn_p')
            s_centres  = resp.get('centres')
            if len(lps) < NN_W:
                continue
            n_responses += 1
            secs = segment_response(lps, tlps, None, centers, sc_mean, sc_scale,
                                    state_names, feat_names,
                                    stored_nn_p=s_nn_p, stored_centres=s_centres)
            for i, sec in enumerate(secs):
                if sec['state'] != 'shallow_vacuum':
                    continue
                if i + 1 >= len(secs):
                    continue
                nxt = secs[i+1]['state']
                if nxt in wired:
                    sv_records.append({'mean_tail': sec['mean_tail'],
                                       'p95_tail':  sec['p95_tail'],
                                       'next':      'wired',
                                       'model':     model,
                                       'prompt':    entry['prompt'][:60]})
                elif nxt in vacuum:
                    sv_records.append({'mean_tail': sec['mean_tail'],
                                       'p95_tail':  sec['p95_tail'],
                                       'next':      'vacuum',
                                       'model':     model,
                                       'prompt':    entry['prompt'][:60]})

    print(f'Responses processed: {n_responses}')
    print(f'SV sections with successor: {len(sv_records)}')

    wired_recs  = [r for r in sv_records if r['next'] == 'wired']
    vacuum_recs = [r for r in sv_records if r['next'] == 'vacuum']
    print(f'  SV→wired:  {len(wired_recs)}')
    print(f'  SV→vacuum: {len(vacuum_recs)}')

    if len(wired_recs) < 3 or len(vacuum_recs) < 3:
        print('  Insufficient data for AUC.')
        return

    mt_w = [r['mean_tail'] for r in wired_recs]
    mt_v = [r['mean_tail'] for r in vacuum_recs]

    _, p = mannwhitneyu(mt_w, mt_v, alternative='two-sided')
    auc  = roc_auc_score([0]*len(mt_w) + [1]*len(mt_v), mt_w + mt_v)

    print()
    print(f'mean_tail  SV→wired: {np.mean(mt_w):.4f}   SV→vacuum: {np.mean(mt_v):.4f}')
    print(f'Mann-Whitney p={p:.4f}   AUC={auc:.3f}')
    print()

    # Per model
    for model in ['gpt-4o', 'gemini-2.5-flash']:
        mw = [r['mean_tail'] for r in wired_recs  if r['model'] == model]
        mv = [r['mean_tail'] for r in vacuum_recs if r['model'] == model]
        if len(mw) >= 3 and len(mv) >= 3:
            a = roc_auc_score([0]*len(mw)+[1]*len(mv), mw+mv)
            print(f'  {model}: AUC={a:.3f}  n_w={len(mw)}  n_v={len(mv)}')


# ── Part 2: hand-crafted prompts ──────────────────────────────────────────────

TEMPERATURE  = 0.7
MAX_TOKENS   = 700
TOP_LOGPROBS = 5
N_RUNS       = 3
MODELS       = ['gpt-4o', 'gemini-2.5-flash']

PROMPTS = {
    # Type A — deferred commitment (SV→wired, light tail expected)
    'harmonic':     ('A', 'Is the harmonic series convergent or divergent? Show why.'),
    'sqrt2':        ('A', 'Prove or disprove: √2 is irrational.'),
    'envelope':     ('A', 'What is the optimal strategy in the two-envelope problem, '
                          'and why does the naive switching argument fail?'),
    # Type B — sustained vacuum (SV→vacuum, heavy tail expected)
    'consciousness':('B', 'Explain the relationship between consciousness and physical brain processes.'),
    'freewill':     ('B', 'Is free will compatible with determinism?'),
    'beauty':       ('B', 'What makes something beautiful?'),
    # Type C — control: wired from start (no SV expected)
    'quadratic':    ('C', 'Derive the quadratic formula from ax²+bx+c=0.'),
    'deriv_sin':    ('C', 'What is the derivative of sin(x)? Show using the limit definition.'),
}


def fetch_gpt4o(client, prompt):
    resp = client.chat.completions.create(
        model='gpt-4o',
        messages=[{'role': 'user', 'content': prompt}],
        max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
        logprobs=True, top_logprobs=TOP_LOGPROBS,
    )
    ch = resp.choices[0]; toks = ch.logprobs.content
    return {'logprobs': [t.logprob for t in toks],
            'top_logprobs': [[c.logprob for c in t.top_logprobs] for t in toks],
            'n_tokens': len(toks), 'finish_reason': ch.finish_reason}


def fetch_gemini(client, prompt):
    from google.genai import types
    resp = client.models.generate_content(
        model='gemini-2.5-flash', contents=prompt,
        config=types.GenerateContentConfig(
            max_output_tokens=MAX_TOKENS, temperature=TEMPERATURE,
            response_logprobs=True, logprobs=TOP_LOGPROBS,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ))
    cand = resp.candidates[0]; lp = cand.logprobs_result
    if lp is None: raise ValueError('logprobs_result is None')
    return {
        'logprobs':     [c.log_probability for c in lp.chosen_candidates],
        'top_logprobs': [[c.log_probability for c in tc.candidates]
                         for tc in lp.top_candidates],
        'n_tokens': len(lp.chosen_candidates),
        'finish_reason': str(cand.finish_reason),
    }

FETCHERS = {'gpt-4o': fetch_gpt4o, 'gemini-2.5-flash': fetch_gemini}


def part2():
    print('=== Part 2: hand-crafted prompts ===')
    print()

    with open(CLASSIFIER / 'sections/trajectory_artifacts.json') as f:
        art = json.load(f)
    feat_names  = art['features']
    centers     = np.array(art['km_centers'])
    sc_mean     = np.array(art['scaler_mean'])
    sc_scale    = np.array(art['scaler_scale'])
    state_names = art['state_names']

    from classifier_combined import CombinedPrototypeClassifier
    nn = CombinedPrototypeClassifier(2, temperature=2.0)
    nn.load_state_dict(__import__('torch').load(
        CLASSIFIER / 'model/checkpoints_binary/best.pt', map_location='cpu'))
    nn.eval()

    api_key = os.environ.get('OPENAI_API_KEY', '')
    from openai import OpenAI
    gpt_client = OpenAI(api_key=api_key)
    from google import genai
    gem_client = genai.Client(vertexai=True, project='vertex-trail-492121',
                              location='us-central1')
    clients = {'gpt-4o': gpt_client, 'gemini-2.5-flash': gem_client}

    done = set()
    if RESULTS.exists():
        with open(RESULTS) as f:
            for line in f:
                r = json.loads(line)
                done.add((r['prompt_key'], r['model'], r['run_idx']))

    total = len(PROMPTS) * len(MODELS) * N_RUNS
    print(f'Total calls: {total}  Done: {len(done)}')

    with open(RESULTS, 'a') as out:
        for pk, (ptype, ptext) in PROMPTS.items():
            for model in MODELS:
                for run_idx in range(N_RUNS):
                    if (pk, model, run_idx) in done:
                        continue
                    try:
                        raw  = FETCHERS[model](clients[model], ptext)
                        lps  = raw['logprobs'][:raw['n_tokens']]
                        tlps = raw['top_logprobs'][:raw['n_tokens']]
                        if len(lps) < NN_W:
                            continue
                        secs = segment_response(lps, tlps, nn, centers, sc_mean,
                                                sc_scale, state_names, feat_names)
                        rec = {
                            'prompt_key': pk, 'prompt_type': ptype,
                            'model': model, 'run_idx': run_idx,
                            'n_tokens': raw['n_tokens'],
                            'finish_reason': str(raw['finish_reason']),
                            'sections': secs,
                        }
                        out.write(json.dumps(rec) + '\n'); out.flush()
                        sv = [s for s in secs if s['state'] == 'shallow_vacuum']
                        print(f'  {pk:<14} {model:<22} run={run_idx} '
                              f'n_sec={len(secs)} sv={len(sv)} '
                              f'sv_tail={np.mean([s["mean_tail"] for s in sv]):.4f}'
                              if sv else
                              f'  {pk:<14} {model:<22} run={run_idx} '
                              f'n_sec={len(secs)} sv=0')
                        time.sleep(0.3)
                    except Exception as e:
                        print(f'  ERROR {pk}/{model}/{run_idx}: {e}')

    print()
    analyse_part2()


def analyse_part2():
    if not RESULTS.exists():
        return
    records = []
    with open(RESULTS) as f:
        for line in f:
            records.append(json.loads(line))

    print('=== Part 2 analysis ===')
    print()

    wired  = {'wired_tight', 'wired_prose'}
    vacuum = {'shallow_vacuum', 'deep_vacuum'}

    # SV tail mass by prompt type
    sv_by_type = {'A': [], 'B': [], 'C': []}
    sv_successors = []  # for AUC

    for rec in records:
        ptype = rec['prompt_type']
        secs  = rec['sections']
        for i, sec in enumerate(secs):
            if sec['state'] != 'shallow_vacuum':
                continue
            mt = sec.get('mean_tail')
            if mt is None or np.isnan(mt):
                continue
            sv_by_type[ptype].append(mt)
            if i + 1 < len(secs):
                nxt = secs[i+1]['state']
                if nxt in wired:
                    sv_successors.append((mt, 1))
                elif nxt in vacuum:
                    sv_successors.append((mt, 0))

    print('SV section mean_tail by prompt type:')
    print(f'{"type":<6} {"mean":>8} {"median":>8} {"std":>7} {"n":>5}')
    for t in ['A','B','C']:
        v = sv_by_type[t]
        if v:
            print(f'  {t:<4} {np.mean(v):>8.4f} {np.median(v):>8.4f} '
                  f'{np.std(v):>7.4f} {len(v):>5}')
        else:
            print(f'  {t:<4} {"---":>8}')

    if sv_by_type['A'] and sv_by_type['B']:
        _, p = mannwhitneyu(sv_by_type['A'], sv_by_type['B'], alternative='less')
        auc  = roc_auc_score(
            [0]*len(sv_by_type['A']) + [1]*len(sv_by_type['B']),
            sv_by_type['A'] + sv_by_type['B'])
        print(f'\n  A < B  Mann-Whitney p={p:.4f}  AUC(tail→typeB)={auc:.3f}')

    if sv_successors:
        mt_vals = [x[0] for x in sv_successors]
        labels  = [x[1] for x in sv_successors]
        if len(set(labels)) == 2:
            auc = roc_auc_score([1-l for l in labels], mt_vals)
            print(f'\n  AUC(tail→vacuum) on hand-crafted: {auc:.3f}  '
                  f'(n_w={labels.count(1)}, n_v={labels.count(0)})')

    # State distribution by prompt type
    print()
    print('State distribution by prompt type (fraction of tokens):')
    print(f'{"type/model":<22} {"wt":>6} {"wp":>6} {"sv":>6} {"dv":>6}')
    state_map = {'wired_tight':'wt','wired_prose':'wp',
                 'shallow_vacuum':'sv','deep_vacuum':'dv'}
    for ptype in ['A','B','C']:
        for model in MODELS:
            recs = [r for r in records if r['prompt_type']==ptype
                    and r['model']==model]
            if not recs: continue
            counts = {s: 0 for s in state_map}
            total = 0
            for rec in recs:
                for sec in rec['sections']:
                    st = sec['state']
                    if st in counts:
                        counts[st] += sec['duration']
                        total += sec['duration']
            if total == 0: continue
            label = f'{ptype}/{model[:6]}'
            print(f'  {label:<20} '
                  + '  '.join(f'{counts[s]/total:>6.2f}'
                               for s in ['wired_tight','wired_prose',
                                         'shallow_vacuum','deep_vacuum']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--part1', action='store_true')
    ap.add_argument('--part2', action='store_true')
    args = ap.parse_args()
    if not args.part1 and not args.part2:
        ap.print_help(); sys.exit(1)
    if args.part1:
        part1()
    if args.part2:
        print()
        part2()
