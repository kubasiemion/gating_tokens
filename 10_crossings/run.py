"""
run.py — committed/uncommitted crossing detection
experiments/10_crossings/

Finds transitions between committed and uncommitted territory directly
from the gh(t) trajectory. No classifier labels used.

Threshold θ = 0.50 — midpoint between wired_prose (0.406) and
shallow_vacuum (0.616) token-level means from exp 08.

Usage:
    cd classifier
    python experiments/10_crossings/run.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from collections import defaultdict, Counter

ROOT = Path(__file__).parents[2]
HERE = Path(__file__).parent
RES  = HERE / 'results.json'

SIGMA_H   = 4       # entropy smoothing (same as exp 08)
SIGMA_GH  = 16.65   # gh smoothing: T_c/2 = 33.3/2
THETA     = 0.50    # committed/uncommitted threshold
MIN_RUN   = 15      # minimum tokens to count a state as sustained


def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())


def load_toplps(data_dir):
    uid_to_toplps = {}
    skipped = 0
    for fpath in sorted(data_dir.glob('*.json')):
        try:
            with open(fpath) as f:
                d = json.load(f)
        except json.JSONDecodeError:
            skipped += 1
            continue
        uid = d.get('uid')
        tlp = d.get('top_logprobs')
        if uid and tlp:
            uid_to_toplps[uid] = tlp
    if skipped:
        print(f'  (skipped {skipped} malformed JSON files)')
    return uid_to_toplps


def compute_gh(top_lps):
    """Compute token-level gh(t) = gaussian_filter(H_s, σ=T_c/2)."""
    H_raw = np.array([token_entropy(t) for t in top_lps])
    H_s   = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    gh    = gaussian_filter1d(H_s, sigma=SIGMA_GH)
    return gh


# ── crossing detection ────────────────────────────────────────────────────────

def run_length_encode(binary):
    """
    Returns list of (value, start, end) runs.
    value: 0 = committed (gh < θ), 1 = uncommitted (gh ≥ θ)
    """
    runs = []
    if len(binary) == 0:
        return runs
    cur_val = binary[0]
    cur_start = 0
    for i in range(1, len(binary)):
        if binary[i] != cur_val:
            runs.append((cur_val, cur_start, i))
            cur_val = binary[i]
            cur_start = i
    runs.append((cur_val, cur_start, len(binary)))
    return runs


def merge_short_runs(runs, min_run):
    """Merge runs shorter than min_run into their neighbours."""
    if not runs:
        return runs
    changed = True
    while changed:
        changed = False
        merged = []
        i = 0
        while i < len(runs):
            val, s, e = runs[i]
            dur = e - s
            if dur < min_run and len(merged) > 0:
                # merge into previous
                pv, ps, pe = merged[-1]
                merged[-1] = (pv, ps, e)
                changed = True
            elif dur < min_run and i + 1 < len(runs):
                # merge into next
                nv, ns, ne = runs[i + 1]
                runs[i + 1] = (val, s, ne)
                changed = True
            else:
                merged.append((val, s, e))
            i += 1
        runs = merged
    return runs


def find_crossings(gh, theta=THETA, min_run=MIN_RUN):
    """
    Returns list of crossing events and per-response summary.
    """
    binary = (gh >= theta).astype(int)   # 0=committed, 1=uncommitted
    runs   = run_length_encode(binary)
    runs   = merge_short_runs(runs, min_run)

    crossings = []
    for i in range(1, len(runs)):
        prev_val, prev_s, prev_e = runs[i - 1]
        curr_val, curr_s, curr_e = runs[i]
        ctype = 'C→U' if prev_val == 0 else 'U→C'
        token_pos = curr_s   # first token of new state

        # sharpness: mean |d(gh)/dt| in window around crossing
        w = min(10, min(token_pos, len(gh) - token_pos))
        win = gh[max(0, token_pos - w): min(len(gh), token_pos + w)]
        sharpness = float(np.abs(np.diff(win)).mean()) if len(win) > 1 else 0.0

        crossings.append({
            'crossing_type':  ctype,
            'token_pos':      int(token_pos),
            'frac_pos':       float(token_pos / len(gh)),
            'H_at_crossing':  float(gh[token_pos]),
            'pre_mean_gh':    float(gh[prev_s:prev_e].mean()),
            'post_mean_gh':   float(gh[curr_s:curr_e].mean()),
            'pre_duration':   int(prev_e - prev_s),
            'post_duration':  int(curr_e - curr_s),
            'sharpness':      sharpness,
        })

    return crossings, runs


def response_summary(gh, crossings, runs, uid, finish_reason, regime):
    committed_tokens = int((gh < THETA).sum())
    return {
        'uid':               uid,
        'finish_reason':     finish_reason,
        'regime':            regime,
        'n_tokens':          int(len(gh)),
        'n_crossings':       len(crossings),
        'n_CU':              sum(1 for c in crossings if c['crossing_type'] == 'C→U'),
        'n_UC':              sum(1 for c in crossings if c['crossing_type'] == 'U→C'),
        'committed_fraction': float(committed_tokens / len(gh)),
        'deepest_gh':        float(gh.min()),
        'peak_gh':           float(gh.max()),
        'gh_start':          float(gh[0]),
        'gh_end':            float(gh[-1]),
        'starts_committed':  bool(gh[0] < THETA),
        'ends_committed':    bool(gh[-1] < THETA),
        'first_crossing_type':  crossings[0]['crossing_type'] if crossings else None,
        'first_crossing_token': crossings[0]['token_pos'] if crossings else None,
        'first_crossing_frac':  crossings[0]['frac_pos'] if crossings else None,
    }


# ── corpus analysis ───────────────────────────────────────────────────────────

def print_crossing_stats(all_crossings, label):
    if not all_crossings:
        print(f'\n  {label}: no crossings')
        return
    cu = [c for c in all_crossings if c['crossing_type'] == 'C→U']
    uc = [c for c in all_crossings if c['crossing_type'] == 'U→C']
    print(f'\n── {label} ───────────────────────────────────────────────────────')
    print(f'  Total crossings: {len(all_crossings)}  '
          f'(C→U: {len(cu)}, U→C: {len(uc)})')

    for ctype, group in [('C→U', cu), ('U→C', uc)]:
        if not group:
            continue
        fp   = np.array([c['frac_pos']      for c in group])
        hc   = np.array([c['H_at_crossing'] for c in group])
        sh   = np.array([c['sharpness']     for c in group])
        pre  = np.array([c['pre_mean_gh']   for c in group])
        post = np.array([c['post_mean_gh']  for c in group])
        print(f'\n  {ctype} (n={len(group)}):')
        print(f'    frac_pos:      mean={fp.mean():.3f}  SD={fp.std():.3f}  '
              f'p5={np.percentile(fp,5):.3f}  p95={np.percentile(fp,95):.3f}')
        print(f'    H_at_crossing: mean={hc.mean():.4f}  SD={hc.std():.4f}')
        print(f'    sharpness:     mean={sh.mean():.5f}  SD={sh.std():.5f}  '
              f'p95={np.percentile(sh,95):.5f}')
        print(f'    pre→post gh:   {pre.mean():.4f} → {post.mean():.4f}  '
              f'(Δ={post.mean()-pre.mean():+.4f})')


def print_response_stats(summaries, label):
    if not summaries:
        return
    nc = np.array([s['n_crossings']        for s in summaries])
    cf = np.array([s['committed_fraction'] for s in summaries])
    dg = np.array([s['deepest_gh']         for s in summaries])
    gs = np.array([s['gh_start']           for s in summaries])
    ge = np.array([s['gh_end']             for s in summaries])

    print(f'\n── Response-level: {label} (n={len(summaries)}) ─────────────────────')
    print(f'  n_crossings:         '
          f'{Counter(nc.tolist()).most_common(6)}')
    print(f'  committed_fraction:  mean={cf.mean():.3f}  SD={cf.std():.3f}  '
          f'p5={np.percentile(cf,5):.3f}  p95={np.percentile(cf,95):.3f}')
    print(f'  deepest_gh (min):    mean={dg.mean():.4f}  '
          f'p5={np.percentile(dg,5):.4f}  p95={np.percentile(dg,95):.4f}')
    print(f'  gh_start:            mean={gs.mean():.4f}  SD={gs.std():.4f}')
    print(f'  gh_end:              mean={ge.mean():.4f}  SD={ge.std():.4f}')

    starts_c = sum(s['starts_committed'] for s in summaries)
    ends_c   = sum(s['ends_committed']   for s in summaries)
    print(f'  starts committed:    {starts_c}/{len(summaries)} '
          f'({starts_c/len(summaries)*100:.1f}%)')
    print(f'  ends committed:      {ends_c}/{len(summaries)} '
          f'({ends_c/len(summaries)*100:.1f}%)')

    fc_types = Counter(s['first_crossing_type'] for s in summaries
                       if s['first_crossing_type'])
    print(f'  first crossing type: {dict(fc_types)}')


def print_regime_breakdown(summaries, label):
    by_reg = defaultdict(list)
    for s in summaries:
        by_reg[s.get('regime', 'unknown')].append(s)

    print(f'\n── Regime breakdown: {label} ──────────────────────────────────────')
    print(f'  {"regime":<12}  {"n":>4}  {"n_cross":>7}  '
          f'{"committed_f":>11}  {"deepest_gh":>10}  {"gh_start":>8}  {"gh_end":>8}')
    print('  ' + '-' * 72)
    results = {}
    for reg in ['reasoning', 'bullshit', 'filler', 'unknown']:
        sums = by_reg.get(reg, [])
        if not sums:
            continue
        nc = np.array([s['n_crossings']        for s in sums])
        cf = np.array([s['committed_fraction'] for s in sums])
        dg = np.array([s['deepest_gh']         for s in sums])
        gs = np.array([s['gh_start']           for s in sums])
        ge = np.array([s['gh_end']             for s in sums])
        print(f'  {reg:<12}  {len(sums):>4}  {nc.mean():>7.2f}  '
              f'{cf.mean():>11.3f}  {dg.mean():>10.4f}  '
              f'{gs.mean():>8.4f}  {ge.mean():>8.4f}')
        results[reg] = {
            'n': len(sums), 'n_crossings_mean': float(nc.mean()),
            'committed_fraction': float(cf.mean()),
            'deepest_gh': float(dg.mean()),
            'gh_start': float(gs.mean()), 'gh_end': float(ge.mean()),
        }
    return results


# ── main ──────────────────────────────────────────────────────────────────────

print('Loading data...')
uid_to_toplps = load_toplps(ROOT / 'data/raw')
print(f'  Responses: {len(uid_to_toplps)}')

# regime and finish_reason from sections (first section per uid)
uid_meta = {}
with open(ROOT / 'sections/sections_tail.jsonl') as f:
    for line in f:
        s = json.loads(line)
        uid = s['uid']
        if uid not in uid_meta:
            uid_meta[uid] = {
                'regime':        s.get('regime'),
                'finish_reason': s.get('finish_reason', ''),
            }

print(f'  Metadata: {len(uid_meta)} responses')
print(f'\nThreshold θ = {THETA}  |  Min run = {MIN_RUN} tokens')

# ── per-response crossing detection ──────────────────────────────────────────

all_crossings  = []
all_summaries  = []

for uid, top_lps in sorted(uid_to_toplps.items()):
    if len(top_lps) < 30:
        continue

    gh         = compute_gh(top_lps)
    crossings, runs = find_crossings(gh)
    meta       = uid_meta.get(uid, {})

    # tag each crossing with uid and regime
    for c in crossings:
        c['uid']    = uid
        c['regime'] = meta.get('regime')

    all_crossings.extend(crossings)

    summ = response_summary(gh, crossings, runs, uid,
                            meta.get('finish_reason', ''),
                            meta.get('regime'))
    all_summaries.append(summ)

print(f'\nProcessed {len(all_summaries)} responses')
print(f'Total crossing events: {len(all_crossings)}')

# ── corpus-level stats ────────────────────────────────────────────────────────

print_response_stats(all_summaries, 'all responses')
regime_stats = print_regime_breakdown(all_summaries, 'all responses')

print_crossing_stats(all_crossings, 'All crossings')
print_crossing_stats(
    [c for c in all_crossings if c['crossing_type'] == 'C→U'], 'C→U crossings')
print_crossing_stats(
    [c for c in all_crossings if c['crossing_type'] == 'U→C'], 'U→C crossings')

# ── stop vs length ────────────────────────────────────────────────────────────
stop_sums   = [s for s in all_summaries if s['finish_reason'] == 'stop']
length_sums = [s for s in all_summaries if s['finish_reason'] == 'length']
print(f'\n── finish_reason split ───────────────────────────────────────────────')
print_response_stats(stop_sums,   'stop')
print_response_stats(length_sums, 'length')

# ── sharpness distribution ────────────────────────────────────────────────────
sharp = np.array([c['sharpness'] for c in all_crossings])
if len(sharp) > 0:
    p75 = np.percentile(sharp, 75)
    print(f'\n── Crossing sharpness ────────────────────────────────────────────────')
    print(f'  mean={sharp.mean():.5f}  SD={sharp.std():.5f}  '
          f'p25={np.percentile(sharp,25):.5f}  p75={p75:.5f}  '
          f'p95={np.percentile(sharp,95):.5f}')
    sharp_frac = (sharp > p75).mean()
    print(f'  Sharp crossings (> p75): {sharp_frac:.3f} of total '
          f'— {int(sharp_frac*len(sharp))} events')

# ── save ──────────────────────────────────────────────────────────────────────
n_cross_dist = Counter(int(s['n_crossings']) for s in all_summaries)
results = {
    'theta':      THETA,
    'min_run':    MIN_RUN,
    'n_responses': len(all_summaries),
    'n_crossings_total': len(all_crossings),
    'n_crossings_distribution': {str(k): v for k, v in sorted(n_cross_dist.items())},
    'regime_stats': regime_stats,
    'sharpness': {
        'mean': float(sharp.mean()) if len(sharp) > 0 else None,
        'p75':  float(np.percentile(sharp, 75)) if len(sharp) > 0 else None,
        'p95':  float(np.percentile(sharp, 95)) if len(sharp) > 0 else None,
    },
    'corpus': {
        'starts_committed_frac': float(
            sum(s['starts_committed'] for s in all_summaries) / len(all_summaries)),
        'ends_committed_frac': float(
            sum(s['ends_committed'] for s in all_summaries) / len(all_summaries)),
        'committed_fraction_mean': float(
            np.mean([s['committed_fraction'] for s in all_summaries])),
    },
}
RES.write_text(json.dumps(results, indent=2))
print(f'\nResults written: {RES}')
print(f'\nReference: sample.png — C→U at token 97/~180 (frac≈0.54), tail 51%')
