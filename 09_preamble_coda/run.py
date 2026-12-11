"""
run.py — preamble / coda H dynamics
experiments/09_preamble_coda/

Isolates H behaviour at response boundaries:
  - Preamble: token 0 → first H valley (section_idx == 0)
  - Coda:     last H valley → final token (section_idx == n_sections−1,
              finish_reason == 'stop' only)

Usage:
    cd classifier
    python experiments/09_preamble_coda/run.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from collections import defaultdict

ROOT = Path(__file__).parents[2]
HERE = Path(__file__).parent
RES  = HERE / 'results.json'

SIGMA_H   = 4      # same as exp 08
TOKEN_WIN = 100    # tokens to pool at opening / closing

sys.path.insert(0, str(ROOT / 'sections'))


# ── loaders ───────────────────────────────────────────────────────────────────

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())


def load_sections(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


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


# ── per-response boundary extraction ─────────────────────────────────────────

def response_H(uid_to_toplps, uid):
    tlp = uid_to_toplps.get(uid)
    if tlp is None:
        return None
    H_raw = np.array([token_entropy(t) for t in tlp])
    return gaussian_filter1d(H_raw, sigma=SIGMA_H)


def build_boundary_records(sections, uid_to_toplps):
    """
    For each response, extract preamble and coda section records.
    Returns (preamble_records, coda_records, inner_records).
    """
    # group sections by uid
    by_uid = defaultdict(list)
    for s in sections:
        by_uid[s['uid']].append(s)

    preamble, coda, inner = [], [], []
    missing = 0

    for uid, secs in by_uid.items():
        H_s = response_H(uid_to_toplps, uid)
        if H_s is None:
            missing += 1
            continue

        secs_sorted = sorted(secs, key=lambda s: s.get('section_idx', 0))
        n = len(secs_sorted)

        for s in secs_sorted:
            idx   = s.get('section_idx', 0)
            start = s['start']
            end   = s['end']
            finish = s.get('finish_reason', '')
            regime = s.get('regime')

            if end > len(H_s) or start >= end:
                continue

            H_sec  = H_s[start:end]
            entry  = float(H_sec[0])
            exit_  = float(H_sec[-1])
            excursion = exit_ - entry

            xs = np.arange(len(H_sec), dtype=float)
            slope = float(np.polyfit(xs, H_sec, 1)[0]) if len(H_sec) >= 2 else 0.0

            rec = {
                'uid':        uid,
                'section_idx': idx,
                'n_sections': n,
                'start':      start,
                'end':        end,
                'duration':   s['duration'],
                'regime':     regime,
                'finish_reason': finish,
                'entry_H':    entry,
                'exit_H':     exit_,
                'excursion':  excursion,
                'slope_H':    slope,
                'gh_mean':    float(H_sec.mean()),
                'mean_tail':  s.get('mean_tail'),
            }

            if idx == 0:
                preamble.append(rec)
            elif idx == n - 1:
                if finish == 'stop':
                    coda.append(rec)
            else:
                inner.append(rec)

    print(f'  Missing logprobs: {missing}')
    print(f'  Preamble sections: {len(preamble)}')
    print(f'  Inner sections:    {len(inner)}')
    print(f'  Coda sections (stop only): {len(coda)}')
    return preamble, coda, inner


# ── summary stats ─────────────────────────────────────────────────────────────

def fmt(arr, fmt='.4f'):
    if len(arr) == 0:
        return '—'
    return f'{arr.mean():{fmt}}  (SD {arr.std():{fmt}}  p5 {np.percentile(arr,5):{fmt}}  p95 {np.percentile(arr,95):{fmt}})'


def section_profile(recs, label):
    if not recs:
        print(f'  {label}: no records')
        return {}
    entry     = np.array([r['entry_H']   for r in recs])
    exit_     = np.array([r['exit_H']    for r in recs])
    excursion = np.array([r['excursion'] for r in recs])
    gh        = np.array([r['gh_mean']   for r in recs])
    slope     = np.array([r['slope_H']   for r in recs])
    dur       = np.array([r['duration']  for r in recs])

    print(f'\n  ── {label} (n={len(recs)}) ───────────────────────────────────────────')
    print(f'  duration (tokens): {fmt(dur)}')
    print(f'  entry_H:           {fmt(entry)}')
    print(f'  exit_H:            {fmt(exit_)}')
    print(f'  excursion Δ:       {fmt(excursion)}')
    print(f'  gh_mean:           {fmt(gh)}')
    print(f'  slope_H:           {fmt(slope, fmt="+.5f")}')
    frac_neg = (excursion < 0).mean()
    print(f'  fraction with Δ < 0 (descending): {frac_neg:.3f}')

    return {
        'n': len(recs),
        'entry_H_mean':    float(entry.mean()),
        'exit_H_mean':     float(exit_.mean()),
        'excursion_mean':  float(excursion.mean()),
        'excursion_frac_neg': float(frac_neg),
        'gh_mean_mean':    float(gh.mean()),
        'duration_mean':   float(dur.mean()),
    }


def regime_split(recs, label):
    """Break down a section group by regime label."""
    by_reg = defaultdict(list)
    for r in recs:
        by_reg[r.get('regime', 'unknown')].append(r)

    print(f'\n  {label} by regime:')
    print(f'  {"regime":<12}  {"n":>4}  {"entry_H":>8}  {"exit_H":>8}  '
          f'{"Δ":>8}  {"gh_mean":>8}  {"dur":>6}  {"frac_neg":>8}')
    print('  ' + '-' * 75)
    results = {}
    for reg in ['reasoning', 'bullshit', 'filler', 'unknown']:
        r = by_reg.get(reg, [])
        if not r:
            continue
        en  = np.array([x['entry_H']   for x in r])
        ex  = np.array([x['exit_H']    for x in r])
        exc = np.array([x['excursion'] for x in r])
        gh  = np.array([x['gh_mean']   for x in r])
        dur = np.array([x['duration']  for x in r])
        fn  = (exc < 0).mean()
        print(f'  {reg:<12}  {len(r):>4}  {en.mean():>8.4f}  {ex.mean():>8.4f}  '
              f'{exc.mean():>+8.4f}  {gh.mean():>8.4f}  {dur.mean():>6.1f}  {fn:>8.3f}')
        results[reg] = {
            'n': len(r), 'entry_H': float(en.mean()), 'exit_H': float(ex.mean()),
            'excursion': float(exc.mean()), 'frac_neg': float(fn),
            'gh_mean': float(gh.mean()), 'duration': float(dur.mean()),
        }
    return results


# ── token-level pooling ───────────────────────────────────────────────────────

def pool_opening(uid_to_toplps, sections, win=TOKEN_WIN):
    """Mean H(t) for first `win` tokens, pooled across all responses."""
    by_uid = {s['uid'] for s in sections}
    curves = []
    for uid in by_uid:
        H_s = response_H(uid_to_toplps, uid)
        if H_s is None or len(H_s) < 10:
            continue
        curves.append(H_s[:win])

    # pad shorter responses
    mat = np.full((len(curves), win), np.nan)
    for i, c in enumerate(curves):
        mat[i, :len(c)] = c

    mean = np.nanmean(mat, axis=0)
    sd   = np.nanstd(mat, axis=0)
    n    = (~np.isnan(mat)).sum(axis=0)
    return mean, sd, n


def pool_closing(uid_to_toplps, stop_sections, win=TOKEN_WIN):
    """Mean H(t) for last `win` tokens of stop responses, aligned to end."""
    stop_uids = {s['uid'] for s in stop_sections}
    curves = []
    for uid in stop_uids:
        H_s = response_H(uid_to_toplps, uid)
        if H_s is None or len(H_s) < 10:
            continue
        seg = H_s[-win:] if len(H_s) >= win else H_s
        curves.append(seg)

    mat = np.full((len(curves), win), np.nan)
    for i, c in enumerate(curves):
        mat[i, -len(c):] = c   # right-align to end

    mean = np.nanmean(mat, axis=0)
    sd   = np.nanstd(mat, axis=0)
    n    = (~np.isnan(mat)).sum(axis=0)
    return mean, sd, n


def print_envelope(mean, sd, n, label, step=10):
    print(f'\n  ── {label} — mean H(t) envelope ──────────────────────────────────')
    print(f'  {"t":>5}  {"mean_H":>8}  {"SD":>8}  {"n":>6}')
    print('  ' + '-' * 35)
    for i in range(0, len(mean), step):
        if np.isnan(mean[i]):
            continue
        print(f'  {i:>5}  {mean[i]:>8.4f}  {sd[i]:>8.4f}  {int(n[i]):>6}')


def warmup_length(mean, body_gh):
    """Token index where opening H first crosses below body_gh."""
    for i, v in enumerate(mean):
        if not np.isnan(v) and v <= body_gh:
            return i
    return None


# ── main ──────────────────────────────────────────────────────────────────────

print('Loading data...')
sections     = load_sections(ROOT / 'sections/sections_tail.jsonl')
uid_to_toplps = load_toplps(ROOT / 'data/raw')
print(f'  Sections: {len(sections)}  |  Responses: {len(uid_to_toplps)}')

print('\nBuilding boundary records...')
preamble, coda, inner = build_boundary_records(sections, uid_to_toplps)

# ── orbital profiles ──────────────────────────────────────────────────────────
print('\n════════════════════════════════════════════════════════════════════')
print('Section profiles')
print('════════════════════════════════════════════════════════════════════')

inner_stats    = section_profile(inner,    'Inner sections (body)')
preamble_stats = section_profile(preamble, 'Preamble  (section_idx=0)')
coda_stats     = section_profile(coda,     'Coda      (last section, stop)')

# ── regime breakdown ──────────────────────────────────────────────────────────
print('\n════════════════════════════════════════════════════════════════════')
print('Regime breakdown')
print('════════════════════════════════════════════════════════════════════')

preamble_by_regime = regime_split(preamble, 'Preamble')
coda_by_regime     = regime_split(coda,     'Coda')
inner_by_regime    = regime_split(inner,    'Inner')

# ── comparison table ──────────────────────────────────────────────────────────
print('\n════════════════════════════════════════════════════════════════════')
print('Boundary vs body comparison')
print('════════════════════════════════════════════════════════════════════')
print(f'  {"metric":<22}  {"inner":>8}  {"preamble":>8}  {"coda":>8}')
print('  ' + '-' * 55)
for key, label in [
    ('entry_H_mean',       'entry_H'),
    ('exit_H_mean',        'exit_H'),
    ('excursion_mean',     'excursion Δ'),
    ('excursion_frac_neg', 'frac Δ<0'),
    ('gh_mean_mean',       'gh_mean'),
    ('duration_mean',      'duration (t)'),
]:
    iv = inner_stats.get(key, float('nan'))
    pv = preamble_stats.get(key, float('nan'))
    cv = coda_stats.get(key, float('nan'))
    print(f'  {label:<22}  {iv:>8.4f}  {pv:>8.4f}  {cv:>8.4f}')

# ── token-level envelopes ─────────────────────────────────────────────────────
print('\n════════════════════════════════════════════════════════════════════')
print('Token-level H envelopes')
print('════════════════════════════════════════════════════════════════════')

body_gh = inner_stats.get('gh_mean_mean', 0.44)

open_mean, open_sd, open_n = pool_opening(uid_to_toplps, sections)
print_envelope(open_mean, open_sd, open_n, 'Opening (t=0..99)')
wl = warmup_length(open_mean, body_gh)
if wl is not None:
    print(f'\n  Warm-up length: H first crosses body gh_mean ({body_gh:.4f}) at t={wl}')
else:
    print(f'\n  Warm-up length: H does not cross body gh_mean ({body_gh:.4f}) within window')

stop_secs = [s for s in sections if s.get('finish_reason') == 'stop']
close_mean, close_sd, close_n = pool_closing(uid_to_toplps, stop_secs)
print_envelope(close_mean, close_sd, close_n, 'Closing (last 100t, stop only)')

# ── save ──────────────────────────────────────────────────────────────────────
results = {
    'inner':    inner_stats,
    'preamble': preamble_stats,
    'coda':     coda_stats,
    'preamble_by_regime': preamble_by_regime,
    'coda_by_regime':     coda_by_regime,
    'inner_by_regime':    inner_by_regime,
    'opening_envelope': {
        'mean': [float(x) for x in open_mean],
        'sd':   [float(x) for x in open_sd],
    },
    'closing_envelope': {
        'mean': [float(x) for x in close_mean],
        'sd':   [float(x) for x in close_sd],
    },
    'warmup_length_tokens': wl,
    'body_gh_mean': body_gh,
}
RES.write_text(json.dumps(results, indent=2))
print(f'\nResults written: {RES}')
