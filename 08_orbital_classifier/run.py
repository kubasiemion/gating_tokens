"""
run.py — orbital classifier experiment
experiments/08_orbital_classifier/

Builds a commitment probe from first principles:
  - Orbital position (speed, gh_mean) — deficit geometry
  - Carrier deviation (loops/100t − model baseline) — evaluation cycle
  - Tail mass (mean_tail) — contender pool size

No labels required. Tests whether a natural cliff (committed vs uncommitted)
exists in the (speed, gh_mean) bivariate distribution, independently for
GPT-4o and Flash. Validates against known specimens.

Usage:
    cd classifier
    python experiments/08_orbital_classifier/run.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks
from scipy.stats import spearmanr, gaussian_kde
from collections import defaultdict

ROOT = Path(__file__).parents[2]
HERE = Path(__file__).parent
RES  = HERE / 'results.json'

sys.path.insert(0, str(ROOT / 'sections'))

SIGMA_H    = 4
T_C        = 33.3
SG_WINDOW  = 11
SG_ORDER   = 3
PROMINENCE = 0.05


def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())


def orbital_metrics(top_lps):
    if len(top_lps) < SG_WINDOW + 2:
        return None
    H_raw = np.array([token_entropy(t) for t in top_lps])
    H_s   = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    vel   = np.gradient(H_s)
    n     = len(H_s)
    w     = SG_WINDOW if n >= SG_WINDOW else (n if n % 2 == 1 else max(n-1, 3))
    accel = savgol_filter(H_s, w, SG_ORDER, deriv=2, delta=1.0)
    speed = np.sqrt(vel**2 + (accel * T_C)**2)
    gh    = gaussian_filter1d(H_s, sigma=T_C / 2)
    speed_s = gaussian_filter1d(speed, sigma=T_C / 2)
    peaks   = find_peaks(H_s, prominence=PROMINENCE)[0]
    loops   = len(peaks) / len(H_s) * 100

    # signal 1: trajectory direction
    xs      = np.arange(n, dtype=float)
    slope_H = float(np.polyfit(xs, H_s, 1)[0])
    entry_H = float(H_s[0])
    exit_H  = float(H_s[-1])

    # signal 2: d2H peak structure (inflection points of entropy curve)
    abs_accel = np.abs(accel)
    d2h_prom  = abs_accel.max() * 0.10
    d2h_peaks = find_peaks(abs_accel, prominence=d2h_prom, distance=3)[0]
    d2h_per100  = float(len(d2h_peaks) / n * 100)
    d2h_spacing = float(np.diff(d2h_peaks).mean()) if len(d2h_peaks) >= 2 else float('nan')

    # signal 3: mean top-1 logprob (mode of distribution)
    mean_lp = float(np.mean([t[0] for t in top_lps]))

    return {
        'speed':        float(speed_s.mean()),
        'gh_mean':      float(gh.mean()),
        'loops100':     float(loops),
        'mean_H':       float(H_s.mean()),
        'gh_tokens':    gh.tolist(),
        'slope_H':      slope_H,
        'entry_H':      entry_H,
        'exit_H':       exit_H,
        'd2h_per100':   d2h_per100,
        'd2h_spacing':  d2h_spacing,
        'mean_lp':      mean_lp,
    }


def load_toplps(data_dir, pattern='*.json'):
    uid_to_toplps = {}
    skipped = 0
    for fpath in sorted(data_dir.glob(pattern)):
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


def load_sections_tail(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def load_carrier(path):
    """Returns dict (uid, start, end) → loops_per100."""
    d = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            d[(r['uid'], r['start'], r['end'])] = r['loops_per100']
    return d


def cliff_threshold(values, lo_pct=2, hi_pct=98):
    """Find the largest gap in sorted values within lo_pct–hi_pct percentile range.
    Clips to the bulk of the distribution so tail outliers don't dominate.
    Returns (threshold, gap_size, n_below_threshold)."""
    sv  = np.sort(values)
    lo  = np.percentile(sv, lo_pct)
    hi  = np.percentile(sv, hi_pct)
    sv_bulk = sv[(sv >= lo) & (sv <= hi)]
    if len(sv_bulk) < 4:
        sv_bulk = sv
    gaps = np.diff(sv_bulk)
    idx  = np.argmax(gaps)
    thresh = float((sv_bulk[idx] + sv_bulk[idx+1]) / 2)
    n_below = int((np.array(values) < thresh).sum())
    return thresh, float(gaps[idx]), n_below


def build_corpus(sections_tail_path, raw_data_dir, carrier_path, model_name):
    print(f'\n── {model_name} ─────────────────────────────────────────────────────')

    sections = load_sections_tail(sections_tail_path)
    print(f'Sections loaded: {len(sections)}')

    uid_to_toplps = load_toplps(raw_data_dir)
    print(f'Response logprobs loaded: {len(uid_to_toplps)} responses')

    carrier_map = load_carrier(carrier_path)
    print(f'Carrier records: {len(carrier_map)}')

    records = []
    missing_lps = 0
    for s in sections:
        uid   = s['uid']
        start = s['start']
        end   = s['end']

        toplps = uid_to_toplps.get(uid)
        if toplps is None:
            missing_lps += 1
            continue

        section_lps = toplps[start:end]
        if len(section_lps) < SG_WINDOW + 2:
            continue

        orb = orbital_metrics(section_lps)
        if orb is None:
            continue

        loops_carrier = carrier_map.get((uid, start, end))

        records.append({
            'uid':           uid,
            'section_idx':   s.get('section_idx', 0),
            'start':         start,
            'end':           end,
            'duration':      s['duration'],
            'regime':        s.get('regime'),
            'state_name':    s.get('state_name'),
            'speed':         orb['speed'],
            'gh_mean':       orb['gh_mean'],
            'loops100':      orb['loops100'],
            'mean_H':        orb['mean_H'],
            'gh_tokens':     orb['gh_tokens'],
            'slope_H':       orb['slope_H'],
            'entry_H':       orb['entry_H'],
            'exit_H':        orb['exit_H'],
            'd2h_per100':    orb['d2h_per100'],
            'd2h_spacing':   orb['d2h_spacing'],
            'mean_lp':       orb['mean_lp'],
            'mean_tail':     s.get('mean_tail'),
            'loops_carrier': loops_carrier,
        })

    print(f'Records built: {len(records)}  (missing logprobs: {missing_lps})')
    return records


def cliff_analysis(records, model_name):
    speed  = np.array([r['speed']   for r in records])
    gh     = np.array([r['gh_mean'] for r in records])
    loops  = np.array([r['loops100'] for r in records if r['loops_carrier'] is not None])
    tails  = np.array([r['mean_tail'] for r in records if r['mean_tail'] is not None])

    # model baseline carrier
    carrier_baseline = float(np.median(loops)) if len(loops) > 0 else 3.0

    print(f'\n── Cliff analysis: {model_name} ──────────────────────────────────────')
    print(f'  N sections: {len(records)}')
    print(f'  speed:    mean={speed.mean():.4f}  SD={speed.std():.4f}  '
          f'p5={np.percentile(speed,5):.4f}  p95={np.percentile(speed,95):.4f}')
    print(f'  gh_mean:  mean={gh.mean():.4f}  SD={gh.std():.4f}  '
          f'p5={np.percentile(gh,5):.4f}  p95={np.percentile(gh,95):.4f}')
    print(f'  carrier baseline: {carrier_baseline:.3f} loops/100t')

    # cliff in speed
    spd_thresh, spd_gap, spd_n = cliff_threshold(speed)
    gh_thresh,  gh_gap,  gh_n  = cliff_threshold(gh)
    print(f'\n  Largest gap in speed:   threshold={spd_thresh:.4f}  gap={spd_gap:.4f}  '
          f'n_below={spd_n} ({spd_n/len(records)*100:.1f}%)')
    print(f'  Largest gap in gh_mean: threshold={gh_thresh:.4f}  gap={gh_gap:.4f}  '
          f'n_below={gh_n} ({gh_n/len(records)*100:.1f}%)')

    speed_committed = spd_n / len(records)
    print(f'  Fraction committed (speed < {spd_thresh:.3f}): {speed_committed:.3f}')

    # three-signal agreement
    if len(tails) == len(records):
        # committed by speed vs committed by tail
        tail_median = float(np.median(tails))
        committed_speed = speed < spd_thresh
        committed_tail  = tails < tail_median
        agreement = (committed_speed == committed_tail).mean()
        print(f'\n  Three-signal agreement (speed vs tail, median split): {agreement:.3f}')

    # carrier suppression in committed vs uncommitted
    if len(loops) > 10:
        # use speed threshold to split
        speed_for_carrier = np.array([r['speed'] for r in records
                                       if r['loops_carrier'] is not None])
        committed_mask = speed_for_carrier < spd_thresh
        loops_committed   = loops[committed_mask]
        loops_uncommitted = loops[~committed_mask]
        if len(loops_committed) > 5 and len(loops_uncommitted) > 5:
            print(f'\n  Carrier in committed:   {loops_committed.mean():.3f} loops/100t  '
                  f'(n={len(loops_committed)})')
            print(f'  Carrier in uncommitted: {loops_uncommitted.mean():.3f} loops/100t  '
                  f'(n={len(loops_uncommitted)})')
            print(f'  Suppression: {loops_uncommitted.mean() - loops_committed.mean():.3f}')

    return {
        'n': len(records),
        'speed_mean': float(speed.mean()),
        'speed_std':  float(speed.std()),
        'gh_mean_mean': float(gh.mean()),
        'gh_mean_std':  float(gh.std()),
        'speed_cliff_threshold': spd_thresh,
        'speed_cliff_gap': spd_gap,
        'gh_cliff_threshold': gh_thresh,
        'gh_cliff_gap': gh_gap,
        'carrier_baseline': carrier_baseline,
        'fraction_committed': float(speed_committed),
    }


def state_breakdown(records, model_name):
    """Per k4-state speed/gh/tail if state labels available."""
    labeled = [r for r in records if r.get('state_name')]
    if not labeled:
        print(f'\n  No k4 state labels for {model_name} — skipping state breakdown')
        return

    by_state = defaultdict(list)
    for r in labeled:
        by_state[r['state_name']].append(r)

    print(f'\n── State breakdown: {model_name} ────────────────────────────────────')
    print(f'  {"state":<20}  {"n":>4}  {"speed":>7}  {"gh_mean":>8}  {"loops":>7}  {"tail":>7}')
    print('  ' + '-' * 65)
    for state in ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']:
        recs = by_state.get(state, [])
        if not recs:
            continue
        sp = np.array([r['speed']   for r in recs])
        gh = np.array([r['gh_mean'] for r in recs])
        lp = np.array([r['loops100'] for r in recs])
        tm = np.array([r['mean_tail'] for r in recs if r['mean_tail'] is not None])
        tm_s = f'{tm.mean():.4f}' if len(tm) else '—'
        print(f'  {state:<20}  {len(recs):>4}  {sp.mean():>7.4f}  {gh.mean():>8.4f}  '
              f'{lp.mean():>7.3f}  {tm_s:>7}')


def refinement_breakdown(records, model_name):
    """Per-state breakdown of the four refined signals."""
    labeled = [r for r in records if r.get('state_name')]
    if not labeled:
        print(f'\n  No k4 labels for {model_name} — skipping refinement breakdown')
        return {}

    by_state = defaultdict(list)
    for r in labeled:
        by_state[r['state_name']].append(r)

    STATES = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']

    print(f'\n── Refinement signals: {model_name} — trajectory direction ─────────')
    print(f'  {"state":<20}  {"n":>4}  {"slope_H":>9}  {"entry_H":>9}  {"exit_H":>9}  {"Δ(ex-en)":>9}')
    print('  ' + '-' * 72)
    dir_results = {}
    for state in STATES:
        recs = by_state.get(state, [])
        if not recs:
            continue
        sl  = np.array([r['slope_H']  for r in recs])
        en  = np.array([r['entry_H']  for r in recs])
        ex  = np.array([r['exit_H']   for r in recs])
        delta = ex - en
        print(f'  {state:<20}  {len(recs):>4}  {sl.mean():>+9.4f}  '
              f'{en.mean():>9.4f}  {ex.mean():>9.4f}  {delta.mean():>+9.4f}')
        dir_results[state] = {'slope_H': float(sl.mean()), 'entry_H': float(en.mean()),
                               'exit_H': float(ex.mean()), 'delta_H': float(delta.mean())}

    print(f'\n── Refinement signals: {model_name} — d2H inflection structure ──────')
    print(f'  {"state":<20}  {"n":>4}  {"d2h/100t":>9}  {"spacing":>9}  {"ratio d2h/H":>12}')
    print('  ' + '-' * 65)
    d2h_results = {}
    for state in STATES:
        recs = by_state.get(state, [])
        if not recs:
            continue
        d2p  = np.array([r['d2h_per100'] for r in recs])
        lp   = np.array([r['loops100']   for r in recs])
        sp   = np.array([r['d2h_spacing'] for r in recs if not np.isnan(r['d2h_spacing'])])
        sp_s = f'{sp.mean():>9.2f}' if len(sp) else '        —'
        ratio = d2p.mean() / lp.mean() if lp.mean() > 0 else float('nan')
        print(f'  {state:<20}  {len(recs):>4}  {d2p.mean():>9.2f}  {sp_s}  {ratio:>12.3f}')
        d2h_results[state] = {'d2h_per100': float(d2p.mean()),
                               'd2h_spacing': float(sp.mean()) if len(sp) else None,
                               'd2h_to_H_ratio': float(ratio)}

    print(f'\n── Refinement signals: {model_name} — mean_lp vs gh_mean ───────────')
    print(f'  {"state":<20}  {"n":>4}  {"mean_lp":>9}  {"gh_mean":>9}  {"lp+gh":>9}  {"diverge":>9}')
    print('  ' + '-' * 72)
    lp_results = {}
    for state in STATES:
        recs = by_state.get(state, [])
        if not recs:
            continue
        mlp = np.array([r['mean_lp']  for r in recs])
        gh  = np.array([r['gh_mean']  for r in recs])
        # divergence: H and lp should be anti-correlated; residual = lp + gh (normalised)
        # lp is negative; gh is positive; committed = high |lp| + low gh
        diverge = mlp + gh   # near zero if they track perfectly; positive = flat but no leader
        print(f'  {state:<20}  {len(recs):>4}  {mlp.mean():>9.4f}  '
              f'{gh.mean():>9.4f}  {(mlp+gh).mean():>+9.4f}  {diverge.std():>9.4f}')
        lp_results[state] = {'mean_lp': float(mlp.mean()), 'lp_gh_sum': float((mlp+gh).mean())}

    return {'direction': dir_results, 'd2h': d2h_results, 'lp': lp_results}


K4_CENTROIDS = {
    'wired_tight':    0.214,
    'wired_prose':    0.405,
    'shallow_vacuum': 0.610,
    'deep_vacuum':    0.732,
}

def token_density_analysis(records, model_name):
    """Pool token-level gh(t) values and look for modes.

    Section means collapse oscillating trajectories to a single point.
    Token-level pooling reveals where the trajectory actually dwells —
    if attractors exist, density peaks should appear near basin centers.
    """
    # pool all token-level gh values
    all_gh = np.concatenate([r['gh_tokens'] for r in records])
    print(f'\n── Token-level gh density: {model_name} ────────────────────────────')
    print(f'  Total tokens pooled: {len(all_gh):,}')
    print(f'  gh(t):  mean={all_gh.mean():.4f}  SD={all_gh.std():.4f}  '
          f'p5={np.percentile(all_gh,5):.4f}  p95={np.percentile(all_gh,95):.4f}')

    # KDE on a fine grid
    lo, hi = np.percentile(all_gh, 0.5), np.percentile(all_gh, 99.5)
    grid   = np.linspace(lo, hi, 500)
    kde    = gaussian_kde(all_gh, bw_method=0.05)
    density = kde(grid)

    # find peaks
    peaks, props = find_peaks(density, prominence=density.max() * 0.05,
                              distance=10)
    print(f'\n  KDE peaks (prominence > 5% of max):')
    if len(peaks) == 0:
        print('    none — distribution is unimodal')
    else:
        for p in peaks:
            print(f'    gh = {grid[p]:.4f}   density = {density[p]:.4f}')

    # compare to k4 centroids
    print(f'\n  Nearest peak to each k4 centroid:')
    for state, cent in K4_CENTROIDS.items():
        if len(peaks) == 0:
            print(f'    {state:<20}  centroid={cent:.3f}  — no peaks')
            continue
        nearest_idx = peaks[np.argmin(np.abs(grid[peaks] - cent))]
        dist = abs(grid[nearest_idx] - cent)
        print(f'    {state:<20}  centroid={cent:.3f}  '
              f'nearest_peak={grid[nearest_idx]:.3f}  dist={dist:.3f}')

    # per-state token density if labels available
    labeled = [r for r in records if r.get('state_name')]
    if labeled:
        from collections import defaultdict
        by_state = defaultdict(list)
        for r in labeled:
            by_state[r['state_name']].extend(r['gh_tokens'])

        print(f'\n  Token-level gh(t) by k4 state (mean / SD / p50):')
        for state in ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']:
            tok = np.array(by_state.get(state, []))
            if len(tok) == 0:
                continue
            print(f'    {state:<20}  n={len(tok):>6,}  '
                  f'mean={tok.mean():.4f}  SD={tok.std():.4f}  '
                  f'p50={np.median(tok):.4f}')

    # dwell-time fraction in each k4 zone (using centroid midpoints as boundaries)
    cents = sorted(K4_CENTROIDS.values())
    bounds = [0] + [(cents[i] + cents[i+1]) / 2 for i in range(len(cents)-1)] + [2]
    state_names = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']
    print(f'\n  Dwell fraction by gh zone (token-level):')
    for i, name in enumerate(state_names):
        frac = ((all_gh >= bounds[i]) & (all_gh < bounds[i+1])).mean()
        print(f'    {name:<20}  {frac:.3f}  ({frac*100:.1f}%)')

    return {
        'n_tokens': int(len(all_gh)),
        'gh_mean': float(all_gh.mean()),
        'gh_std':  float(all_gh.std()),
        'n_kde_peaks': int(len(peaks)),
        'kde_peak_positions': [float(grid[p]) for p in peaks],
    }


# ── GPT-4o ────────────────────────────────────────────────────────────────────
gpt4o_records = build_corpus(
    sections_tail_path = ROOT / 'sections/sections_tail.jsonl',
    raw_data_dir       = ROOT / 'data/raw',
    carrier_path       = ROOT / 'experiments/01_carrier_freq/results.jsonl',
    model_name         = 'gpt-4o',
)

# Add k4 state labels from sections_k4
k4_map = {}
with open(ROOT / 'sections/sections_k4.jsonl') as f:
    for line in f:
        r = json.loads(line)
        if r.get('state_name'):
            k4_map[(r['uid'], r.get('section_idx', r.get('start')))] = r['state_name']

for rec in gpt4o_records:
    key = (rec['uid'], rec['section_idx'])
    if key in k4_map:
        rec['state_name'] = k4_map[key]

gpt4o_stats      = cliff_analysis(gpt4o_records, 'gpt-4o')
state_breakdown(gpt4o_records, 'gpt-4o')
gpt4o_density    = token_density_analysis(gpt4o_records, 'gpt-4o')
gpt4o_refinement = refinement_breakdown(gpt4o_records, 'gpt-4o')

# ── Flash ─────────────────────────────────────────────────────────────────────
flash_records = build_corpus(
    sections_tail_path = ROOT / 'sections/sections_flash_tail.jsonl',
    raw_data_dir       = ROOT / 'data/raw_flash',
    carrier_path       = ROOT / 'experiments/01_carrier_freq/results_flash.jsonl',
    model_name         = 'gemini-2.5-flash',
)

flash_stats      = cliff_analysis(flash_records, 'gemini-2.5-flash')
state_breakdown(flash_records, 'gemini-2.5-flash')
flash_density    = token_density_analysis(flash_records, 'gemini-2.5-flash')
flash_refinement = refinement_breakdown(flash_records, 'gemini-2.5-flash')

# ── Cross-model cliff comparison ──────────────────────────────────────────────
print('\n── Cross-model cliff comparison ─────────────────────────────────────────')
print(f'  {"metric":<30}  {"gpt-4o":>10}  {"flash":>10}  {"delta":>8}')
print('  ' + '-' * 65)
for key, label in [
    ('speed_cliff_threshold',  'speed cliff threshold'),
    ('gh_cliff_threshold',     'gh_mean cliff threshold'),
    ('speed_cliff_gap',        'speed cliff gap size'),
    ('carrier_baseline',       'carrier baseline loops/100t'),
    ('fraction_committed',     'fraction committed'),
]:
    gv = gpt4o_stats.get(key, float('nan'))
    fv = flash_stats.get(key, float('nan'))
    print(f'  {label:<30}  {gv:>10.4f}  {fv:>10.4f}  {fv-gv:>+8.4f}')

# ── Save results ──────────────────────────────────────────────────────────────
results = {
    'gpt4o': gpt4o_stats,
    'flash': flash_stats,
    'n_gpt4o_sections': len(gpt4o_records),
    'n_flash_sections': len(flash_records),
    'gpt4o_density':     gpt4o_density,
    'flash_density':     flash_density,
    'gpt4o_refinement':  gpt4o_refinement,
    'flash_refinement':  flash_refinement,
}
RES.write_text(json.dumps(results, indent=2))
print(f'\nResults written: {RES}')
print('\nReference: P2 cliff — ghost vs native deficit gap ≈ 7.03 on extended world')
print('           Committed carrier suppression: ~2.7 vs ~3.0 (GPT-4o), ~2.5 vs ~3.15 (Flash)')
