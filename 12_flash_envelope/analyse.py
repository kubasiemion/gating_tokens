"""
analyse.py — Flash uncommitted excursion amplitude growth
experiments/12_flash_envelope/

Tests whether successive uncommitted parks within a Flash response show
monotonically increasing mean_gh (growing excursion amplitude) while the
committed floor remains stable.

Usage:
    cd classifier
    python experiments/12_flash_envelope/analyse.py
    python experiments/12_flash_envelope/analyse.py --min-u-parks 2
    python experiments/12_flash_envelope/analyse.py --plot
"""

import argparse, json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks

HERE     = Path(__file__).parent
RAW      = HERE.parent / 'diagnostic' / 'raw_flash'
RESULTS  = HERE / 'results.json'

# Signal parameters — must match run.py
SIGMA_H   = 4;    SIGMA_GH = 16.65;  T_C = 33.3
SG_WINDOW = 11;   SG_ORDER = 3;      PROMINENCE = 0.05
THETA     = 0.50; MIN_RUN  = 15


# ── Signal pipeline (mirrored from diagnostic/run.py) ────────────────────────

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def compute_gh(top_lps):
    H_raw = np.array([token_entropy(t) for t in top_lps])
    H_s   = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    gh    = gaussian_filter1d(H_s,   sigma=SIGMA_GH)
    return gh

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

def park_events(gh):
    binary = (gh >= THETA).astype(int)
    runs   = _merge_short(_rle(binary), MIN_RUN)
    evs = []
    for val, s, e in runs:
        seg = gh[s:e]; dur = e - s
        evs.append({
            'zone':     'U' if val == 1 else 'C',
            'start':    int(s), 'end': int(e), 'duration': int(dur),
            'mean_gh':  float(seg.mean()),
            'min_gh':   float(seg.min()),
            'max_gh':   float(seg.max()),
            'gh_sd':    float(seg.std()),
        })
    return evs


# ── Envelope analysis ─────────────────────────────────────────────────────────

def analyse_run(top_lps):
    gh   = compute_gh(top_lps)
    evs  = park_events(gh)
    u_parks = [e for e in evs if e['zone'] == 'U']
    c_parks = [e for e in evs if e['zone'] == 'C']

    result = {
        'n_parks_total': len(evs),
        'n_u_parks':     len(u_parks),
        'n_c_parks':     len(c_parks),
        'u_mean_gh_seq': [p['mean_gh'] for p in u_parks],
        'c_min_gh_seq':  [p['min_gh']  for p in c_parks],
    }

    if len(u_parks) >= 2:
        seq = result['u_mean_gh_seq']
        diffs = np.diff(seq)
        result['monotone_increasing'] = bool(np.all(diffs > 0))
        result['monotone_decreasing'] = bool(np.all(diffs < 0))
        result['amplitude_slope'] = float(
            np.polyfit(np.arange(len(seq), dtype=float), seq, 1)[0]
        )
        result['n_positive_steps'] = int((diffs > 0).sum())
        result['n_steps']          = int(len(diffs))

    if len(c_parks) >= 1:
        mins = result['c_min_gh_seq']
        result['committed_floor_mean'] = float(np.mean(mins))
        result['committed_floor_sd']   = float(np.std(mins))

    return result


# ── Load and aggregate ────────────────────────────────────────────────────────

def load_runs():
    files = sorted(RAW.glob('*.json'))
    if not files:
        print(f'No files in {RAW}'); sys.exit(1)

    by_prompt = {}
    for f in files:
        data = json.loads(f.read_text())
        pid  = data['prompt_id']
        if pid not in by_prompt:
            by_prompt[pid] = []
        by_prompt[pid].append(data)
    return by_prompt


def aggregate(by_prompt, min_u_parks):
    summary = {}
    for pid, runs in sorted(by_prompt.items()):
        analyses = [analyse_run(r['top_lps']) for r in runs]
        informative = [a for a in analyses if a['n_u_parks'] >= min_u_parks]

        entry = {
            'n_runs':            len(runs),
            'n_informative':     len(informative),
            'u_park_counts':     [a['n_u_parks'] for a in analyses],
        }

        if informative:
            mono_rate = np.mean([a.get('monotone_increasing', False) for a in informative])
            slopes    = [a['amplitude_slope'] for a in informative if 'amplitude_slope' in a]
            floors    = [a['committed_floor_mean'] for a in informative
                         if 'committed_floor_mean' in a]
            floor_sds = [a['committed_floor_sd']   for a in informative
                         if 'committed_floor_sd'   in a]
            pos_frac  = [a['n_positive_steps'] / a['n_steps']
                         for a in informative if 'n_steps' in a]

            entry.update({
                'mono_rate':          float(mono_rate),
                'mean_amplitude_slope': float(np.mean(slopes)) if slopes else None,
                'mean_positive_step_frac': float(np.mean(pos_frac)) if pos_frac else None,
                'committed_floor_mean': float(np.mean(floors)) if floors else None,
                'committed_floor_sd':   float(np.mean(floor_sds)) if floor_sds else None,
                'u_seq_examples':     [a['u_mean_gh_seq'] for a in informative[:3]],
            })

        summary[pid] = entry
    return summary


# ── Report ────────────────────────────────────────────────────────────────────

def print_report(summary, min_u_parks):
    total_informative = sum(v['n_informative'] for v in summary.values())
    print(f'\n{"═"*82}')
    print(f'Flash envelope conjecture  (≥{min_u_parks} U parks per run)')
    print(f'{"═"*82}')
    print(f'  {"prompt":<22} {"n_runs":>6} {"inform":>6} {"mono%":>6} '
          f'{"slope":>8} {"pos_step%":>9} {"C_floor":>8} {"C_sd":>7}')
    print(f'  {"─"*22} {"─"*6} {"─"*6} {"─"*6} {"─"*8} {"─"*9} {"─"*8} {"─"*7}')

    for pid, e in summary.items():
        if e['n_informative'] == 0:
            print(f'  {pid:<22} {e["n_runs"]:>6}   {"—":>5}')
            continue
        print(f'  {pid:<22} {e["n_runs"]:>6} {e["n_informative"]:>6} '
              f'{e["mono_rate"]*100:>5.0f}% '
              f'{e.get("mean_amplitude_slope", 0):>8.5f} '
              f'{(e.get("mean_positive_step_frac",0) or 0)*100:>8.0f}% '
              f'{e.get("committed_floor_mean", 0):>8.4f} '
              f'{e.get("committed_floor_sd",  0):>7.4f}')

    print(f'\n  Total informative runs: {total_informative}')

    # Summary verdict
    informative_entries = [e for e in summary.values() if e['n_informative'] >= 3]
    if informative_entries:
        overall_mono = np.mean([e['mono_rate'] for e in informative_entries])
        overall_slope = np.mean([e['mean_amplitude_slope'] for e in informative_entries
                                 if e.get('mean_amplitude_slope') is not None])
        print(f'\n  Overall mono_rate (prompts with ≥3 informative runs): '
              f'{overall_mono*100:.0f}%')
        print(f'  Mean amplitude slope: {overall_slope:.5f}')
        if overall_mono > 0.7:
            print('  → Conjecture supported: majority of multi-U runs show monotone growth')
        elif overall_mono < 0.4:
            print('  → Conjecture not supported: excursions are not systematically ordered')
        else:
            print('  → Mixed: no clear trend')

    # U-sequence examples
    print(f'\n{"═"*82}')
    print('U-park mean_gh sequences (first 3 informative runs per prompt)')
    print(f'{"═"*82}')
    for pid, e in summary.items():
        if not e.get('u_seq_examples'):
            continue
        print(f'\n  {pid}:')
        for i, seq in enumerate(e['u_seq_examples']):
            arrow = ' → '.join(f'{v:.3f}' for v in seq)
            trend = '↑' if all(seq[j] < seq[j+1] for j in range(len(seq)-1)) else \
                    '↓' if all(seq[j] > seq[j+1] for j in range(len(seq)-1)) else '~'
            print(f'    run {i}: [{arrow}]  {trend}')


def maybe_plot(summary):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not available — skipping plot'); return

    informative = {pid: e for pid, e in summary.items()
                   if e.get('u_seq_examples')}
    if not informative:
        print('No informative runs to plot'); return

    fig, axes = plt.subplots(1, len(informative), figsize=(4*len(informative), 4),
                             sharey=True)
    if len(informative) == 1:
        axes = [axes]

    for ax, (pid, e) in zip(axes, informative.items()):
        for i, seq in enumerate(e.get('u_seq_examples', [])):
            ax.plot(range(len(seq)), seq, 'o-', label=f'run {i}', alpha=0.7)
        ax.axhline(THETA, color='k', linestyle='--', linewidth=0.8, alpha=0.4)
        if e.get('committed_floor_mean') is not None:
            ax.axhline(e['committed_floor_mean'], color='b', linestyle=':',
                       linewidth=0.8, alpha=0.5, label='C floor')
        ax.set_title(pid, fontsize=9)
        ax.set_xlabel('U-park index')
        ax.set_ylabel('mean_gh')
        ax.legend(fontsize=7)

    fig.suptitle('Flash: uncommitted park mean_gh by excursion index', fontsize=11)
    plt.tight_layout()
    out = HERE / 'envelope_plot.png'
    plt.savefig(out, dpi=150)
    print(f'Plot saved: {out}')


# ── Main ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument('--min-u-parks', type=int, default=2,
                    help='Minimum number of U parks per run to be informative (default 2)')
parser.add_argument('--plot', action='store_true')
args = parser.parse_args()

by_prompt = load_runs()
summary   = aggregate(by_prompt, args.min_u_parks)

print_report(summary, args.min_u_parks)

RESULTS.write_text(json.dumps(summary, indent=2))
print(f'\nResults written: {RESULTS}')

if args.plot:
    maybe_plot(summary)
