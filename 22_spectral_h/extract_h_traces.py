"""
Experiment 22: Spectral features of H(t) correlated with existing signals.

Handles two log schemas:

  compare schema  (classify_compare_log.jsonl)
    entry['responses'][model]['top_logprobs']  — 5-element lists per token
    signals: full_synth_label (bullshit/reasoning), full_synth_prob, features.*

  orbital schema  (classify_orbital_flash_log.jsonl)
    entry['top_lps']                           — 5-element lists per token
    signals: committed_fraction, loops100, n_crossings, deepest_gh, peak_gh,
             mean_tail, mean_speed

Run from repo root (classifier/):
  python experiments/22_spectral_h/extract_h_traces.py \
    --logs classify_compare_log.jsonl classify_orbital_flash_log.jsonl \
    --out runs/spectral_h/features.tsv \
    --min_tokens 80

Dependencies: numpy scipy matplotlib (all standard)
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.optimize import curve_fit
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

NAN = float('nan')


# ── H(t) from top-5 logprobs ─────────────────────────────────────────────────

def compute_H(top_logprobs: list) -> np.ndarray:
    """H(t) from list of 5-element log-probability lists."""
    lps = np.array(top_logprobs, dtype=float)          # (T, 5)
    probs = np.exp(lps)
    probs /= probs.sum(axis=1, keepdims=True)
    return -(probs * np.log(probs + 1e-12)).sum(axis=1) # (T,)


# ── spectral features ─────────────────────────────────────────────────────────

def spectral_features(H: np.ndarray, detrend: bool = True):
    """
    Extract carrier_power, low_freq_power, spectral_entropy, carrier_bandwidth,
    and carrier_freq from H(t).

    All frequencies in cycles per 100 tokens.
    Returns dict; carrier_bandwidth is NaN if no clear peak found.
    """
    T = len(H)
    t = np.arange(T)

    H_work = H.copy()
    if detrend:
        coeffs = np.polyfit(t, H_work, 2)
        H_work -= np.polyval(coeffs, t)

    power = np.abs(rfft(H_work))**2
    freqs_per_token = rfftfreq(T)               # cycles/token
    freqs = freqs_per_token * 100               # cycles/100t

    # exclude DC
    mask = freqs > 0
    f = freqs[mask]
    p = power[mask]

    # band masks
    carrier_mask = (f >= 2.0) & (f <= 6.0)
    low_mask     = (f >  0.0) & (f <  1.0)

    carrier_power  = float(p[carrier_mask].mean()) if carrier_mask.any() else 0.0
    low_freq_power = float(p[low_mask].mean())     if low_mask.any()     else 0.0

    # spectral entropy (over all non-DC bins)
    p_norm = p / (p.sum() + 1e-12)
    spectral_entropy = float(-(p_norm * np.log(p_norm + 1e-12)).sum())

    # carrier frequency (peak in 1.5–8 cycles/100t)
    search_mask = (f >= 1.5) & (f <= 8.0)
    if search_mask.any():
        peak_idx = np.argmax(p[search_mask])
        carrier_freq = float(f[search_mask][peak_idx])
    else:
        carrier_freq = NAN

    # carrier bandwidth via Gaussian fit around peak
    carrier_bandwidth = NAN
    if search_mask.any() and not np.isnan(carrier_freq):
        f_s = f[search_mask]
        p_s = p[search_mask]
        peak_power = p_s.max()
        if peak_power > 2.0 * p_s.mean():      # only fit if peak is clear
            try:
                def gaussian(x, amp, mu, sigma):
                    return amp * np.exp(-0.5 * ((x - mu) / sigma)**2)
                p0 = [peak_power, carrier_freq, 1.0]
                popt, _ = curve_fit(gaussian, f_s, p_s, p0=p0,
                                    bounds=([0, 1.5, 0.1], [np.inf, 8.0, 5.0]),
                                    maxfev=2000)
                carrier_bandwidth = float(2.355 * abs(popt[2]))  # FWHM
            except Exception:
                pass

    return {
        'carrier_power':    carrier_power,
        'low_freq_power':   low_freq_power,
        'spectral_entropy': spectral_entropy,
        'carrier_freq':     carrier_freq,
        'carrier_bandwidth': carrier_bandwidth,
    }


# ── log reader ────────────────────────────────────────────────────────────────

def iter_entries(log_paths: list[str], min_tokens: int):
    """
    Yield (entry_id, model, meta_dict) for every response with
    n_tokens >= min_tokens and top_logprobs available.

    Handles two schemas:
      compare  — entry has 'responses' dict; top_logprobs key; label fields
      orbital  — flat entry; 'top_lps' key; orbital signal fields
    """
    entry_id = 0
    for log_path in log_paths:
        source = Path(log_path).stem
        with open(log_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if 'responses' in entry:
                    # ── compare schema ──────────────────────────────────────
                    for model, resp in entry['responses'].items():
                        n_tok = resp.get('n_tokens', 0)
                        tl = resp.get('top_logprobs')
                        if not tl or n_tok < min_tokens:
                            continue
                        yield entry_id, model, {
                            'source':             source,
                            'model':              model,
                            'n_tokens':           n_tok,
                            'regime':             resp.get('full_synth_label', ''),
                            'regime_prob':        resp.get('full_synth_prob', NAN),
                            'committed_fraction': NAN,
                            'loops100':           NAN,
                            'n_crossings':        NAN,
                            'deepest_gh':         NAN,
                            'peak_gh':            NAN,
                            'mean_tail':          NAN,
                            'top_logprobs':       tl,
                        }

                else:
                    # ── orbital schema ──────────────────────────────────────
                    n_tok = entry.get('n_tokens', 0)
                    tl = entry.get('top_lps')
                    if not tl or n_tok < min_tokens:
                        continue
                    model = entry.get('model', '')
                    yield entry_id, model, {
                        'source':             source,
                        'model':              model,
                        'n_tokens':           n_tok,
                        'regime':             '',
                        'regime_prob':        NAN,
                        'committed_fraction': float(entry.get('committed_fraction', NAN)),
                        'loops100':           float(entry.get('loops100', NAN)),
                        'n_crossings':        float(entry.get('n_crossings', NAN)),
                        'deepest_gh':         float(entry.get('deepest_gh', NAN)),
                        'peak_gh':            float(entry.get('peak_gh', NAN)),
                        'mean_tail':          float(entry.get('mean_tail', NAN)),
                        'top_logprobs':       tl,
                    }

                entry_id += 1


# ── correlation summary ───────────────────────────────────────────────────────

def print_correlations(rows: list[dict], out_path: Path):
    spectral_keys = ['carrier_power', 'low_freq_power',
                     'spectral_entropy', 'carrier_bandwidth']
    # all candidate correlation targets; only those with >=20 shared finite
    # values will appear in the table
    existing_keys = ['mean_H', 'std_H', 'carrier_freq',
                     'committed_fraction', 'loops100', 'n_crossings',
                     'deepest_gh', 'peak_gh', 'mean_tail']

    def col_finite(key):
        """Return (values, row-indices) for rows where key is finite."""
        vals, ids = [], []
        for i, r in enumerate(rows):
            v = r.get(key)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                vals.append(float(v))
                ids.append(i)
        return np.array(vals), ids

    # determine which existing_keys have enough data
    active_ek = [k for k in existing_keys if len(col_finite(k)[0]) >= 20]

    lines = ['=== Spearman correlations (spectral vs existing signals) ===\n']
    lines.append(f"{'':22s}" + ''.join(f'{k:>22s}' for k in active_ek))

    all_r = []
    for sk in spectral_keys:
        sv, si = col_finite(sk)
        line = f'{sk:22s}'
        for ek in active_ek:
            shared = [i for i in si
                      if not (isinstance(rows[i].get(ek), float)
                              and np.isnan(rows[i].get(ek, NAN)))]
            if len(shared) < 20:
                line += f'{"n/a":>22s}'
                continue
            sv_sh = np.array([rows[i][sk] for i in shared])
            ev_sh = np.array([rows[i][ek] for i in shared])
            r, p = spearmanr(sv_sh, ev_sh)
            sig = '**' if p < 0.01 else ('*' if p < 0.05 else '')
            line += f'{r:+.3f}{sig:>3s}             '
            all_r.append(abs(r))
        lines.append(line)

    lines.append('\n** p<0.01   * p<0.05')
    lines.append(f'\nN rows total: {len(rows)}')

    # per-source counts
    from collections import Counter
    src_counts = Counter(r['source'] for r in rows)
    for src, n in sorted(src_counts.items()):
        lines.append(f'  {src}: {n}')

    max_r = max(all_r) if all_r else 0.0
    if max_r > 0.8:
        verdict = f'REDUNDANT: max |r| = {max_r:.3f} — spectral features dominated by existing signals'
    elif max_r > 0.5:
        verdict = f'PARTIAL: max |r| = {max_r:.3f} — some shared variance, some new signal'
    else:
        verdict = f'INDEPENDENT: max |r| = {max_r:.3f} — spectral features carry new information'
    lines.append(f'\nVerdict: {verdict}')

    text = '\n'.join(lines)
    print(text)
    out_path.write_text(text)


# ── plot ──────────────────────────────────────────────────────────────────────

def make_scatter(rows: list[dict], out_path: Path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        # colour by regime (compare) or source (orbital, no regime label)
        regime_palette = {
            'bullshit':       '#b2182b',
            'reasoning':      '#2166ac',
            'wired_tight':    '#2166ac',
            'wired_prose':    '#67a9cf',
            'shallow_vacuum': '#fddbc7',
            'deep_vacuum':    '#ef8a62',
            '':               '#999999',
        }

        def color(row):
            return regime_palette.get(row.get('regime', ''), '#999999')

        panels = [
            ('mean_H',            'spectral_entropy',   'Spectral entropy vs mean H'),
            ('mean_H',            'carrier_power',      'Carrier power vs mean H'),
            ('committed_fraction','spectral_entropy',   'Spectral entropy vs committed_fraction'),
            ('loops100',          'carrier_freq',       'Carrier freq vs loops100'),
            ('committed_fraction','carrier_power',      'Carrier power vs committed_fraction'),
            ('mean_H',            'carrier_bandwidth',  'Carrier bandwidth vs mean H'),
        ]

        fig, axes = plt.subplots(2, 3, figsize=(14, 9))

        for ax, (xk, yk, title) in zip(axes.flat, panels):
            plotted = 0
            for r in rows:
                if _finite(r, xk) and _finite(r, yk):
                    ax.scatter(r[xk], r[yk], s=8, alpha=0.5, color=color(r))
                    plotted += 1
            ax.set_xlabel(xk, fontsize=8)
            ax.set_ylabel(yk, fontsize=8)
            ax.set_title(f'{title} (n={plotted})', fontsize=8)

        handles = [plt.Line2D([0],[0], marker='o', color='w',
                               markerfacecolor=c, markersize=6, label=k)
                   for k, c in regime_palette.items() if k]
        fig.legend(handles=handles, loc='lower center',
                   ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=[0, 0.05, 1, 1])
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'Scatter saved to {out_path}')
    except Exception as e:
        print(f'Plot skipped: {e}')


def _finite(row, key):
    v = row.get(key)
    return v is not None and not (isinstance(v, float) and np.isnan(v))


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logs', nargs='+',
                    default=['classify_compare_log.jsonl',
                             'classify_orbital_flash_log.jsonl'])
    ap.add_argument('--out',        default='runs/spectral_h/features.tsv')
    ap.add_argument('--min_tokens', type=int, default=80)
    ap.add_argument('--no_detrend', action='store_true',
                    help='Skip polynomial detrend (tests C2 — low-freq arc power)')
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    detrend = not args.no_detrend

    print(f"Reading logs: {args.logs}")
    print(f"min_tokens={args.min_tokens}, detrend={detrend}")

    fieldnames = [
        'entry_id', 'source', 'model', 'n_tokens', 'regime', 'regime_prob',
        'mean_H', 'std_H',
        'committed_fraction', 'loops100', 'n_crossings',
        'deepest_gh', 'peak_gh', 'mean_tail',
        'carrier_power', 'low_freq_power', 'spectral_entropy',
        'carrier_freq', 'carrier_bandwidth',
    ]

    rows = []
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t',
                           extrasaction='ignore')
        w.writeheader()

        for entry_id, model, meta in iter_entries(args.logs, args.min_tokens):
            H = compute_H(meta.pop('top_logprobs'))
            sf = spectral_features(H, detrend=detrend)
            row = {
                'entry_id': entry_id,
                **meta,
                'mean_H': float(H.mean()),
                'std_H':  float(H.std()),
                **sf,
            }
            w.writerow(row)
            rows.append(row)

    print(f"\n{len(rows)} rows written to {out_path}")

    if rows:
        print_correlations(rows, out_path.parent / 'correlations.txt')
        make_scatter(rows, out_path.parent / 'scatter.png')


if __name__ == '__main__':
    main()
