#!/usr/bin/env python3
"""
Experiment 18 — Language gradient re-analysis with gate-density tooling.

Re-examines the crosslingual carrier frequency results (exp 01) through
the gate-token point process framework (exp 16-17).

New questions vs the original loops100 analysis:
  1. Does Otsu gate-fraction vary by language?
     JA/ZH pack more semantics per token — fewer gate-tokens predicted.
  2. Does the carrier period from FFT(g_otsu) reproduce the old ~32-token result?
  3. Do tail-mass statistics differ by language?

Data: existing harvests — no new API calls.
  EN/FR/DE : experiments/01_carrier_freq/02_crosslingual/responses_crosslingual.jsonl
  JA       : experiments/01_carrier_freq/06_japanese_orbit/responses_japanese.jsonl
  ZH       : experiments/01_carrier_freq/07_chinese_orbit/responses_chinese.jsonl
  PL (+EN/FR/DE/JA/ZH) : experiments/01_carrier_freq/09_n78_orbit/responses_n78.jsonl

Usage:
    cd classifier
    python experiments/18_language_gradient/language_gradient.py
    python experiments/18_language_gradient/language_gradient.py --plot
    python experiments/18_language_gradient/language_gradient.py --n-shuffle 50
"""

import json, argparse, math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import pearsonr, kruskal
import matplotlib.pyplot as plt
from pathlib import Path

# ── constants ─────────────────────────────────────────────────────────────────
BASE = Path(__file__).parents[2]
SOURCE_FILES_FULL = [
    BASE / 'experiments/01_carrier_freq/02_crosslingual/responses_crosslingual.jsonl',
    BASE / 'experiments/01_carrier_freq/06_japanese_orbit/responses_japanese.jsonl',
    BASE / 'experiments/01_carrier_freq/07_chinese_orbit/responses_chinese.jsonl',
    BASE / 'experiments/01_carrier_freq/09_n78_orbit/responses_n78.jsonl',
]
SOURCE_FILES_N78 = [
    BASE / 'experiments/01_carrier_freq/09_n78_orbit/responses_n78.jsonl',
]
SOURCE_FILES = SOURCE_FILES_N78

LANGUAGES    = ['en', 'fr', 'de', 'ja', 'zh', 'pl']
LANG_LABEL   = {'en': 'EN', 'fr': 'FR', 'de': 'DE', 'ja': 'JA', 'zh': 'ZH', 'pl': 'PL'}
LANG_COLOR   = {'en': 'steelblue', 'fr': 'seagreen', 'de': 'goldenrod',
                'ja': 'crimson',   'zh': 'mediumpurple', 'pl': 'darkorange'}

SIGMA_H      = 4
F_LO, F_HI  = 0.015, 0.055
N_SHUFFLE    = 200
MIN_TOKENS   = 80
TARGET_MODEL = 'gpt-4o'


# ── signal ────────────────────────────────────────────────────────────────────
def token_entropy(top_lps):
    lps = np.array(top_lps, dtype=float)
    lse = lps[0] + math.log(sum(math.exp(lp - lps[0]) for lp in lps))
    ps  = np.exp(lps - lse)
    return float(-np.sum(ps * np.log(ps + 1e-12)))

def tail_mass(top_lps):
    return max(0.0, 1.0 - sum(math.exp(float(lp)) for lp in top_lps))

def signals(entry):
    tl  = entry['top_logprobs']
    h   = np.array([token_entropy(t) for t in tl])
    tm  = np.array([tail_mass(t)     for t in tl])
    return h, tm

def h_smooth(h):
    return gaussian_filter1d(h.astype(float), SIGMA_H)


# ── spectral ──────────────────────────────────────────────────────────────────
def psd_metrics(signal):
    N     = len(signal)
    freqs = np.fft.rfftfreq(N)
    psd   = np.abs(np.fft.rfft(signal - signal.mean()))**2 / N
    mask  = (freqs >= F_LO) & (freqs <= F_HI)
    if not mask.any():
        return freqs, psd, 0.0, 0.0
    band = float(psd[mask].mean())
    peak = float(freqs[mask][np.argmax(psd[mask])])
    return freqs, psd, band, peak

def psd_shape_r(psd1, psd2, freqs, f_max=0.12):
    mask = freqs <= f_max
    p1, p2 = psd1[mask], psd2[mask]
    if p1.std() < 1e-12 or p2.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(p1, p2)[0, 1])


# ── thresholding ──────────────────────────────────────────────────────────────
def otsu_threshold(h):
    counts, edges = np.histogram(h, bins=256)
    centres = (edges[:-1] + edges[1:]) / 2.0
    w       = counts / float(counts.sum())
    w_cum   = np.cumsum(w)
    mu_cum  = np.cumsum(w * centres)
    mu_tot  = mu_cum[-1]
    w0  = w_cum[:-1]
    w1  = 1.0 - w0
    mu0 = np.where(w0 > 1e-9, mu_cum[:-1] / w0, 0.0)
    mu1 = np.where(w1 > 1e-9, (mu_tot - mu_cum[:-1]) / w1, 0.0)
    var = w0 * w1 * (mu0 - mu1) ** 2
    return float(centres[np.argmax(var)])


# ── per-entry analysis ────────────────────────────────────────────────────────
def analyse(h, tm, rng, n_shuffle=N_SHUFFLE):
    hs = h_smooth(h)
    freqs, psd_orig, s_orig, f_orig = psd_metrics(hs)

    s_shuf = np.array([psd_metrics(h_smooth(rng.permutation(h)))[2]
                       for _ in range(n_shuffle)])
    z = float((s_orig - s_shuf.mean()) / (s_shuf.std() + 1e-12))

    theta          = otsu_threshold(h)
    g              = (h > theta).astype(float)
    _, psd_g, s_g, f_g = psd_metrics(g)
    r_shape        = psd_shape_r(psd_orig, psd_g, freqs)

    safe_period = lambda f: 1.0 / f if f > 1e-9 else float('nan')

    gate_mask = g.astype(bool)
    h_gate    = float(h[gate_mask].mean()) if gate_mask.any() else float('nan')
    h_tick    = float(h[~gate_mask].mean()) if (~gate_mask).any() else float('nan')

    return dict(
        z            = z,
        s_orig       = s_orig,
        f_orig       = f_orig,
        period_orig  = safe_period(f_orig),
        gate_frac    = float(g.mean()),
        theta_otsu   = theta,
        s_otsu       = s_g,
        f_otsu       = f_g,
        period_otsu  = safe_period(f_g),
        r_shape      = r_shape,
        h_mean       = float(h.mean()),
        h_gate       = h_gate,
        h_tick       = h_tick,
        tm_mean      = float(tm.mean()),
        tm_patch_frac= float((tm > 0.02).mean()),
    )


# ── data loading ──────────────────────────────────────────────────────────────
def load_entries(min_tokens, model):
    entries = []
    for path in SOURCE_FILES:
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                if (d.get('model', '').startswith(model)
                        and d.get('n_tokens', 0) >= min_tokens
                        and d.get('top_logprobs')
                        and d.get('language', '').lower() in LANGUAGES):
                    entries.append(d)
    return entries


# ── plotting ──────────────────────────────────────────────────────────────────
def plot_results(by_lang, out_dir):
    metrics = [
        ('gate_frac',   'Otsu gate-fraction',        'fraction'),
        ('h_gate',      'H at gate-tokens',           'H (nats)'),
        ('h_tick',      'H at tick-tokens',           'H (nats)'),
        ('period_orig', 'Carrier period — H_s FFT',  'tokens'),
        ('tm_mean',     'Mean tail mass',             'TM'),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(17, 4.2))
    fig.suptitle(
        'Language gradient — gate-density re-analysis  (GPT-4o, exp 18)',
        fontsize=10)

    for ax, (key, title, ylabel) in zip(axes, metrics):
        for pos, lang in enumerate(LANGUAGES):
            vals = [r[key] for r in by_lang[lang]
                    if not math.isnan(r.get(key, float('nan')))]
            if not vals:
                continue
            parts = ax.violinplot([vals], positions=[pos],
                                  showmedians=True, showextrema=False)
            for pc in parts['bodies']:
                pc.set_facecolor(LANG_COLOR[lang])
                pc.set_alpha(0.65)
            parts['cmedians'].set_color('black')
            ax.scatter([pos + np.random.uniform(-0.07, 0.07)
                        for _ in vals], vals,
                       color=LANG_COLOR[lang], s=7, alpha=0.5, zorder=3)

        ax.set_xticks(range(len(LANGUAGES)))
        ax.set_xticklabels([LANG_LABEL[l] for l in LANGUAGES], fontsize=9)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=8)

    plt.tight_layout()
    out = out_dir / 'language_gradient.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f'plot → {out}')
    plt.close()


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plot',       action='store_true')
    ap.add_argument('--min-tokens', type=int, default=MIN_TOKENS)
    ap.add_argument('--n-shuffle',  type=int, default=N_SHUFFLE)
    ap.add_argument('--model',      default=TARGET_MODEL)
    args = ap.parse_args()

    entries = load_entries(args.min_tokens, args.model)
    print(f'loaded {len(entries)} entries  '
          f'(model={args.model}, n_tokens≥{args.min_tokens})\n')

    rng     = np.random.default_rng(42)
    by_lang = {l: [] for l in LANGUAGES}

    hdr = (f"{'lang':>4}  {'n':>5}  {'z':>6}  "
           f"{'gate%':>6}  {'H_gate':>7}  {'H_tick':>7}  "
           f"{'T_orig':>7}  {'r_shp':>5}  {'tm_mean':>7}")
    print(hdr)
    print('─' * len(hdr))

    for e in entries:
        lang = e.get('language', '?').lower()
        h, tm = signals(e)
        r = analyse(h, tm, rng, n_shuffle=args.n_shuffle)
        by_lang[lang].append(r)
        sig  = '*' if r['z'] > 2 else ' '
        T_o  = f"{r['period_orig']:7.1f}" if not math.isnan(r['period_orig']) else '    nan'
        hg   = f"{r['h_gate']:7.4f}" if not math.isnan(r['h_gate']) else '    nan'
        ht   = f"{r['h_tick']:7.4f}" if not math.isnan(r['h_tick']) else '    nan'
        print(f"{lang.upper():>4}  {e['n_tokens']:>5}  "
              f"{r['z']:6.2f}{sig}  "
              f"{r['gate_frac']*100:6.1f}%  {hg}  {ht}  "
              f"{T_o}  "
              f"{r['r_shape']:5.2f}  {r['tm_mean']:7.4f}")

    # ── per-language summary ──────────────────────────────────────────────────
    print()
    print('── per-language summary ──────────────────────────────────────────────')
    hdr2 = (f"{'lang':>4}  {'n':>4}  {'z̄±σ':>10}  {'sig%':>5}  "
            f"{'gate%':>10}  {'H_gate':>9}  {'H_tick':>9}  "
            f"{'T_orig':>11}  {'r_shp':>6}  {'tm_mean':>8}")
    print(hdr2)
    print('─' * len(hdr2))

    lang_gate_fracs = {}
    for lang in LANGUAGES:
        rs = by_lang[lang]
        if not rs:
            continue
        def arr(key):
            return np.array([r[key] for r in rs
                             if not math.isnan(r.get(key, float('nan')))])
        zs    = arr('z')
        gf    = arr('gate_frac')
        hg    = arr('h_gate')
        ht    = arr('h_tick')
        to    = arr('period_orig')
        rsh   = arr('r_shape')
        tm    = arr('tm_mean')

        lang_gate_fracs[lang] = gf
        sig_pct = float((zs > 2).mean()) * 100

        print(f"{lang.upper():>4}  {len(rs):>4}  "
              f"{zs.mean():5.2f}±{zs.std():.2f}  {sig_pct:>5.1f}%  "
              f"{gf.mean()*100:5.1f}%±{gf.std()*100:.1f}  "
              f"{hg.mean():6.4f}±{hg.std():.4f}  "
              f"{ht.mean():6.4f}±{ht.std():.4f}  "
              f"{to.mean():7.1f}±{to.std():.1f}  "
              f"{rsh.mean():6.3f}  {tm.mean():8.4f}")

    # ── Kruskal-Wallis on gate_frac ───────────────────────────────────────────
    print()
    print('── Kruskal-Wallis: gate_frac across languages ────────────────────────')
    groups = [lang_gate_fracs[l] for l in LANGUAGES
              if len(lang_gate_fracs.get(l, [])) > 1]
    if len(groups) >= 2:
        stat, p = kruskal(*groups)
        verdict = 'significant — languages differ' if p < 0.05 else 'not significant — languages similar'
        print(f'  H={stat:.2f}  p={p:.4f}  ({verdict})')

    # ── pairwise gate_frac: JA/ZH vs analytic ────────────────────────────────
    print()
    print('── gate_frac: JA/ZH vs EN/FR/DE ─────────────────────────────────────')
    analytic = np.concatenate([lang_gate_fracs[l]
                               for l in ['en','fr','de']
                               if l in lang_gate_fracs])
    for lang in ['ja', 'zh', 'pl']:
        if lang not in lang_gate_fracs:
            continue
        vals = lang_gate_fracs[lang]
        from scipy.stats import mannwhitneyu
        stat, p = mannwhitneyu(analytic, vals, alternative='two-sided')
        delta = vals.mean() - analytic.mean()
        print(f'  {lang.upper()} vs EN/FR/DE:  '
              f'Δgate_frac={delta*100:+.1f}%  '
              f'Mann-Whitney p={p:.4f}  '
              f'{"*" if p < 0.05 else "ns"}')

    # ── carrier period vs old loops100 ────────────────────────────────────────
    print()
    print('── carrier period vs old loops100 result (~32t / 3.1 per 100t) ───────')
    for lang in LANGUAGES:
        rs = by_lang[lang]
        if not rs:
            continue
        to = np.array([r['period_orig'] for r in rs
                       if not math.isnan(r['period_orig'])])
        if not len(to):
            continue
        loops = 100.0 / to.mean()
        print(f'  {lang.upper()}:  T_orig={to.mean():.1f}±{to.std():.1f}t'
              f'  →  {loops:.2f} loops/100t')

    # ── plots ─────────────────────────────────────────────────────────────────
    if args.plot:
        out_dir = Path(__file__).parent / 'plots'
        out_dir.mkdir(exist_ok=True)
        plot_results(by_lang, out_dir)

    print('\ndone.')


if __name__ == '__main__':
    main()
