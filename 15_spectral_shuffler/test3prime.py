#!/usr/bin/env python3
"""
Test 3' — Spectral Shuffling Falsifier for carrier existence.

Null hypothesis (H₀): spectral power in the carrier band [F_LO, F_HI]
is identical in the original H_raw sequence and a randomly permuted
sequence with the same marginal token entropy distribution.

A real carrier produces a discrete spectral peak that vanishes under
permutation. An artifact of the marginal distribution survives.

Usage:
    cd classifier
    python experiments/15_spectral_shuffler/test3prime.py
    python experiments/15_spectral_shuffler/test3prime.py --plot
    python experiments/15_spectral_shuffler/test3prime.py --n-shuffle 2000 --min-tokens 200
"""

import json, argparse, math
import numpy as np
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
from pathlib import Path

# ── constants ─────────────────────────────────────────────────────────────────
LOG_PATH       = Path(__file__).parents[2] / 'classify_orbital_flash_log.jsonl'
SIGMA_H        = 4        # Gaussian smoother sigma — same as classifier
F_LO           = 0.015   # carrier band lower bound (cycles/token)
F_HI           = 0.055   # carrier band upper bound → covers 2–5 loops/100
N_SHUFFLE      = 1000
N_PLOT_SAMPLE  = 200      # PSD curves to store for the ±1σ envelope
MIN_TOKENS     = 150


# ── signal ────────────────────────────────────────────────────────────────────
def token_entropy(top_lps):
    """Shannon H from top-k logprobs renormalised to the probability simplex."""
    lps = np.array(top_lps, dtype=float)
    lse = lps[0] + math.log(sum(math.exp(lp - lps[0]) for lp in lps))
    ps  = np.exp(lps - lse)
    return float(-np.sum(ps * np.log(ps + 1e-12)))


def h_raw(entry):
    return np.array([token_entropy(t) for t in entry['top_lps']])


def h_smooth(h):
    return gaussian_filter1d(h.astype(float), sigma=SIGMA_H)


def carrier_psd(h_s):
    """
    One-sided PSD of mean-subtracted H_s.
    Returns (freqs, psd, band_power) where band_power is mean PSD in
    the carrier band [F_LO, F_HI] cycles/token.
    """
    N     = len(h_s)
    freqs = np.fft.rfftfreq(N)
    psd   = np.abs(np.fft.rfft(h_s - h_s.mean()))**2 / N
    mask  = (freqs >= F_LO) & (freqs <= F_HI)
    band  = float(psd[mask].mean()) if mask.any() else 0.0
    return freqs, psd, band


# ── core test ─────────────────────────────────────────────────────────────────
def test3prime(h, n_shuffle=N_SHUFFLE, n_plot_sample=N_PLOT_SAMPLE, rng=None):
    """
    Spectral shuffling test on one H_raw array.

    Returns a dict with:
        s_orig, s_shuf_mean, s_shuf_std  — band powers
        p                                — permutation p-value
        z                                — z-score vs null
        freqs, psd_orig                  — spectrum of original
        psd_shuf_sample                  — (n_plot_sample, n_freq) for envelope
    """
    if rng is None:
        rng = np.random.default_rng()

    freqs, psd_orig, s_orig = carrier_psd(h_smooth(h))

    s_shuf        = np.empty(n_shuffle)
    psd_shuf_buf  = []

    for i in range(n_shuffle):
        h_perm         = rng.permutation(h)
        _, psd_s, s    = carrier_psd(h_smooth(h_perm))
        s_shuf[i]      = s
        if i < n_plot_sample:
            psd_shuf_buf.append(psd_s)

    p_val = float((s_shuf >= s_orig).mean())
    z     = float((s_orig - s_shuf.mean()) / (s_shuf.std() + 1e-12))

    return dict(
        s_orig          = s_orig,
        s_shuf_mean     = float(s_shuf.mean()),
        s_shuf_std      = float(s_shuf.std()),
        p               = p_val,
        z               = z,
        freqs           = freqs,
        psd_orig        = psd_orig,
        psd_shuf_sample = np.array(psd_shuf_buf),
    )


# ── data ──────────────────────────────────────────────────────────────────────
def load_entries(path, min_tokens):
    entries = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if d.get('n_tokens', 0) >= min_tokens and d.get('top_lps'):
                entries.append(d)
    return entries


def short_prompt(e):
    return e['prompt'][:55].replace('\n', ' ')


# ── plotting ──────────────────────────────────────────────────────────────────
def plot_spectra(picks, out_path):
    """
    picks: list of (entry_dict, result_dict) — one panel per pick.
    """
    n = len(picks)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.2), sharey=False)
    if n == 1:
        axes = [axes]

    fig.suptitle(
        "Test 3'  —  Spectral Shuffling Falsifier\n"
        "original PSD vs shuffled ±1σ  (carrier band shaded orange)",
        fontsize=10,
    )

    for ax, (e, r) in zip(axes, picks):
        freqs = r['freqs']
        keep  = freqs <= 0.12          # plot up to 12 cycles/100 tokens

        psd_shuf = r['psd_shuf_sample'][:, keep]
        sh_mean  = psd_shuf.mean(axis=0)
        sh_std   = psd_shuf.std(axis=0)
        f_plot   = freqs[keep]

        ax.fill_between(f_plot, sh_mean - sh_std, sh_mean + sh_std,
                        alpha=0.25, color='gray')
        ax.plot(f_plot, sh_mean, color='gray', lw=0.9, ls='--', label='shuffled ±1σ')
        ax.plot(f_plot, r['psd_orig'][keep], color='steelblue', lw=1.3, label='original')
        ax.axvspan(F_LO, F_HI, alpha=0.15, color='orange', label='carrier band')

        title = (
            f"{e['model'][:9]}  cf={e['committed_fraction']:.2f}  "
            f"loops={e['loops100']:.1f}\n"
            f"z={r['z']:.2f}  p={r['p']:.3f}  n={e['n_tokens']}\n"
            f"{short_prompt(e)}"
        )
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel('cycles / token', fontsize=8)
        ax.set_ylabel('PSD', fontsize=8)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"plot → {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plot',       action='store_true')
    ap.add_argument('--log',        default=str(LOG_PATH))
    ap.add_argument('--n-shuffle',  type=int, default=N_SHUFFLE)
    ap.add_argument('--min-tokens', type=int, default=MIN_TOKENS)
    args = ap.parse_args()

    entries = load_entries(args.log, args.min_tokens)
    print(f"entries: {len(entries)}  (n_tokens ≥ {args.min_tokens})\n")

    rng     = np.random.default_rng(42)
    results = []

    # header
    cols = f"{'#':>3}  {'model':9}  {'cf':>5}  {'loops':>5}  {'n':>5}  {'z':>6}  {'p':>6}  prompt"
    print(cols)
    print('─' * (len(cols) + 10))

    for idx, e in enumerate(entries):
        h = h_raw(e)
        r = test3prime(h, n_shuffle=args.n_shuffle, rng=rng)
        results.append((e, r))
        sig = '*' if r['p'] < 0.05 else ' '
        print(f"{idx:3d}  {e['model'][:9]:9s}  {e['committed_fraction']:5.3f}  "
              f"{e['loops100']:5.1f}  {e['n_tokens']:5d}  "
              f"{r['z']:6.2f}  {r['p']:6.3f}{sig}  "
              f"{short_prompt(e)}")

    # ── summary by committed_fraction tier ───────────────────────────────────
    print()
    print('── summary by cf tier ──────────────────────────────────────────────')
    tiers = [
        (0.00, 0.50, 'low   cf < 0.50  (bullshit / drifting)'),
        (0.50, 0.85, 'mid   0.50–0.85  (partial commitment)  '),
        (0.85, 1.01, 'high  cf > 0.85  (wired / committed)   '),
    ]
    for lo, hi, tag in tiers:
        sub = [(e, r) for e, r in results if lo <= e['committed_fraction'] < hi]
        if not sub:
            continue
        zs = [r['z'] for _, r in sub]
        ps = [r['p'] for _, r in sub]
        sig_frac = f"{sum(p < 0.05 for p in ps)}/{len(ps)} p<0.05"
        print(f"  {tag}  n={len(sub):2d}  z̄={np.mean(zs):5.2f} ±{np.std(zs):.2f}  "
              f"p̄={np.mean(ps):.3f}  {sig_frac}")

    # ── plot: lowest / median / highest cf ───────────────────────────────────
    if args.plot:
        by_z = sorted(results, key=lambda x: x[1]['z'])
        n    = len(by_z)
        picks = [by_z[0], by_z[n // 2], by_z[-1]]   # weakest / median / strongest
        out  = Path(__file__).parent / 'test3prime_spectrum.png'
        plot_spectra(picks, out)

    print('\ndone.')


if __name__ == '__main__':
    main()
