#!/usr/bin/env python3
"""
Experiment 17 — Gate-density reconstruction of carrier.

Tests whether the carrier frequency in FFT(H_s) matches the carrier in
the unsmoothed gate-token point process FFT(g_θ). No shared smoothing
kernel between the two sides — this is the genuine non-circular test.

Usage:
    cd classifier
    python experiments/17_gate_density/gate_density.py
    python experiments/17_gate_density/gate_density.py --plot
    python experiments/17_gate_density/gate_density.py --plot --heatmap-idx 9
    python experiments/17_gate_density/gate_density.py --n-shuffle 100
"""

import json, argparse, math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

# ── constants ─────────────────────────────────────────────────────────────────
LOG_PATH       = Path(__file__).parents[2] / 'classify_orbital_flash_log.jsonl'
SIGMA_H        = 4
F_LO, F_HI    = 0.015, 0.055
MIN_TOKENS     = 150
N_SHUFFLE      = 200          # lightweight — just enough to flag z > 2

PRIMARY_PCTILE = 75
PRIMARY_SIGMA  = 0            # unsmoothed point process
THETA_PCTILES  = [50, 60, 70, 75, 80, 90]
SIGMA_GATES    = [0, 4, 8, 16]


# ── signal ────────────────────────────────────────────────────────────────────
def token_entropy(top_lps):
    lps = np.array(top_lps, dtype=float)
    lse = lps[0] + math.log(sum(math.exp(lp - lps[0]) for lp in lps))
    ps  = np.exp(lps - lse)
    return float(-np.sum(ps * np.log(ps + 1e-12)))

def h_raw(entry):
    return np.array([token_entropy(t) for t in entry['top_lps']])

def h_smooth(h):
    return gaussian_filter1d(h.astype(float), SIGMA_H)


# ── spectral ──────────────────────────────────────────────────────────────────
def psd_metrics(signal):
    """One-sided PSD; returns (freqs, psd, band_power, peak_freq_in_band)."""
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
    """Maximise between-class variance (Otsu 1979)."""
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
def analyse(h, rng, n_shuffle=N_SHUFFLE):
    # ── H_s baseline ─────────────────────────────────────────────────────────
    hs = h_smooth(h)
    freqs, psd_orig, s_orig, f_orig = psd_metrics(hs)

    # ── permutation z (to flag significant entries) ───────────────────────────
    s_shuf = np.array([psd_metrics(h_smooth(rng.permutation(h)))[2]
                       for _ in range(n_shuffle)])
    z = float((s_orig - s_shuf.mean()) / (s_shuf.std() + 1e-12))

    # ── gate-density grid ─────────────────────────────────────────────────────
    # (pctile, sigma_gate) -> (s_gate, f_gate, r_shape)
    grid = {}
    for pctile in THETA_PCTILES:
        theta = np.percentile(h, pctile)
        g     = (h > theta).astype(float)
        for sg in SIGMA_GATES:
            gd          = gaussian_filter1d(g, sg) if sg > 0 else g
            _, psd_g, s_g, f_g = psd_metrics(gd)
            r           = psd_shape_r(psd_orig, psd_g, freqs)
            grid[(pctile, sg)] = (s_g, f_g, r)

    # ── Otsu — full σ_gate sweep ──────────────────────────────────────────────
    theta_otsu  = otsu_threshold(h)
    g_otsu      = (h > theta_otsu).astype(float)
    otsu_grid   = {}
    for sg in SIGMA_GATES:
        gd               = gaussian_filter1d(g_otsu, sg) if sg > 0 else g_otsu
        _, psd_g, s_g, f_g = psd_metrics(gd)
        r                = psd_shape_r(psd_orig, psd_g, freqs)
        otsu_grid[sg]    = (s_g, f_g, r)

    # primary (P75, unsmoothed)
    s_gate_p, f_gate_p, r_p = grid[(PRIMARY_PCTILE, PRIMARY_SIGMA)]
    s_otsu_p, f_otsu_p, r_otsu_p = otsu_grid[PRIMARY_SIGMA]

    return dict(
        freqs=freqs, psd_orig=psd_orig,
        s_orig=s_orig, f_orig=f_orig, z=z,
        grid=grid,
        s_gate=s_gate_p, f_gate=f_gate_p, r_shape=r_p,
        theta_otsu=theta_otsu, otsu_gate_frac=float(g_otsu.mean()),
        s_otsu=s_otsu_p, f_otsu=f_otsu_p, r_otsu=r_otsu_p,
        otsu_grid=otsu_grid,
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
    return e['prompt'][:38].replace('\n', ' ')


# ── plotting ──────────────────────────────────────────────────────────────────
def plot_scatter(results, out_dir):
    """2×2: (band-power, peak-freq) × (σ_gate=0, σ_gate=4)."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    fig.suptitle(
        'Gate-density vs H_s carrier  '
        f'(θ=P{PRIMARY_PCTILE};  left=unsmoothed, right=σ_gate=4)',
        fontsize=10)

    model_color = {'gpt-4o': 'steelblue', 'gemini-2.5-flash': 'darkorange'}

    for col, sg in enumerate([0, 4]):
        s_o, s_g, f_o, f_g, cols, sig = [], [], [], [], [], []
        for e, r in results:
            sg_val, fg_val, _ = r['grid'][(PRIMARY_PCTILE, sg)]
            s_o.append(r['s_orig']); s_g.append(sg_val)
            f_o.append(r['f_orig']); f_g.append(fg_val)
            cols.append(model_color.get(e['model'], 'gray'))
            sig.append(r['z'] > 2)
        s_o, s_g = np.array(s_o), np.array(s_g)
        f_o, f_g = np.array(f_o), np.array(f_g)

        # band-power  (S_orig and S_gate have different units — show regression line)
        ax = axes[0, col]
        for so, sg_v, c, s in zip(s_o, s_g, cols, sig):
            ax.scatter(so, sg_v, color=c, s=45 if s else 20,
                       alpha=0.9 if s else 0.4,
                       marker='o' if s else 'x', linewidths=1.2)
        m, b  = np.polyfit(s_o, s_g, 1)
        xfit  = np.linspace(s_o.min(), s_o.max(), 100)
        ax.plot(xfit, m * xfit + b, 'k--', lw=0.8, alpha=0.5)
        r_val = pearsonr(s_o, s_g)[0]
        ax.set_title(f'Band power  σ_gate={sg}  r={r_val:.3f}', fontsize=9)
        ax.set_xlabel('S_orig  (H_s band power)', fontsize=8)
        ax.set_ylabel('S_gate  (gate-density band power)', fontsize=8)
        ax.tick_params(labelsize=8)

        # peak frequency (z>2 only)
        ax  = axes[1, col]
        idx = [i for i, s in enumerate(sig) if s]
        if len(idx) > 2:
            fo_s = f_o[idx]; fg_s = f_g[idx]
            cs_s = [cols[i] for i in idx]
            ax.scatter(fo_s, fg_s, color=cs_s, s=50, alpha=0.9)
            lo2 = min(fo_s.min(), fg_s.min()) * 0.85
            hi2 = max(fo_s.max(), fg_s.max()) * 1.15
            ax.plot([lo2, hi2], [lo2, hi2], 'k--', lw=0.8, alpha=0.4)
            r_f = pearsonr(fo_s, fg_s)[0]
            ax.set_title(f'Peak freq (z>2, n={len(idx)})  σ_gate={sg}  r={r_f:.3f}',
                         fontsize=9)
        else:
            ax.set_title(f'Peak freq (z>2, n={len(idx)})  σ_gate={sg}', fontsize=9)
        ax.set_xlabel('f_orig  (H_s peak)', fontsize=8)
        ax.set_ylabel('f_gate  (gate-density peak)', fontsize=8)
        ax.tick_params(labelsize=8)

    handles = [
        Line2D([0],[0], marker='o', color='w', markerfacecolor='steelblue',
               markersize=8, label='gpt-4o'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor='darkorange',
               markersize=8, label='gemini-2.5-flash'),
        Line2D([0],[0], marker='o', color='gray', markersize=8, label='z>2'),
        Line2D([0],[0], marker='x', color='gray', markersize=8, label='z≤2'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout()
    out = out_dir / 'scatter.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f'plot → {out}')
    plt.close()


def plot_heatmap(entry, result, idx, out_dir):
    """r_shape heatmap over (θ_pctile, σ_gate) for one entry."""
    r_grid = np.array([[result['grid'][(p, sg)][2]
                        for sg in SIGMA_GATES]
                       for p  in THETA_PCTILES])

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(r_grid, aspect='auto', vmin=-1, vmax=1, cmap='RdYlGn')
    ax.set_xticks(range(len(SIGMA_GATES)))
    ax.set_xticklabels([f'σ={sg}' for sg in SIGMA_GATES], fontsize=9)
    ax.set_yticks(range(len(THETA_PCTILES)))
    ax.set_yticklabels([f'P{p}' for p in THETA_PCTILES], fontsize=9)
    ax.set_xlabel('σ_gate  (gate-density smoothing)', fontsize=9)
    ax.set_ylabel('θ percentile', fontsize=9)
    ax.set_title(
        f'PSD shape r(H_s, gate_density)\n'
        f'entry {idx}: {entry["model"][:9]}  '
        f'cf={entry["committed_fraction"]:.2f}  '
        f'n={entry["n_tokens"]}  z={result["z"]:.2f}',
        fontsize=9)
    plt.colorbar(im, ax=ax, label='Pearson r')
    for i in range(len(THETA_PCTILES)):
        for j in range(len(SIGMA_GATES)):
            ax.text(j, i, f'{r_grid[i,j]:.2f}',
                    ha='center', va='center', fontsize=8)
    plt.tight_layout()
    out = out_dir / f'heatmap_{idx:02d}.png'
    plt.savefig(out, dpi=150)
    print(f'plot → {out}')
    plt.close()


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plot',        action='store_true')
    ap.add_argument('--heatmap-idx', type=int, default=None,
                    help='Entry index for sensitivity heatmap')
    ap.add_argument('--log',         default=str(LOG_PATH))
    ap.add_argument('--min-tokens',  type=int, default=MIN_TOKENS)
    ap.add_argument('--n-shuffle',   type=int, default=N_SHUFFLE)
    args = ap.parse_args()

    entries = load_entries(args.log, args.min_tokens)
    print(f'entries: {len(entries)}  (n_tokens ≥ {args.min_tokens})\n')

    rng     = np.random.default_rng(42)
    results = []

    hdr = (f"{'#':>3}  {'model':9}  {'n':>5}  {'z':>6}  "
           f"{'f_orig':>7}  {'f_gate':>7}  {'|Δf|':>6}  "
           f"{'r_shp':>5}  prompt")
    print(hdr)
    print('─' * len(hdr))

    for idx, e in enumerate(entries):
        h = h_raw(e)
        r = analyse(h, rng, n_shuffle=args.n_shuffle)
        results.append((e, r))
        sig = '*' if r['z'] > 2 else ' '
        df  = abs(r['f_orig'] - r['f_gate'])
        print(f"{idx:3d}  {e['model'][:9]:9s}  {e['n_tokens']:5d}  "
              f"{r['z']:6.2f}{sig}  "
              f"{r['f_orig']:7.4f}  {r['f_gate']:7.4f}  {df:6.4f}  "
              f"{r['r_shape']:5.2f}  {short_prompt(e)}")

    # ── aggregate ─────────────────────────────────────────────────────────────
    s_origs  = np.array([r['s_orig']  for _, r in results])
    s_gates  = np.array([r['s_gate']  for _, r in results])
    f_origs  = np.array([r['f_orig']  for _, r in results])
    f_gates  = np.array([r['f_gate']  for _, r in results])
    r_shapes = np.array([r['r_shape'] for _, r in results])
    zs       = np.array([r['z']       for _, r in results])
    sig_mask = zs > 2

    r_band = pearsonr(s_origs, s_gates)[0]

    print()
    print(f'── aggregate  (θ=P{PRIMARY_PCTILE}, σ_gate={PRIMARY_SIGMA}) '
          f'─────────────────────────────────')
    print(f'  band-power  r = {r_band:.3f}  (n={len(results)})')
    if sig_mask.sum() > 2:
        r_freq = pearsonr(f_origs[sig_mask], f_gates[sig_mask])[0]
        df_mean = float(np.abs(f_origs[sig_mask] - f_gates[sig_mask]).mean())
        print(f'  peak-freq   r = {r_freq:.3f}  mean |Δf| = {df_mean:.4f}  '
              f'(z>2, n={sig_mask.sum()})')
    print(f'  r_shape:  mean={r_shapes.mean():.3f}  ±{r_shapes.std():.3f}')

    # ── Otsu aggregate ────────────────────────────────────────────────────────
    s_otsus  = np.array([r['s_otsu']  for _, r in results])
    f_otsus  = np.array([r['f_otsu']  for _, r in results])
    r_otsus  = np.array([r['r_otsu']  for _, r in results])
    otsu_frac = np.array([r['otsu_gate_frac'] for _, r in results])
    r_band_otsu = pearsonr(s_origs, s_otsus)[0]
    print(f'  Otsu:  band-power r={r_band_otsu:.3f}  '
          f'gate_frac={otsu_frac.mean():.2f}±{otsu_frac.std():.2f}  '
          f'r_shape mean={r_otsus.mean():.3f}')

    print()
    print(f'── band-power r vs σ_gate ────────────────────────────────────────────')
    print(f'  {"σ_gate":>6}  {"P75":>6}  {"Otsu":>6}')
    for sg in SIGMA_GATES:
        p75_vals  = np.array([r['grid'][(PRIMARY_PCTILE, sg)][0] for _, r in results])
        otsu_vals = np.array([r['otsu_grid'][sg][0]              for _, r in results])
        r_p75     = pearsonr(s_origs, p75_vals)[0]
        r_otsu_sg = pearsonr(s_origs, otsu_vals)[0]
        tag       = '  ← primary' if sg == PRIMARY_SIGMA else ''
        print(f'  {sg:>6}  {r_p75:>6.3f}  {r_otsu_sg:>6.3f}{tag}')

    # ── pairing-permutation null for r_band ───────────────────────────────────
    print()
    print('── pairing-permutation null  (1000 shuffles of entry pairings) ────────')
    rng_null = np.random.default_rng(99)
    for label, observed, vals in [
        (f'P{PRIMARY_PCTILE} σ=0', r_band,       s_gates),
        ('Otsu  σ=0',              pearsonr(s_origs, s_otsus)[0], s_otsus),
    ]:
        null = np.array([pearsonr(s_origs, rng_null.permutation(vals))[0]
                         for _ in range(1000)])
        z_null = (observed - null.mean()) / (null.std() + 1e-12)
        p_null = float((null >= observed).mean())
        print(f'  {label}:  r={observed:.3f}  '
              f'null={null.mean():.3f}±{null.std():.3f}  '
              f'z={z_null:.1f}  p={p_null:.3f}')

    # ── plots ─────────────────────────────────────────────────────────────────
    if args.plot:
        out_dir = Path(__file__).parent / 'plots'
        out_dir.mkdir(exist_ok=True)
        plot_scatter(results, out_dir)

        hi_idx = args.heatmap_idx
        if hi_idx is None:
            sig_idxs = np.where(sig_mask)[0]
            if len(sig_idxs):
                hi_idx = int(sig_idxs[np.argsort(zs[sig_idxs])[len(sig_idxs) // 2]])
            else:
                hi_idx = 0
        plot_heatmap(*results[hi_idx], hi_idx, out_dir)

    print('\ndone.')


if __name__ == '__main__':
    main()
