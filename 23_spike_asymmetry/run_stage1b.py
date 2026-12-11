"""
Exp 23 Stage 1b — Spike Asymmetry: Spectral and Correlation Texture

Tests whether H(t) is more structured (phase-locked) in post-gate windows
than pre-gate windows, using spectral entropy, carrier-period autocorrelation,
and dH/dt variance. Same gate tokens as Stage 1, new statistics.

Outputs:
  runs/spike_asymmetry/texture.tsv
  runs/spike_asymmetry/summary_1b.txt
  runs/spike_asymmetry/figures/texture_*.png
"""

import json
import numpy as np
import os
from pathlib import Path
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── paths ────────────────────────────────────────────────────────────────────

REPO = Path(__file__).resolve().parents[2]
LOGS = [
    REPO / "classify_compare_log.jsonl",
    REPO / "classify_orbital_flash_log.jsonl",
    REPO / "classify_compare_flash_log.jsonl",
    REPO / "classify_long_log.jsonl",
]
RAW_DIR = REPO / "data" / "raw"   # individual .json files, regime in 'regime' field
OUT = REPO / "runs" / "spike_asymmetry"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)

# ── parameters ───────────────────────────────────────────────────────────────

MIN_TOKENS    = 80
W             = 45    # window size for pre/post (needs to cover carrier period + margin)
LAG_LO        = 20   # carrier-period lag range
LAG_HI        = 40
POLY_DEG      = 2
MIN_GATE_SEP  = W + 2  # minimum tokens between analysed gate tokens (no overlap)

# ── helpers ──────────────────────────────────────────────────────────────────

def compute_H(top_lps):
    lps = np.array(top_lps)
    probs = np.exp(lps)
    probs /= probs.sum(axis=1, keepdims=True)
    return -(probs * np.log(probs + 1e-12)).sum(axis=1)


def otsu_threshold(H):
    hist, edges = np.histogram(H, bins=50)
    centers = (edges[:-1] + edges[1:]) / 2
    total = hist.sum()
    best_theta, best_var = centers[0], -1.0
    w0, mu0_sum = 0.0, 0.0
    mu_total = (hist * centers).sum() / total
    for h, c in zip(hist, centers):
        w0 += h / total
        w1 = 1.0 - w0
        if w0 == 0 or w1 == 0:
            continue
        mu0_sum += h * c / total
        mu0 = mu0_sum / w0
        mu1 = (mu_total - w0 * mu0) / w1
        var = w0 * w1 * (mu0 - mu1) ** 2
        if var > best_var:
            best_var = var
            best_theta = c
    return best_theta


def detrend(H):
    t = np.arange(len(H))
    coeffs = np.polyfit(t, H, POLY_DEG)
    return H - np.polyval(coeffs, t)


def spectral_entropy(x):
    """Spectral entropy of time series x (FFT-based)."""
    if len(x) < 8:
        return np.nan
    power = np.abs(np.fft.rfft(x)) ** 2
    power = power[1:]  # drop DC
    total = power.sum()
    if total < 1e-12:
        return np.nan
    p = power / total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def mean_acf(x, lag_lo, lag_hi):
    """Mean autocorrelation over lags [lag_lo, lag_hi]."""
    if len(x) <= lag_hi:
        return np.nan
    x = x - x.mean()
    denom = (x ** 2).sum()
    if denom < 1e-12:
        return np.nan
    acfs = []
    for lag in range(lag_lo, lag_hi + 1):
        acfs.append((x[:-lag] * x[lag:]).sum() / denom)
    return float(np.mean(acfs))


def dHdt_variance(H):
    dH = np.diff(H)
    return float(dH.var()) if len(dH) > 1 else np.nan


# ── load data ────────────────────────────────────────────────────────────────

def load_logs():
    records = []

    # ── multi-response jsonl logs ─────────────────────────────────────────
    for log_path in LOGS:
        if not log_path.exists():
            continue
        source = log_path.stem
        with open(log_path) as f:
            for line in f:
                entry = json.loads(line)
                for model, r in entry.get('responses', {}).items():
                    if 'top_logprobs' not in r:
                        continue
                    n_tok = r.get('n_tokens', len(r['top_logprobs']))
                    if n_tok < MIN_TOKENS:
                        continue
                    records.append({
                        'source':  source,
                        'model':   model,
                        'regime':  r.get('full_synth_label', 'unknown'),
                        'top_lps': r['top_logprobs'],
                        'n_tokens': n_tok,
                    })

    # ── raw individual .json files ────────────────────────────────────────
    if RAW_DIR.exists():
        raw_files = sorted(RAW_DIR.glob("*.json"))
        for fpath in raw_files:
            try:
                d = json.loads(fpath.read_text())
            except Exception:
                continue
            lps = d.get('top_logprobs', d.get('top_lps'))
            if lps is None:
                continue
            n_tok = d.get('n_tokens', len(lps))
            if n_tok < MIN_TOKENS:
                continue
            # map raw regime labels to canonical names
            raw_regime = d.get('regime', 'unknown')
            regime_map = {
                'reasoning': 'reasoning',
                'bullshit':  'bullshit',
                'filler':    'filler',
            }
            regime = regime_map.get(raw_regime, raw_regime)
            records.append({
                'source':  fpath.stem,
                'model':   d.get('model', d.get('originator', 'unknown')),
                'regime':  regime,
                'top_lps': lps,
                'n_tokens': n_tok,
            })

    return records


# ── analysis ─────────────────────────────────────────────────────────────────

def analyse(records):
    rows = []

    for rec in records:
        H     = compute_H(rec['top_lps'])
        theta = otsu_threshold(H)
        H_det = detrend(H)
        T     = len(H)
        # computed regime proxy — ignore file labels
        committed_frac = float(np.mean(H < theta))
        mean_H         = float(H.mean())

        gate_idx = np.where(H > theta)[0]
        if len(gate_idx) < 5:
            continue

        # subsample gate tokens so windows don't overlap
        selected = []
        last = -MIN_GATE_SEP
        for g in gate_idx:
            if g - last >= MIN_GATE_SEP:
                selected.append(g)
                last = g

        for g in selected:
            pre_start  = g - W
            post_end   = g + W

            if pre_start < 0 or post_end >= T:
                continue

            pre  = H_det[pre_start:g]
            post = H_det[g + 1:post_end + 1]

            if len(pre) < LAG_HI + 1 or len(post) < LAG_HI + 1:
                continue

            # S1 — spectral entropy
            se_pre  = spectral_entropy(pre)
            se_post = spectral_entropy(post)

            # S2 — mean ACF at carrier-period lags
            acf_pre  = mean_acf(pre,  LAG_LO, LAG_HI)
            acf_post = mean_acf(post, LAG_LO, LAG_HI)

            # S3 — dH/dt variance
            var_pre  = dHdt_variance(pre)
            var_post = dHdt_variance(post)

            rows.append({
                'source':        rec['source'],
                'model':         rec['model'],
                'regime':        rec['regime'],        # filename label (unreliable)
                'committed_frac': committed_frac,      # computed from H(t)
                'mean_H':        mean_H,
                'gate_pos':      int(g),
                'H_gate':        float(H[g]),
                # S1
                'se_pre':    se_pre,
                'se_post':   se_post,
                'delta_se':  (se_post - se_pre) if not (np.isnan(se_pre) or np.isnan(se_post)) else np.nan,
                # S2
                'acf_pre':   acf_pre,
                'acf_post':  acf_post,
                'delta_acf': (acf_post - acf_pre) if not (np.isnan(acf_pre) or np.isnan(acf_post)) else np.nan,
                # S3
                'var_pre':   var_pre,
                'var_post':  var_post,
                'delta_var': (var_post - var_pre) if not (np.isnan(var_pre) or np.isnan(var_post)) else np.nan,
            })

    return rows


# ── output ───────────────────────────────────────────────────────────────────

def write_tsv(rows, path):
    if not rows:
        print(f"  WARNING: no rows for {path.name}")
        return
    keys = list(rows[0].keys())
    with open(path, 'w') as f:
        f.write('\t'.join(keys) + '\n')
        for row in rows:
            f.write('\t'.join(str(row[k]) for k in keys) + '\n')
    print(f"  wrote {len(rows)} rows → {path.name}")


def write_summary(rows, path):
    def mwu_less(a, alt='less'):
        a = [x for x in a if not np.isnan(x)]
        if len(a) < 5:
            return np.nan
        _, p = mannwhitneyu(a, [0.0] * len(a), alternative=alt)
        return p

    lines = ["=== Exp 23 Stage 1b — Texture Summary ===\n"]
    lines.append(f"Gate tokens analysed: {len(rows)}\n")

    # split on computed committed_frac, not unreliable file labels
    # top tercile = more committed; bottom tercile = more leisure
    cfs = [r['committed_frac'] for r in rows]
    cf_hi = np.percentile(cfs, 67)
    cf_lo = np.percentile(cfs, 33)
    is_committed = lambda r: r['committed_frac'] >= cf_hi
    is_leisure   = lambda r: r['committed_frac'] <= cf_lo

    for label, mask in [
        ('ALL',                    lambda r: True),
        ('high cf (committed)',    is_committed),
        ('low cf (leisure)',       is_leisure),
    ]:
        sub = [r for r in rows if mask(r)]
        if not sub:
            continue
        lines.append(f"--- {label} (n={len(sub)}) ---")

        # S1 spectral entropy
        d_se = [r['delta_se'] for r in sub if not np.isnan(r['delta_se'])]
        if d_se:
            lines.append(f"S1 spectral entropy delta (post−pre):")
            lines.append(f"  mean={np.mean(d_se):+.4f}  median={np.median(d_se):+.4f}  <0 frac={np.mean(np.array(d_se)<0):.3f}")
            p = mwu_less(d_se, alt='less')
            lines.append(f"  MWU p(delta<0) = {p:.4f}  {'✓ HOLDS' if p < 0.05 else '✗ NULL'}")

        # S2 carrier-period ACF
        d_acf = [r['delta_acf'] for r in sub if not np.isnan(r['delta_acf'])]
        if d_acf:
            lines.append(f"S2 carrier-period ACF delta (post−pre, lags {LAG_LO}–{LAG_HI}):")
            lines.append(f"  mean={np.mean(d_acf):+.4f}  median={np.median(d_acf):+.4f}  >0 frac={np.mean(np.array(d_acf)>0):.3f}")
            p = mwu_less(d_acf, alt='greater')
            lines.append(f"  MWU p(delta>0) = {p:.4f}  {'✓ HOLDS' if p < 0.05 else '✗ NULL'}")

        # S3 dH/dt variance
        d_var = [r['delta_var'] for r in sub if not np.isnan(r['delta_var'])]
        if d_var:
            lines.append(f"S3 dH/dt variance delta (post−pre):")
            lines.append(f"  mean={np.mean(d_var):+.4f}  median={np.median(d_var):+.4f}  <0 frac={np.mean(np.array(d_var)<0):.3f}")
            p = mwu_less(d_var, alt='less')
            lines.append(f"  MWU p(delta<0) = {p:.4f}  {'✓ HOLDS' if p < 0.05 else '✗ NULL'}")

        lines.append("")

    text = '\n'.join(lines)
    with open(path, 'w') as f:
        f.write(text)
    print(text)


def make_figures(rows):
    # split on computed committed_frac, not unreliable file labels
    # top tercile = more committed; bottom tercile = more leisure
    cfs = [r['committed_frac'] for r in rows]
    cf_hi = np.percentile(cfs, 67)
    cf_lo = np.percentile(cfs, 33)
    is_committed = lambda r: r['committed_frac'] >= cf_hi
    is_leisure   = lambda r: r['committed_frac'] <= cf_lo

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    cfs = [r['committed_frac'] for r in rows]
    cf_hi = np.percentile(cfs, 67)
    cf_lo = np.percentile(cfs, 33)

    for ax, key, xlabel, pred_dir in [
        (axes[0], 'delta_se',  'spectral entropy (post−pre)', 'negative'),
        (axes[1], 'delta_acf', 'carrier ACF (post−pre)',      'positive'),
        (axes[2], 'delta_var', 'dH/dt variance (post−pre)',   'negative'),
    ]:
        vals_c = [r[key] for r in rows if r['committed_frac'] >= cf_hi and not np.isnan(r[key])]
        vals_l = [r[key] for r in rows if r['committed_frac'] <= cf_lo and not np.isnan(r[key])]
        vals_a = [r[key] for r in rows if not np.isnan(r[key])]

        lo = np.percentile(vals_a, 2) if vals_a else -1
        hi = np.percentile(vals_a, 98) if vals_a else 1
        bins = np.linspace(lo, hi, 40)

        if vals_c: ax.hist(vals_c, bins=bins, alpha=0.6, label='committed', color='steelblue')
        if vals_l: ax.hist(vals_l, bins=bins, alpha=0.6, label='leisure',   color='tomato')
        ax.axvline(0, color='k', linestyle='--', linewidth=1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('count')
        ax.set_title(f'Prediction: {pred_dir}')
        ax.legend(fontsize=8)

    plt.suptitle('Exp 23 Stage 1b — Pre/Post Gate Texture', fontsize=11)
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "texture.png", dpi=150)
    plt.close()
    print(f"  saved figures/texture.png")


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("Loading logs...")
    records = load_logs()
    print(f"  {len(records)} responses")

    print("Analysing...")
    rows = analyse(records)
    print(f"  {len(rows)} gate token windows")

    print("Writing outputs...")
    write_tsv(rows, OUT / "texture.tsv")
    write_summary(rows, OUT / "summary_1b.txt")
    make_figures(rows)
    print(f"\nDone. Results in {OUT}/")
