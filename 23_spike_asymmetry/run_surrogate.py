"""
Exp 23 Stage S0 — AAFT Surrogate Null

For each response, generates N_SURR phase-randomized surrogates of H(t)
(Amplitude-Adjusted Fourier Transform: preserves marginal distribution and
autocorrelation envelope). Runs the identical Otsu-gate + texture pipeline
on each surrogate. Reports z-scores of observed S1/S2 statistics against
the surrogate distribution.

Observed statistics outside surrogate 95th percentile are interpretable.
Inside = consistent with AR(1) artifact, not evidence for synchronization.

Outputs:
  runs/spike_asymmetry/surrogate_zscores.tsv   — per-response z-scores
  runs/spike_asymmetry/summary_surrogate.txt   — aggregate verdict
  runs/spike_asymmetry/figures/surrogate_*.png
"""

import json
import numpy as np
from pathlib import Path
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── paths ─────────────────────────────────────────────────────────────────────

REPO = Path(__file__).resolve().parents[2]
LOGS = [
    REPO / "classify_compare_log.jsonl",
    REPO / "classify_orbital_flash_log.jsonl",
    REPO / "classify_compare_flash_log.jsonl",
    REPO / "classify_long_log.jsonl",
]
RAW_DIR = REPO / "data" / "raw"
OUT = REPO / "runs" / "spike_asymmetry"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)

# ── parameters ────────────────────────────────────────────────────────────────

MIN_TOKENS   = 80
W            = 45
LAG_LO       = 20
LAG_HI       = 40
POLY_DEG     = 2
MIN_GATE_SEP = W + 2
N_SURR       = 100
RNG          = np.random.default_rng(42)

# ── helpers (identical to run_stage1b) ───────────────────────────────────────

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
        w0 += h / total; w1 = 1.0 - w0
        if w0 == 0 or w1 == 0: continue
        mu0_sum += h * c / total; mu0 = mu0_sum / w0
        mu1 = (mu_total - w0 * mu0) / w1
        var = w0 * w1 * (mu0 - mu1) ** 2
        if var > best_var: best_var = var; best_theta = c
    return best_theta


def detrend(H):
    t = np.arange(len(H))
    return H - np.polyval(np.polyfit(t, H, POLY_DEG), t)


def spectral_entropy(x):
    if len(x) < 8: return np.nan
    power = np.abs(np.fft.rfft(x)) ** 2
    power = power[1:]
    total = power.sum()
    if total < 1e-12: return np.nan
    p = power / total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def mean_acf(x, lag_lo, lag_hi):
    if len(x) <= lag_hi: return np.nan
    x = x - x.mean()
    denom = (x ** 2).sum()
    if denom < 1e-12: return np.nan
    return float(np.mean([(x[:-lag] * x[lag:]).sum() / denom
                           for lag in range(lag_lo, lag_hi + 1)]))


def aaft_surrogate(H, rng):
    """
    Amplitude-Adjusted Fourier Transform surrogate.
    Preserves amplitude spectrum (marginal distribution + autocorrelation
    envelope) while randomising phases.
    """
    n = len(H)
    # rank-order of original
    ranks = np.argsort(np.argsort(H))
    # Gaussian with same rank structure
    gaussian = np.sort(rng.standard_normal(n))[ranks]
    # phase-randomise the Gaussian
    ft = np.fft.rfft(gaussian)
    phases = rng.uniform(0, 2 * np.pi, len(ft))
    # preserve DC and Nyquist phase
    phases[0] = 0.0
    if n % 2 == 0: phases[-1] = 0.0
    ft_rand = np.abs(ft) * np.exp(1j * phases)
    rand_gaussian = np.fft.irfft(ft_rand, n=n)
    # rescale back to original amplitude distribution
    sorted_H = np.sort(H)
    surr_ranks = np.argsort(np.argsort(rand_gaussian))
    return sorted_H[surr_ranks]


def texture_stats(H_det, gate_idx):
    """
    Compute mean delta_se and mean delta_acf across non-overlapping gate windows.
    Returns (mean_delta_se, mean_delta_acf, n_windows).
    """
    T = len(H_det)
    delta_ses, delta_acfs = [], []
    last = -MIN_GATE_SEP
    for g in gate_idx:
        if g - last < MIN_GATE_SEP: continue
        if g - W < 0 or g + W >= T: continue
        pre  = H_det[g - W : g]
        post = H_det[g + 1 : g + W + 1]
        if len(pre) < LAG_HI + 1 or len(post) < LAG_HI + 1: continue
        se_pre  = spectral_entropy(pre)
        se_post = spectral_entropy(post)
        acf_pre  = mean_acf(pre,  LAG_LO, LAG_HI)
        acf_post = mean_acf(post, LAG_LO, LAG_HI)
        if not any(np.isnan([se_pre, se_post])):
            delta_ses.append(se_post - se_pre)
        if not any(np.isnan([acf_pre, acf_post])):
            delta_acfs.append(acf_post - acf_pre)
        last = g
    n = len(delta_ses)
    return (float(np.median(delta_ses))  if delta_ses  else np.nan,
            float(np.median(delta_acfs)) if delta_acfs else np.nan,
            n)


# ── load data (same as run_stage1b) ──────────────────────────────────────────

def load_logs():
    records = []
    for log_path in LOGS:
        if not log_path.exists(): continue
        with open(log_path) as f:
            for line in f:
                entry = json.loads(line)
                for model, r in entry.get('responses', {}).items():
                    if 'top_logprobs' not in r: continue
                    n_tok = r.get('n_tokens', len(r['top_logprobs']))
                    if n_tok < MIN_TOKENS: continue
                    records.append({'top_lps': r['top_logprobs'],
                                    'model': model,
                                    'source': log_path.stem,
                                    'regime': r.get('full_synth_label','unknown')})
    if RAW_DIR.exists():
        for fpath in sorted(RAW_DIR.glob("*.json")):
            try: d = json.loads(fpath.read_text())
            except: continue
            lps = d.get('top_logprobs', d.get('top_lps'))
            if lps is None: continue
            if d.get('n_tokens', len(lps)) < MIN_TOKENS: continue
            records.append({'top_lps': lps,
                            'model': d.get('model', 'unknown'),
                            'source': fpath.stem,
                            'regime': d.get('regime', 'unknown')})
    return records


# ── per-response surrogate analysis ──────────────────────────────────────────

def analyse_response(rec):
    H     = compute_H(rec['top_lps'])
    theta = otsu_threshold(H)
    H_det = detrend(H)
    cf    = float(np.mean(H < theta))

    gate_idx = np.where(H > theta)[0]
    if len(gate_idx) < 3:
        return None

    # observed
    obs_se, obs_acf, n_win = texture_stats(H_det, gate_idx)
    if n_win < 2:
        return None

    # surrogates
    surr_ses, surr_acfs = [], []
    for _ in range(N_SURR):
        H_surr     = aaft_surrogate(H, RNG)
        theta_surr = otsu_threshold(H_surr)
        H_surr_det = detrend(H_surr)
        gate_surr  = np.where(H_surr > theta_surr)[0]
        if len(gate_surr) < 3: continue
        s_se, s_acf, s_n = texture_stats(H_surr_det, gate_surr)
        if s_n >= 2:
            if not np.isnan(s_se):  surr_ses.append(s_se)
            if not np.isnan(s_acf): surr_acfs.append(s_acf)

    if len(surr_ses) < 10 or len(surr_acfs) < 10:
        return None

    # z-scores vs surrogate distribution
    def zscore(obs, surr):
        if np.isnan(obs): return np.nan
        mu, sd = np.mean(surr), np.std(surr)
        return (obs - mu) / sd if sd > 1e-10 else np.nan

    # percentile rank (what fraction of surrogates the observed exceeds)
    def pctile(obs, surr, direction):
        if np.isnan(obs): return np.nan
        if direction == 'less':   # prediction: obs < surr
            return float(np.mean(np.array(surr) > obs))
        else:                     # prediction: obs > surr
            return float(np.mean(np.array(surr) < obs))

    return {
        'source':       rec['source'],
        'model':        rec['model'],
        'regime':       rec['regime'],
        'committed_frac': cf,
        'n_windows':    n_win,
        # S1 spectral entropy: prediction obs_se < surr (more concentrated)
        'obs_se':       obs_se,
        'surr_se_mean': float(np.mean(surr_ses)),
        'surr_se_std':  float(np.std(surr_ses)),
        'z_se':         zscore(obs_se, surr_ses),
        'p_se':         pctile(obs_se, surr_ses, 'less'),
        # S2 carrier ACF: prediction obs_acf > surr (more periodic)
        'obs_acf':      obs_acf,
        'surr_acf_mean': float(np.mean(surr_acfs)),
        'surr_acf_std': float(np.std(surr_acfs)),
        'z_acf':        zscore(obs_acf, surr_acfs),
        'p_acf':        pctile(obs_acf, surr_acfs, 'greater'),
    }


# ── output ────────────────────────────────────────────────────────────────────

def write_tsv(rows, path):
    if not rows: print(f"  WARNING: no rows → {path.name}"); return
    keys = list(rows[0].keys())
    with open(path, 'w') as f:
        f.write('\t'.join(keys) + '\n')
        for r in rows: f.write('\t'.join(str(r[k]) for k in keys) + '\n')
    print(f"  wrote {len(rows)} rows → {path.name}")


def write_summary(rows, path):
    cfs = [r['committed_frac'] for r in rows]
    cf_hi = np.percentile(cfs, 67)
    cf_lo = np.percentile(cfs, 33)

    lines = ["=== Exp 23 S0 — AAFT Surrogate Summary ===\n",
             f"N responses with valid surrogate: {len(rows)}",
             f"N_SURR per response: {N_SURR}\n"]

    for label, mask in [
        ('ALL',              lambda r: True),
        ('high-cf (committed)', lambda r: r['committed_frac'] >= cf_hi),
        ('low-cf (leisure)',    lambda r: r['committed_frac'] <= cf_lo),
    ]:
        sub = [r for r in rows if mask(r)]
        if not sub: continue
        lines.append(f"--- {label} (n={len(sub)}) ---")

        for key, pred, direction in [
            ('z_se',  'S1 spectral entropy z (negative = more concentrated than surrogate)', 'negative'),
            ('p_se',  'S1 fraction of surrogates with higher se than observed', 'high = holds'),
            ('z_acf', 'S2 carrier ACF z (positive = more periodic than surrogate)', 'positive'),
            ('p_acf', 'S2 fraction of surrogates with lower acf than observed', 'high = holds'),
        ]:
            vals = [r[key] for r in sub if not np.isnan(r[key])]
            if not vals: continue
            sig = ''
            if 'z_se' in key:
                sig = '✓ HOLDS' if np.mean(vals) < -1.65 else '✗ NULL'
            elif 'p_se' in key:
                sig = '✓' if np.mean(vals) > 0.90 else ''
            elif 'z_acf' in key:
                sig = '✓ HOLDS' if np.mean(vals) > 1.65 else '✗ NULL'
            elif 'p_acf' in key:
                sig = '✓' if np.mean(vals) > 0.90 else ''
            lines.append(f"  {key}: mean={np.mean(vals):+.3f}  median={np.median(vals):+.3f}  {sig}")
            lines.append(f"    ({pred})")

        # Simpson check
        lines.append("")

    # Simpson check across all
    all_z_se  = [r['z_se']  for r in rows if not np.isnan(r['z_se'])]
    hi_z_se   = [r['z_se']  for r in rows if r['committed_frac'] >= cf_hi and not np.isnan(r['z_se'])]
    lo_z_se   = [r['z_se']  for r in rows if r['committed_frac'] <= cf_lo and not np.isnan(r['z_se'])]
    all_z_acf = [r['z_acf'] for r in rows if not np.isnan(r['z_acf'])]
    hi_z_acf  = [r['z_acf'] for r in rows if r['committed_frac'] >= cf_hi and not np.isnan(r['z_acf'])]
    lo_z_acf  = [r['z_acf'] for r in rows if r['committed_frac'] <= cf_lo and not np.isnan(r['z_acf'])]

    def holds(vals, direction):
        if not vals: return False
        m = np.mean(vals)
        return m < -1.65 if direction == 'neg' else m > 1.65

    lines.append("--- VERDICT ---")
    for label, all_v, hi_v, lo_v, direction in [
        ('S1 (spectral entropy)', all_z_se, hi_z_se, lo_z_se, 'neg'),
        ('S2 (carrier ACF)',      all_z_acf, hi_z_acf, lo_z_acf, 'pos'),
    ]:
        agg  = holds(all_v, direction)
        hi_h = holds(hi_v,  direction)
        lo_h = holds(lo_v,  direction)
        if agg and not hi_h and not lo_h:
            verdict = 'SIMPSON — aggregate holds, neither regime alone'
        elif agg or hi_h or lo_h:
            where = ' + '.join([x for x, f in [('aggregate', agg),
                                                 ('committed', hi_h),
                                                 ('leisure', lo_h)] if f])
            verdict = f'HOLDS in: {where}'
        else:
            verdict = 'NULL — inside surrogate distribution'
        lines.append(f"  {label}: {verdict}")

    text = '\n'.join(lines)
    with open(path, 'w') as f: f.write(text)
    print(text)


def make_figures(rows):
    cfs   = [r['committed_frac'] for r in rows]
    cf_hi = np.percentile(cfs, 67)
    cf_lo = np.percentile(cfs, 33)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, zkey, xlabel, vline, pred in [
        (axes[0], 'z_se',  'S1 z-score vs surrogate\n(negative = more concentrated)', -1.65,
         'prediction: z < −1.65'),
        (axes[1], 'z_acf', 'S2 z-score vs surrogate\n(positive = more periodic)',     +1.65,
         'prediction: z > +1.65'),
    ]:
        vals_hi = [r[zkey] for r in rows if r['committed_frac'] >= cf_hi and not np.isnan(r[zkey])]
        vals_lo = [r[zkey] for r in rows if r['committed_frac'] <= cf_lo and not np.isnan(r[zkey])]
        vals_all = [r[zkey] for r in rows if not np.isnan(r[zkey])]
        lo_p, hi_p = np.percentile(vals_all, [2, 98]) if vals_all else (-3, 3)
        bins = np.linspace(lo_p, hi_p, 40)
        if vals_hi: ax.hist(vals_hi, bins=bins, alpha=0.6, label='high-cf', color='steelblue')
        if vals_lo: ax.hist(vals_lo, bins=bins, alpha=0.6, label='low-cf',  color='tomato')
        ax.axvline(vline, color='k', linestyle='--', linewidth=1.2, label=pred)
        ax.axvline(0, color='gray', linestyle=':', linewidth=0.8)
        ax.set_xlabel(xlabel); ax.set_ylabel('responses')
        ax.legend(fontsize=8)

    plt.suptitle(f'Exp 23 S0 — AAFT Surrogate Z-scores (N={N_SURR} surrogates/response)', fontsize=11)
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "surrogate_zscores.png", dpi=150)
    plt.close()
    print("  saved figures/surrogate_zscores.png")


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("Loading logs...")
    records = load_logs()
    print(f"  {len(records)} responses")

    print(f"Running surrogate analysis (N_SURR={N_SURR} per response)...")
    rows = []
    for i, rec in enumerate(records):
        if i % 50 == 0: print(f"  {i}/{len(records)}")
        result = analyse_response(rec)
        if result is not None:
            rows.append(result)

    print(f"  {len(rows)} responses with valid surrogate")
    write_tsv(rows, OUT / "surrogate_zscores.tsv")
    write_summary(rows, OUT / "summary_surrogate.txt")
    make_figures(rows)
    print(f"\nDone. Results in {OUT}/")
