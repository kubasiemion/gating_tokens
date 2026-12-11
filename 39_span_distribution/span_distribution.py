#!/usr/bin/env python3
"""
span_distribution.py — Experiment 39: span-length distribution shape.

Fits exponential, power-law, and log-normal to coarse and micro span lengths
from Exp 38. Tests whether reasoning spans are power-law tailed (long-range
coupling) or exponential (independent events).

Data: experiments/38_span_lengths/results/span_lengths.json

Usage (from 39_span_distribution/):
    python span_distribution.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

DATA = (Path(__file__).parent.parent / "38_span_lengths" /
        "results" / "span_lengths.json")
OUT_DIR = Path(__file__).parent / "results"


# ── Distribution fitting ───────────────────────────────────────────────────────

def fit_exponential(data, x_min):
    """MLE exponential fit above x_min. Rate λ = 1 / mean(x - x_min)."""
    x = np.array([d for d in data if d >= x_min], dtype=float)
    if len(x) < 5:
        return None
    shifted = x - x_min
    lam = 1.0 / shifted.mean()
    log_like = len(x) * np.log(lam) - lam * shifted.sum()
    ks, p = stats.kstest(shifted, stats.expon(scale=1/lam).cdf)
    return {'name': 'exponential', 'n': len(x), 'x_min': x_min,
            'lambda': lam, 'mean': 1/lam + x_min,
            'log_like': log_like, 'ks': ks, 'ks_p': p}


def fit_powerlaw(data, x_min=None):
    """
    Clauset et al. 2009 MLE power-law fit.
    If x_min is None, estimate it as the sample minimum.
    α_hat = 1 + n / Σ ln(x_i / x_min)
    """
    x = np.array(data, dtype=float)
    if x_min is None:
        x_min = x.min()
    x = x[x >= x_min]
    n = len(x)
    if n < 5:
        return None
    alpha = 1.0 + n / np.sum(np.log(x / x_min))
    log_like = n * np.log(alpha - 1) - n * np.log(x_min) - alpha * np.sum(np.log(x / x_min))
    # KS against fitted Pareto
    pareto = stats.pareto(b=alpha - 1, scale=x_min)
    ks, p = stats.kstest(x, pareto.cdf)
    return {'name': 'power_law', 'n': n, 'x_min': x_min,
            'alpha': alpha, 'log_like': log_like, 'ks': ks, 'ks_p': p}


def optimal_xmin_powerlaw(data):
    """
    Clauset et al. 2009 optimal x_min: scan candidate x_min values and pick
    the one that minimises the KS statistic between data and fitted power law.
    Returns fit dict with optimal x_min, plus the scan for inspection.
    """
    x = np.array(sorted(data), dtype=float)
    candidates = np.unique(x)
    # Need at least 5 points above x_min
    candidates = candidates[: len(candidates) - 4]
    if len(candidates) == 0:
        return None, []
    best_ks = np.inf
    best_fit = None
    scan = []
    for xm in candidates:
        f = fit_powerlaw(x, x_min=xm)
        if f is None:
            continue
        scan.append({'x_min': float(xm), 'n': f['n'], 'alpha': f['alpha'], 'ks': f['ks']})
        if f['ks'] < best_ks:
            best_ks = f['ks']
            best_fit = f
    return best_fit, scan


def fit_lognormal(data, x_min):
    """MLE log-normal fit above x_min."""
    x = np.array([d for d in data if d >= x_min], dtype=float)
    if len(x) < 5:
        return None
    log_x = np.log(x)
    mu, sigma = log_x.mean(), log_x.std(ddof=1)
    log_like = stats.lognorm(s=sigma, scale=np.exp(mu)).logpdf(x).sum()
    ks, p = stats.kstest(x, stats.lognorm(s=sigma, scale=np.exp(mu)).cdf)
    return {'name': 'log_normal', 'n': len(x), 'x_min': x_min,
            'mu': mu, 'sigma': sigma,
            'mean_implied': np.exp(mu + sigma**2/2),
            'log_like': log_like, 'ks': ks, 'ks_p': p}


def fit_all(data, x_min, label):
    """Fit all three distributions and print comparison."""
    data_arr = np.array([d for d in data if d >= x_min], dtype=float)
    n = len(data_arr)
    if n < 5:
        print(f"  {label}: too few points (n={n})")
        return {}

    exp_f = fit_exponential(data, x_min)
    pow_f = fit_powerlaw(data, x_min)
    log_f = fit_lognormal(data, x_min)

    print(f"\n  {label}  (n={n}, x_min={x_min})")
    print(f"  {'Distribution':15s}  {'log-like':>12s}  {'KS stat':>8s}  {'KS p':>8s}  {'param':>20s}")
    print(f"  {'-'*15}  {'-'*12}  {'-'*8}  {'-'*8}  {'-'*20}")

    results = {}
    for f in [exp_f, pow_f, log_f]:
        if f is None:
            continue
        if f['name'] == 'exponential':
            param = f"λ={f['lambda']:.4f}"
        elif f['name'] == 'power_law':
            param = f"α={f['alpha']:.3f}"
        else:
            param = f"μ={f['mu']:.3f} σ={f['sigma']:.3f}"
        print(f"  {f['name']:15s}  {f['log_like']:>12.2f}  {f['ks']:>8.4f}"
              f"  {f['ks_p']:>8.4f}  {param:>20s}")
        results[f['name']] = f

    # Verdict: which fits best by KS?
    if results:
        best = min(results.values(), key=lambda f: f['ks'])
        print(f"  → Best fit by KS: {best['name']} (KS={best['ks']:.4f})")

        # Log-likelihood ratio: power-law vs exponential
        if 'power_law' in results and 'exponential' in results:
            ll_ratio = results['power_law']['log_like'] - results['exponential']['log_like']
            print(f"  → LL ratio (power_law − exponential): {ll_ratio:+.2f}"
                  f"  ({'power-law preferred' if ll_ratio > 0 else 'exponential preferred'})")

    return results


# ── CCDF analysis (text-based) ────────────────────────────────────────────────

def ccdf_text(data, x_min, label, n_bins=12):
    """Print CCDF values on a log scale for visual assessment."""
    x = sorted([d for d in data if d >= x_min])
    n = len(x)
    if n < 5:
        return
    # Log-spaced bins from x_min to max
    edges = np.unique(np.floor(np.logspace(
        np.log10(x_min), np.log10(max(x) + 1), n_bins)).astype(int))
    print(f"\n  {label} CCDF (log scale — straight line = power law):")
    print(f"  {'L':>6s}  {'P(X>L)':>8s}  {'log(L)':>7s}  {'log(P)':>7s}")
    for L in edges:
        p = sum(1 for xi in x if xi > L) / n
        if p > 0:
            print(f"  {L:>6d}  {p:>8.4f}  {np.log10(L):>7.3f}  {np.log10(p):>7.3f}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if not DATA.exists():
        print(f"ERROR: {DATA} not found. Run Exp 38 first.")
        return

    with open(DATA) as f:
        d = json.load(f)

    per_resp = d['per_response']

    # Collect span arrays
    r_coarse = [l for r in per_resp if r['label'] == 'reasoning'
                  for l in r['coarse_lengths']]
    b_coarse = [l for r in per_resp if r['label'] == 'bullshit'
                  for l in r['coarse_lengths']]
    r_commit = [l for r in per_resp if r['label'] == 'reasoning'
                  for l in r['coarse_committed']]
    b_commit = [l for r in per_resp if r['label'] == 'bullshit'
                  for l in r['coarse_committed']]
    r_micro  = [l for r in per_resp if r['label'] == 'reasoning'
                  for l in r['micro_lengths']]
    b_micro  = [l for r in per_resp if r['label'] == 'bullshit'
                  for l in r['micro_lengths']]

    print(f"Span counts:")
    print(f"  coarse (all): reasoning={len(r_coarse)}, bullshit={len(b_coarse)}")
    print(f"  committed:    reasoning={len(r_commit)}, bullshit={len(b_commit)}")
    print(f"  micro:        reasoning={len(r_micro)}, bullshit={len(b_micro)}")

    # ── Coarse span fits ───────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("COARSE SPANS — fixed x_min=15  (θ=0.50 gh-crossings)")
    X_MIN_COARSE = 15

    all_fits = {}
    print("\n--- All coarse spans ---")
    all_fits['r_coarse'] = fit_all(r_coarse, X_MIN_COARSE, "reasoning (all)")
    all_fits['b_coarse'] = fit_all(b_coarse, X_MIN_COARSE, "bullshit (all)")

    print(f"\n--- Committed spans only (primary — matches READING_GUIDE 241/64) ---")
    all_fits['r_commit'] = fit_all(r_commit, X_MIN_COARSE, "reasoning (committed)")
    all_fits['b_commit'] = fit_all(b_commit, X_MIN_COARSE, "bullshit (committed)")

    # ── Optimal x_min scan (Clauset 2009) ─────────────────────────────────────
    print(f"\n{'='*65}")
    print("COARSE SPANS — optimal x_min scan (Clauset 2009 method)")
    opt_fits = {}
    for label, data in [("reasoning committed", r_commit), ("bullshit committed", b_commit),
                        ("reasoning all",       r_coarse), ("bullshit all",       b_coarse)]:
        best, scan = optimal_xmin_powerlaw(data)
        if best is None:
            print(f"\n  {label}: scan failed")
            continue
        opt_fits[label] = best
        print(f"\n  {label}  (n_scan={len(scan)}):")
        print(f"    optimal x_min={best['x_min']:.0f}  n_tail={best['n']}  "
              f"α={best['alpha']:.3f}  KS={best['ks']:.4f}")
        # also fit exponential at optimal x_min for comparison
        exp_opt = fit_exponential(data, best['x_min'])
        if exp_opt:
            ll_r = best['log_like'] - exp_opt['log_like']
            print(f"    LL(PL−EXP) at optimal x_min = {ll_r:+.2f}  "
                  f"({'power-law preferred' if ll_r > 0 else 'exponential preferred'})")

    # ── CCDF text ──────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("CCDF (log-log — straight line = power law)")
    ccdf_text(r_commit, X_MIN_COARSE, "reasoning committed")
    ccdf_text(b_commit, X_MIN_COARSE, "bullshit committed")
    ccdf_text(r_coarse, X_MIN_COARSE, "reasoning all coarse")

    # ── Micro span fits — two x_min values ────────────────────────────────────
    print(f"\n{'='*65}")
    print("MICRO SPANS (lib32 gate peaks)")
    print("\n--- x_min=2 (full observable range) ---")
    all_fits['r_micro_2'] = fit_all(r_micro, 2, "reasoning micro (x_min=2)")
    all_fits['b_micro_2'] = fit_all(b_micro, 2, "bullshit micro (x_min=2)")

    print("\n--- x_min=6 (above token clock ceiling; tail only) ---")
    all_fits['r_micro_6'] = fit_all(r_micro, 6, "reasoning micro (x_min=6)")
    all_fits['b_micro_6'] = fit_all(b_micro, 6, "bullshit micro (x_min=6)")

    ccdf_text(r_micro, 2, "reasoning micro")
    ccdf_text(b_micro, 2, "bullshit micro")

    # ── P39 verdicts ──────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("PREDICTION VERDICTS")
    print("(DP criticality frame: reasoning near-critical → PL; bullshit sub-critical → EXP)")
    print("Primary: committed spans; secondary: all coarse.")

    def best_fit(fits):
        if not fits: return 'n/a', None
        return min(fits.items(), key=lambda kv: kv[1]['ks'])

    def ll_ratio(fits):
        if 'power_law' not in fits or 'exponential' not in fits:
            return float('nan')
        return fits['power_law']['log_like'] - fits['exponential']['log_like']

    def verdict_block(fits_primary, fits_secondary, label_p, label_s, pred_num, pred_text):
        r_p_name, _ = best_fit(fits_primary)
        r_s_name, _ = best_fit(fits_secondary)
        ll_p = ll_ratio(fits_primary)
        ll_s = ll_ratio(fits_secondary)
        a_p = fits_primary.get('power_law', {}).get('alpha', float('nan'))
        a_s = fits_secondary.get('power_law', {}).get('alpha', float('nan'))
        print(f"\n{pred_num}: {pred_text}")
        print(f"  primary   ({label_p}):   best={r_p_name}  LL(PL−EXP)={ll_p:+.2f}  α={a_p:.3f}")
        print(f"  secondary ({label_s}): best={r_s_name}  LL(PL−EXP)={ll_s:+.2f}  α={a_s:.3f}")
        confirmed = ll_p > 0
        print(f"  {'CONFIRMED' if confirmed else 'NOT CONFIRMED (exponential preferred on primary)'}")
        return confirmed, a_p

    confirmed_1, r_alpha_commit = verdict_block(
        all_fits.get('r_commit', {}), all_fits.get('r_coarse', {}),
        "reasoning committed", "reasoning all",
        "P39_1", "reasoning coarse spans → power-law tail?")

    confirmed_1b, b_alpha_commit = verdict_block(
        all_fits.get('b_commit', {}), all_fits.get('b_coarse', {}),
        "bullshit committed", "bullshit all",
        "P39_2", "bullshit tail shallower than reasoning? (DP: bullshit → exponential)")

    confirmed_2 = (np.isfinite(r_alpha_commit) and np.isfinite(b_alpha_commit)
                   and r_alpha_commit < b_alpha_commit)
    print(f"\n  α comparison: reasoning={r_alpha_commit:.3f}  bullshit={b_alpha_commit:.3f}  "
          f"{'reasoning heavier (α_r < α_b)' if confirmed_2 else 'similar or inverted'}")

    r_micro_2_name, _ = best_fit(all_fits.get('r_micro_2', {}))
    r_micro_6_name, _ = best_fit(all_fits.get('r_micro_6', {}))
    confirmed_3 = r_micro_6_name != 'power_law'
    print(f"\nP39_3: micro spans NOT power-law?")
    print(f"  x_min=2: {r_micro_2_name}   x_min=6 (primary): {r_micro_6_name}")
    print(f"  {'CONFIRMED' if confirmed_3 else 'NOT CONFIRMED'} (primary = x_min=6 above token clock)")

    print(f"\nP39_4: reasoning α < bullshit α (reasoning heavier tail)?")
    print(f"  {'CONFIRMED' if confirmed_2 else 'NOT CONFIRMED'}  "
          f"(α_r_commit={r_alpha_commit:.3f} vs α_b_commit={b_alpha_commit:.3f})")

    # ── Save ──────────────────────────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "span_distribution.json"

    def clean(d):
        return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                for k, v in d.items() if not callable(v)}

    saved = {
        'fits': {k: {n: clean(f) for n, f in v.items()} for k, v in all_fits.items()},
        'optimal_xmin': {k: clean(v) for k, v in opt_fits.items()},
    }
    with open(out, 'w') as f:
        json.dump(saved, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == '__main__':
    main()
