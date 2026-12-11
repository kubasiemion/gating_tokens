"""
Exp 23 Stage 1 — Spike Asymmetry: Pre/Post Gate Correlation Structure

Runs on existing classifier logs. No API calls.

Outputs:
  runs/spike_asymmetry/spike_shapes.tsv
  runs/spike_asymmetry/autocorr.tsv
  runs/spike_asymmetry/crossing_gates.tsv
  runs/spike_asymmetry/summary.txt
  runs/spike_asymmetry/figures/
"""

import json
import numpy as np
import os
import sys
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
OUT = REPO / "runs" / "spike_asymmetry"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)

# ── parameters ───────────────────────────────────────────────────────────────

MIN_TOKENS     = 80
W_FLANK        = 5    # tokens each side for slope measurement
W_AUTOCORR     = 15   # window size for pre/post autocorrelation
CROSSING_HALF  = 10   # tokens each side of crossing to look for gate tokens
NN_P_THRESH    = 0.5  # nn_p threshold for committed/uncommitted classification
POLY_DEG       = 2    # detrend polynomial degree

# ── helpers ──────────────────────────────────────────────────────────────────

def compute_H(top_lps):
    lps = np.array(top_lps)                        # (T, 5)
    probs = np.exp(lps)
    probs /= probs.sum(axis=1, keepdims=True)
    return -(probs * np.log(probs + 1e-12)).sum(axis=1)


def otsu_threshold(H):
    """Otsu threshold on H values."""
    hist, edges = np.histogram(H, bins=50)
    centers = (edges[:-1] + edges[1:]) / 2
    total = hist.sum()
    best_theta, best_var = centers[0], -1.0
    w0 = 0.0
    mu0_sum = 0.0
    mu_total = (hist * centers).sum() / total
    for i, (h, c) in enumerate(zip(hist, centers)):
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


def autocorr_lag1(x):
    if len(x) < 3:
        return np.nan
    x = x - x.mean()
    denom = (x ** 2).sum()
    if denom < 1e-12:
        return np.nan
    return (x[:-1] * x[1:]).sum() / denom


def find_gate_tokens(H, theta):
    """Return indices where H > theta."""
    return np.where(H > theta)[0]


def spike_asymmetry(H, t_peak):
    """
    Entry and exit slopes around t_peak.
    entry_slope: mean dH/dt in [t_peak-W_FLANK, t_peak-1]  (positive = rising)
    exit_slope:  mean -dH/dt in [t_peak+1, t_peak+W_FLANK] (positive = falling)
    """
    T = len(H)
    dH = np.diff(H)  # length T-1; dH[i] = H[i+1] - H[i]

    pre_start  = max(0, t_peak - W_FLANK)
    pre_end    = t_peak - 1            # inclusive
    post_start = t_peak                # dH[t_peak] = H[t_peak+1] - H[t_peak]
    post_end   = min(T - 2, t_peak + W_FLANK - 1)

    if pre_end < pre_start or post_end < post_start:
        return np.nan, np.nan

    entry = dH[pre_start:pre_end + 1].mean()     # should be > 0
    exit_ = (-dH[post_start:post_end + 1]).mean() # should be > 0
    return float(entry), float(exit_)


def find_crossings(nn_p, threshold=NN_P_THRESH):
    """
    Find C→U and U→C crossings from nn_p trace.
    Returns list of (position, direction) where direction in {'C->U', 'U->C'}.
    C = committed = nn_p < threshold  (low p_committed = wait, nn_p IS p_committed)
    """
    crossings = []
    state = 'C' if nn_p[0] < threshold else 'U'
    for i in range(1, len(nn_p)):
        new_state = 'C' if nn_p[i] < threshold else 'U'
        if new_state != state:
            direction = f"{state}->{new_state}"
            crossings.append((i, direction))
            state = new_state
    return crossings


# ── load data ────────────────────────────────────────────────────────────────

def load_logs():
    records = []
    for log_path in LOGS:
        if not log_path.exists():
            print(f"  skip (not found): {log_path.name}")
            continue
        source = log_path.stem
        with open(log_path) as f:
            for line in f:
                entry = json.loads(line)
                responses = entry.get('responses', {})
                for model, r in responses.items():
                    if 'top_logprobs' not in r:
                        continue
                    n_tok = r.get('n_tokens', len(r['top_logprobs']))
                    if n_tok < MIN_TOKENS:
                        continue
                    records.append({
                        'source':    source,
                        'model':     model,
                        'regime':    r.get('full_synth_label', 'unknown'),
                        'top_lps':   r['top_logprobs'],
                        'nn_p':      r.get('nn_p', []),
                        'n_tokens':  n_tok,
                    })
    return records


# ── main analysis ─────────────────────────────────────────────────────────────

def analyse(records):
    spike_rows   = []   # one row per gate token
    autocorr_rows = []  # one row per gate token
    crossing_rows = []  # gate tokens near crossings

    for rec in records:
        H     = compute_H(rec['top_lps'])
        nn_p  = np.array(rec['nn_p']) if rec['nn_p'] else np.full(len(H), np.nan)
        theta = otsu_threshold(H)
        H_det = detrend(H)
        T     = len(H)

        gate_idx = find_gate_tokens(H, theta)
        if len(gate_idx) < 5:
            continue

        # crossings from nn_p
        crossings = []
        if not np.all(np.isnan(nn_p)):
            crossings = find_crossings(nn_p)

        crossing_positions = {pos: dirn for pos, dirn in crossings}

        for g in gate_idx:
            # find local peak in ±3 neighbourhood
            lo = max(0, g - 3)
            hi = min(T - 1, g + 3)
            t_peak = lo + np.argmax(H[lo:hi + 1])

            # ── spike shape ──────────────────────────────────────────────
            entry_slope, exit_slope = spike_asymmetry(H, t_peak)
            if np.isnan(entry_slope) or np.isnan(exit_slope):
                continue
            # skip flat-topped: if H is nearly constant in flank window
            plateau_flag = (np.ptp(H[max(0,t_peak-1):t_peak+2]) < 0.05)

            ratio = exit_slope / entry_slope if abs(entry_slope) > 1e-6 else np.nan

            spike_rows.append({
                'source':        rec['source'],
                'model':         rec['model'],
                'regime':        rec['regime'],
                'gate_pos':      int(g),
                'peak_pos':      int(t_peak),
                'H_peak':        float(H[t_peak]),
                'entry_slope':   entry_slope,
                'exit_slope':    exit_slope,
                'asym_ratio':    ratio,
                'plateau':       int(plateau_flag),
            })

            # ── pre/post autocorrelation ──────────────────────────────────
            pre_start  = g - W_AUTOCORR
            post_end   = g + W_AUTOCORR
            if pre_start < 0 or post_end >= T:
                continue

            pre_win  = H_det[pre_start:g]
            post_win = H_det[g + 1:post_end + 1]

            ac_pre  = autocorr_lag1(pre_win)
            ac_post = autocorr_lag1(post_win)

            autocorr_rows.append({
                'source':      rec['source'],
                'model':       rec['model'],
                'regime':      rec['regime'],
                'gate_pos':    int(g),
                'H_peak':      float(H[t_peak]),
                'ac_pre':      ac_pre,
                'ac_post':     ac_post,
                'delta_ac':    ac_post - ac_pre if not (np.isnan(ac_pre) or np.isnan(ac_post)) else np.nan,
                'pre_std_H':   float(H[pre_start:g].std()),
            })

            # ── crossing association ──────────────────────────────────────
            for c_pos, c_dir in crossing_positions.items():
                if abs(g - c_pos) <= CROSSING_HALF:
                    crossing_rows.append({
                        'source':       rec['source'],
                        'model':        rec['model'],
                        'regime':       rec['regime'],
                        'gate_pos':     int(g),
                        'crossing_pos': int(c_pos),
                        'direction':    c_dir,
                        'asym_ratio':   ratio,
                        'delta_ac':     ac_post - ac_pre if not (np.isnan(ac_pre) or np.isnan(ac_post)) else np.nan,
                    })

    return spike_rows, autocorr_rows, crossing_rows


# ── write outputs ─────────────────────────────────────────────────────────────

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


def write_summary(spike_rows, autocorr_rows, crossing_rows, path):
    def safe_mwu(a, b, alt='greater'):
        a = [x for x in a if not np.isnan(x)]
        b = [x for x in b if not np.isnan(x)]
        if len(a) < 3 or len(b) < 3:
            return np.nan, np.nan
        stat, p = mannwhitneyu(a, b, alternative=alt)
        return stat, p

    lines = []
    lines.append("=== Exp 23 Stage 1 — Spike Asymmetry Summary ===\n")

    # spike shape
    valid = [r for r in spike_rows if not np.isnan(r['asym_ratio']) and not r['plateau']]
    ratios = [r['asym_ratio'] for r in valid]
    lines.append(f"Gate tokens analysed: {len(spike_rows)}")
    lines.append(f"  plateau excluded: {sum(r['plateau'] for r in spike_rows)}")
    lines.append(f"  valid for asymmetry: {len(valid)}")
    if ratios:
        lines.append(f"\nSpike asymmetry ratio (exit/entry slope):")
        lines.append(f"  mean  = {np.mean(ratios):+.3f}")
        lines.append(f"  median= {np.median(ratios):+.3f}")
        lines.append(f"  >1 fraction = {np.mean(np.array(ratios)>1):.3f}")
        # vs null (ratio=1): one-sample via MWU against constant 1
        _, p_gt1 = safe_mwu(ratios, [1.0]*len(ratios), alt='greater')
        lines.append(f"  MWU p(ratio>1) = {p_gt1:.4f}")

        # by regime
        for regime in ['bullshit', 'wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']:
            rs = [r['asym_ratio'] for r in valid if r['regime'] == regime and not np.isnan(r['asym_ratio'])]
            if rs:
                lines.append(f"  {regime}: n={len(rs)}, mean={np.mean(rs):.3f}")

    # autocorrelation
    valid_ac = [r for r in autocorr_rows if not np.isnan(r['delta_ac'])]
    deltas = [r['delta_ac'] for r in valid_ac]
    lines.append(f"\nPre/post autocorrelation (lag 1, detrended H):")
    lines.append(f"  valid windows: {len(valid_ac)}")
    if deltas:
        lines.append(f"  mean delta_ac (post-pre) = {np.mean(deltas):+.4f}")
        lines.append(f"  median                    = {np.median(deltas):+.4f}")
        lines.append(f"  >0 fraction               = {np.mean(np.array(deltas)>0):.3f}")
        pres  = [r['ac_pre']  for r in valid_ac]
        posts = [r['ac_post'] for r in valid_ac]
        _, p_ac = safe_mwu(posts, pres, alt='greater')
        lines.append(f"  MWU p(post>pre) = {p_ac:.4f}")

    # crossings
    if crossing_rows:
        cu = [r['asym_ratio'] for r in crossing_rows if r['direction']=='C->U' and not np.isnan(r['asym_ratio'])]
        uc = [r['asym_ratio'] for r in crossing_rows if r['direction']=='U->C' and not np.isnan(r['asym_ratio'])]
        lines.append(f"\nCrossing gate tokens:")
        lines.append(f"  C->U: n={len(cu)}, mean_ratio={np.mean(cu):.3f}" if cu else "  C->U: n=0")
        lines.append(f"  U->C: n={len(uc)}, mean_ratio={np.mean(uc):.3f}" if uc else "  U->C: n=0")
        if cu and uc:
            _, p_cross = safe_mwu(uc, cu, alt='greater')
            lines.append(f"  MWU p(U->C ratio > C->U ratio) = {p_cross:.4f}")

    # verdict
    lines.append("\n--- VERDICT ---")
    if ratios and deltas:
        asym_holds = np.mean(np.array(ratios) > 1) > 0.55
        ac_holds   = np.mean(np.array(deltas) > 0) > 0.55
        if asym_holds and ac_holds:
            lines.append("BOTH HOLD: spike asymmetry and autocorrelation increase both present.")
        elif asym_holds:
            lines.append("PARTIAL: spike asymmetry holds; autocorrelation increase absent.")
        elif ac_holds:
            lines.append("PARTIAL: autocorrelation increase holds; spike asymmetry absent.")
        else:
            lines.append("NEITHER: no evidence for synchronization asymmetry in either measure.")
    else:
        lines.append("INSUFFICIENT DATA")

    text = '\n'.join(lines)
    with open(path, 'w') as f:
        f.write(text)
    print(text)


def make_figures(spike_rows, autocorr_rows, crossing_rows):
    # fig 1: asymmetry ratio distribution by regime
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    valid = [r for r in spike_rows if not np.isnan(r['asym_ratio']) and not r['plateau']]
    committed_labels = {'wired_tight', 'wired_prose'}
    leisure_labels   = {'bullshit', 'shallow_vacuum', 'deep_vacuum'}

    ratios_c = [r['asym_ratio'] for r in valid if r['regime'] in committed_labels]
    ratios_l = [r['asym_ratio'] for r in valid if r['regime'] in leisure_labels]
    ratios_all = [r['asym_ratio'] for r in valid]

    ax = axes[0]
    bins = np.linspace(np.percentile(ratios_all, 2) if ratios_all else 0,
                       np.percentile(ratios_all, 98) if ratios_all else 2, 40)
    if ratios_c: ax.hist(ratios_c, bins=bins, alpha=0.6, label='committed', color='steelblue')
    if ratios_l: ax.hist(ratios_l, bins=bins, alpha=0.6, label='leisure',   color='tomato')
    ax.axvline(1.0, color='k', linestyle='--', linewidth=1, label='ratio=1 (symmetric)')
    ax.set_xlabel('asymmetry ratio (exit/entry slope)')
    ax.set_ylabel('count')
    ax.set_title('Spike shape asymmetry by regime')
    ax.legend()

    # fig 2: pre vs post autocorrelation scatter
    ax = axes[1]
    valid_ac = [r for r in autocorr_rows if not np.isnan(r['delta_ac'])]
    pres  = [r['ac_pre']  for r in valid_ac]
    posts = [r['ac_post'] for r in valid_ac]
    colors = ['steelblue' if r['regime'] in committed_labels else
              'tomato'    if r['regime'] in leisure_labels   else
              'gray' for r in valid_ac]
    if pres:
        ax.scatter(pres, posts, c=colors, alpha=0.3, s=8)
        lim = [min(min(pres), min(posts)), max(max(pres), max(posts))]
        ax.plot(lim, lim, 'k--', linewidth=1, label='pre=post')
        ax.set_xlabel('pre-gate autocorrelation (lag 1)')
        ax.set_ylabel('post-gate autocorrelation (lag 1)')
        ax.set_title('Pre/post H autocorrelation')
        ax.legend()

    plt.tight_layout()
    plt.savefig(OUT / "figures" / "asymmetry.png", dpi=150)
    plt.close()

    # fig 3: crossing comparison
    if crossing_rows:
        cu = [r['asym_ratio'] for r in crossing_rows if r['direction']=='C->U' and not np.isnan(r['asym_ratio'])]
        uc = [r['asym_ratio'] for r in crossing_rows if r['direction']=='U->C' and not np.isnan(r['asym_ratio'])]
        fig, ax = plt.subplots(figsize=(6, 5))
        data = [x for x in [cu, uc] if x]
        labels = [l for l, x in [('C→U', cu), ('U→C', uc)] if x]
        if data:
            ax.boxplot(data, labels=labels)
            ax.axhline(1.0, color='k', linestyle='--', linewidth=1)
            ax.set_ylabel('asymmetry ratio')
            ax.set_title('Spike asymmetry at crossing gate tokens')
            plt.tight_layout()
            plt.savefig(OUT / "figures" / "crossing_compare.png", dpi=150)
        plt.close()


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("Loading logs...")
    records = load_logs()
    print(f"  {len(records)} responses after filtering (n_tokens >= {MIN_TOKENS})")

    print("Analysing...")
    spike_rows, autocorr_rows, crossing_rows = analyse(records)

    print("Writing outputs...")
    write_tsv(spike_rows,    OUT / "spike_shapes.tsv")
    write_tsv(autocorr_rows, OUT / "autocorr.tsv")
    write_tsv(crossing_rows, OUT / "crossing_gates.tsv")
    write_summary(spike_rows, autocorr_rows, crossing_rows, OUT / "summary.txt")
    make_figures(spike_rows, autocorr_rows, crossing_rows)

    print(f"\nDone. Results in {OUT}/")
