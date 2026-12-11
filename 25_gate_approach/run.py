"""
Exp 25 — Gate Approach Dynamics

Tests whether H(t) in the approach window before gate tokens shows escalating
|dH| and decreasing sign-alternation (Conjecture B: ratcheting toward commitment),
compared to the outer pre-gate window and against AAFT surrogate null.

Conjectures:
  A  — tic-tok oscillation (PRE-FALSIFIED: sign-alternation does not increase)
  B  — ratcheting approach: |dH| escalates, alt_rate decreases in [-8,0] vs [-16,-8]
  C  — lag-1 ACF gradient: acf_lag1 increases (less sign-flip) approaching gate
  D  — escalation ratio correlates with committed_frac

Outputs: runs/gate_approach/
"""

import json
import numpy as np
from pathlib import Path
from scipy.stats import mannwhitneyu, wilcoxon, spearmanr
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
OUT     = REPO / "runs" / "gate_approach"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)

# ── parameters ────────────────────────────────────────────────────────────────

MIN_TOKENS   = 80
W            = 20       # profile half-window (must be ≥ 16)
MIN_GATE_SEP = W + 2
N_SURR       = 100
RNG          = np.random.default_rng(42)

# window slice definitions (as offsets relative to gate = 0)
OUTER = list(range(-16, -8))   # 8 tokens
INNER = list(range(-8,  0))    # 8 tokens  (excludes gate itself)
POST  = list(range( 8,  16))   # 8 tokens

# ── helpers ───────────────────────────────────────────────────────────────────

def compute_H(top_lps):
    lps = np.array(top_lps, dtype=float)
    p = np.exp(lps)
    p /= p.sum(axis=1, keepdims=True)
    return -(p * np.log(p + 1e-12)).sum(axis=1)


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


def aaft_surrogate(H, rng):
    n = len(H)
    ranks = np.argsort(np.argsort(H))
    gaussian = np.sort(rng.standard_normal(n))[ranks]
    ft = np.fft.rfft(gaussian)
    phases = rng.uniform(0, 2 * np.pi, len(ft))
    phases[0] = 0.0
    if n % 2 == 0: phases[-1] = 0.0
    ft_rand = np.abs(ft) * np.exp(1j * phases)
    rand_g = np.fft.irfft(ft_rand, n=n)
    return np.sort(H)[np.argsort(np.argsort(rand_g))]


def window_stats(H_seg, offsets):
    """
    H_seg: full aligned profile, index 0 = offset -W.
    offsets: list of offsets to extract (e.g. OUTER = [-16..-9]).
    Returns dict of stats for this window.
    """
    idx = [o + W for o in offsets]   # convert offset to profile index
    vals = H_seg[idx]
    dh = np.diff(vals)
    if len(dh) < 2:
        return dict(mean_H=np.nan, mean_abs_dH=np.nan,
                    alt_rate=np.nan, acf_lag1=np.nan)

    mean_abs_dH = float(np.mean(np.abs(dh)))
    alt_rate = float(np.mean(dh[:-1] * dh[1:] < 0))

    # lag-1 ACF
    x = vals - vals.mean()
    denom = (x ** 2).sum()
    acf_lag1 = float((x[:-1] * x[1:]).sum() / denom) if denom > 1e-12 else np.nan

    return dict(mean_H=float(vals.mean()),
                mean_abs_dH=mean_abs_dH,
                alt_rate=alt_rate,
                acf_lag1=acf_lag1)


def gate_stats_from_H(H, all_gates, T):
    """Collect per-gate window stats. Returns list of dicts."""
    rows = []
    last = -MIN_GATE_SEP
    for g in all_gates:
        if g - last < MIN_GATE_SEP: continue
        if g - W < 0 or g + W >= T: continue
        last = g

        seg = H[g - W : g + W + 1]   # length 2W+1

        outer_s = window_stats(seg, OUTER)
        inner_s = window_stats(seg, INNER)
        post_s  = window_stats(seg, POST)

        esc_ratio = (inner_s['mean_abs_dH'] / outer_s['mean_abs_dH']
                     if outer_s['mean_abs_dH'] > 1e-8 else np.nan)

        rows.append(dict(gate_pos=int(g),
                         H_gate=float(H[g]),
                         outer_abs_dH=outer_s['mean_abs_dH'],
                         inner_abs_dH=inner_s['mean_abs_dH'],
                         post_abs_dH =post_s['mean_abs_dH'],
                         outer_alt=outer_s['alt_rate'],
                         inner_alt=inner_s['alt_rate'],
                         post_alt =post_s['alt_rate'],
                         outer_acf=outer_s['acf_lag1'],
                         inner_acf=inner_s['acf_lag1'],
                         post_acf =post_s['acf_lag1'],
                         escalation_ratio=esc_ratio))
    return rows


def aggregate_z(obs_list, surr_lists):
    """
    obs_list: list of per-response mean observed stats.
    surr_lists: list of (list of N_SURR surrogate means) per response.
    Returns array of z-scores.
    """
    zs = []
    for obs, surr in zip(obs_list, surr_lists):
        if not surr or np.isnan(obs): continue
        mu = np.mean(surr); sd = np.std(surr, ddof=1)
        if sd < 1e-10: continue
        zs.append((obs - mu) / sd)
    return np.array(zs)


# ── load responses ─────────────────────────────────────────────────────────────

def load_records():
    records = []
    for log_path in LOGS:
        if not log_path.exists(): continue
        with open(log_path) as f:
            for line in f:
                if not line.strip(): continue
                entry = json.loads(line)
                for model, resp in entry.get("responses", {}).items():
                    lps = resp.get("top_logprobs")
                    if lps and len(lps) >= MIN_TOKENS:
                        records.append({"source": log_path.stem,
                                        "model": model, "top_lps": lps})
    if RAW_DIR.exists():
        for fp in sorted(RAW_DIR.glob("*.json")):
            try:
                entry = json.loads(fp.read_text())
                lps = entry.get("top_logprobs")
                if lps and len(lps) >= MIN_TOKENS:
                    records.append({"source": fp.stem,
                                    "model": entry.get("model", "unknown"),
                                    "top_lps": lps})
            except Exception:
                continue
    return records


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    records = load_records()
    print(f"Loaded {len(records)} responses")

    all_gate_rows = []
    surr_esc_obs, surr_esc_null = [], []
    surr_alt_obs, surr_alt_null = [], []
    surr_acf_obs, surr_acf_null = [], []
    skipped = 0

    for i, rec in enumerate(records):
        if i % 100 == 0: print(f"  {i}/{len(records)} ...")

        H   = compute_H(rec["top_lps"])
        T   = len(H)
        theta = otsu_threshold(H)
        all_gates = np.where(H > theta)[0]
        committed_frac = float(np.mean(H <= theta))

        rows = gate_stats_from_H(H, all_gates, T)
        if len(rows) < 3:
            skipped += 1
            continue

        for r in rows:
            r["source"] = rec["source"]
            r["model"]  = rec["model"]
            r["committed_frac"] = committed_frac
        all_gate_rows.extend(rows)

        # observed per-response means (for surrogate z-scoring)
        obs_esc = np.nanmean([r["escalation_ratio"] for r in rows])
        obs_alt = np.nanmean([r["inner_alt"] - r["outer_alt"] for r in rows])
        obs_acf = np.nanmean([r["inner_acf"] - r["outer_acf"] for r in rows])

        # AAFT surrogates
        surr_esc_resp, surr_alt_resp, surr_acf_resp = [], [], []
        for _ in range(N_SURR):
            sH    = aaft_surrogate(H, RNG)
            srows = gate_stats_from_H(sH, all_gates, T)
            if len(srows) < 3: continue
            surr_esc_resp.append(np.nanmean([r["escalation_ratio"]            for r in srows]))
            surr_alt_resp.append(np.nanmean([r["inner_alt"] - r["outer_alt"] for r in srows]))
            surr_acf_resp.append(np.nanmean([r["inner_acf"] - r["outer_acf"] for r in srows]))

        surr_esc_obs.append(obs_esc); surr_esc_null.append(surr_esc_resp)
        surr_alt_obs.append(obs_alt); surr_alt_null.append(surr_alt_resp)
        surr_acf_obs.append(obs_acf); surr_acf_null.append(surr_acf_resp)

    print(f"Done: {len(all_gate_rows)} gate tokens, {skipped} responses skipped")

    # ── write approach.tsv ────────────────────────────────────────────────────
    cols = ["source","model","committed_frac","gate_pos","H_gate",
            "outer_abs_dH","inner_abs_dH","post_abs_dH",
            "outer_alt","inner_alt","post_alt",
            "outer_acf","inner_acf","post_acf","escalation_ratio"]
    with open(OUT / "approach.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in all_gate_rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")

    # ── surrogate z-scores ────────────────────────────────────────────────────
    z_esc = aggregate_z(surr_esc_obs, surr_esc_null)
    z_alt = aggregate_z(surr_alt_obs, surr_alt_null)
    z_acf = aggregate_z(surr_acf_obs, surr_acf_null)

    with open(OUT / "surrogate_z.tsv", "w") as f:
        f.write("z_escalation\tz_alt\tz_acf\n")
        for a, b, c in zip(z_esc, z_alt, z_acf):
            f.write(f"{a}\t{b}\t{c}\n")

    # ── aggregate analysis ────────────────────────────────────────────────────
    cfs = np.array([r["committed_frac"] for r in all_gate_rows])
    t33, t67 = np.percentile(cfs, 33), np.percentile(cfs, 67)

    def subset(lo, hi): return [r for r in all_gate_rows if lo <= r["committed_frac"] < hi]
    high = subset(t67, 2.0); mid = subset(t33, t67); low = subset(0.0, t33)

    def describe(label, rows):
        if not rows: return f"{label}: empty\n"
        n = len(rows)
        esc = np.array([r["escalation_ratio"] for r in rows if not np.isnan(r["escalation_ratio"])])
        inner_dh = np.array([r["inner_abs_dH"] for r in rows])
        outer_dh = np.array([r["outer_abs_dH"] for r in rows])
        post_dh  = np.array([r["post_abs_dH"]  for r in rows])
        inner_alt= np.array([r["inner_alt"]     for r in rows])
        outer_alt= np.array([r["outer_alt"]     for r in rows])
        inner_acf= np.array([r["inner_acf"]     for r in rows if not np.isnan(r["inner_acf"])])
        outer_acf= np.array([r["outer_acf"]     for r in rows if not np.isnan(r["outer_acf"])])

        diff_dh  = inner_dh - outer_dh
        diff_alt = inner_alt - outer_alt
        diff_acf = np.array([r["inner_acf"] - r["outer_acf"] for r in rows
                              if not np.isnan(r["inner_acf"]) and not np.isnan(r["outer_acf"])])

        try: _, p_dh  = wilcoxon(diff_dh,  alternative='greater')
        except: p_dh = np.nan
        try: _, p_alt = wilcoxon(diff_alt, alternative='less')   # expect decrease
        except: p_alt = np.nan
        try: _, p_acf = wilcoxon(diff_acf, alternative='greater')  # expect increase
        except: p_acf = np.nan

        s = f"{label}  n={n}\n"
        s += f"  mean |dH|:  outer={outer_dh.mean():.4f}  inner={inner_dh.mean():.4f}  post={post_dh.mean():.4f}\n"
        s += f"  Δ|dH| (inner-outer): {diff_dh.mean():+.4f}   Wilcoxon(inner>outer) p={p_dh:.4f}\n"
        s += f"  alt_rate:   outer={outer_alt.mean():.3f}  inner={inner_alt.mean():.3f}\n"
        s += f"  Δalt (inner-outer): {diff_alt.mean():+.3f}   Wilcoxon(inner<outer) p={p_alt:.4f}\n"
        s += f"  acf_lag1:   outer={outer_acf.mean():.3f}  inner={inner_acf.mean():.3f}\n"
        s += f"  Δacf (inner-outer): {diff_acf.mean():+.3f}   Wilcoxon(inner>outer) p={p_acf:.4f}\n"
        if len(esc) > 0:
            s += f"  escalation_ratio: mean={esc.mean():.3f}  median={np.median(esc):.3f}\n"
        return s

    # regime interaction
    def regime_int(high_rows, low_rows, key):
        h = [r[key] for r in high_rows if not np.isnan(r[key])]
        l = [r[key] for r in low_rows  if not np.isnan(r[key])]
        if not h or not l: return "  insufficient data\n"
        _, p = mannwhitneyu(h, l, alternative='greater')
        return f"  {key} high-cf > low-cf: p={p:.4f}  high={np.mean(h):.4f}  low={np.mean(l):.4f}\n"

    # Conjecture D: escalation ~ committed_frac
    esc_arr = np.array([r["escalation_ratio"] for r in all_gate_rows
                         if not np.isnan(r["escalation_ratio"])])
    cf_arr  = np.array([r["committed_frac"] for r in all_gate_rows
                         if not np.isnan(r["escalation_ratio"])])
    rho_D, p_D = spearmanr(cf_arr, esc_arr)

    # ── figures ───────────────────────────────────────────────────────────────

    # Fig 1: mean |dH| profile across offsets (computed at each offset as consecutive diff)
    # We'll show mean |H(t) - H(t-1)| at each token offset from -19 to +19
    prof_rows = all_gate_rows
    # Load full H profiles from profiles.tsv if available, else skip
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, rows, lbl in [(axes[0], all_gate_rows, "ALL"),
                           (axes[1], high, "high-cf"),
                           (axes[2], low,  "low-cf")]:
        outer_v = np.array([[r["outer_abs_dH"], r["inner_abs_dH"], r["post_abs_dH"]] for r in rows])
        mu = outer_v.mean(0); se = outer_v.std(0) / np.sqrt(len(rows))
        ax.bar(["outer\n[-16,-8]", "inner\n[-8,0]", "post\n[+8,+16]"],
               mu, yerr=2*se, capsize=4, color=['steelblue','darkorange','gray'])
        ax.set_title(f"{lbl} (n={len(rows)})")
        ax.set_ylabel("mean |dH|")
    fig.suptitle("Exp 25 — Mean |dH| by window")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "abs_dH_windows.png", dpi=120)
    plt.close()

    # Fig 2: escalation ratio vs committed_frac (scatter + binned mean)
    fig, ax = plt.subplots(figsize=(7, 4))
    cf_bins = np.linspace(0, 1, 11)
    bin_means, bin_centers = [], []
    for lo, hi in zip(cf_bins[:-1], cf_bins[1:]):
        mask = (cf_arr >= lo) & (cf_arr < hi)
        if mask.sum() > 10:
            bin_means.append(esc_arr[mask].mean())
            bin_centers.append((lo + hi) / 2)
    ax.scatter(cf_arr, esc_arr, alpha=0.03, s=3, color='gray')
    ax.plot(bin_centers, bin_means, 'o-', color='darkorange', lw=2, label='binned mean')
    ax.axhline(1.0, color='red', lw=0.8, ls='--', label='no escalation')
    ax.set_xlabel("committed_frac")
    ax.set_ylabel("escalation ratio (inner/outer |dH|)")
    ax.set_title(f"Exp 25 — Escalation vs regime  (ρ={rho_D:.3f}, p={p_D:.4f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "escalation_by_cf.png", dpi=120)
    plt.close()

    # Fig 3: alt_rate and acf_lag1 windows
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, ylabel, title in [
        (axes[0], "alt_rate", "sign-alternation rate",  "Alt rate by window"),
        (axes[1], "acf_lag1", "lag-1 ACF",              "ACF lag-1 by window"),
    ]:
        for rows, lbl, color in [(all_gate_rows, "ALL", "gray"),
                                  (high, "high-cf", "steelblue"),
                                  (low,  "low-cf",  "darkorange")]:
            if not rows: continue
            o = np.array([r[f"outer_{key.split('_')[0] if key=='alt_rate' else 'acf'}"] for r in rows])
            inn = np.array([r[f"inner_{key.split('_')[0] if key=='alt_rate' else 'acf'}"] for r in rows])
            po  = np.array([r[f"post_{key.split('_')[0] if key=='alt_rate' else 'acf'}"]  for r in rows])
            vals = [o.mean(), inn.mean(), po.mean()]
            x = np.array([0, 1, 2]) + ({"ALL":0,"high-cf":0.25,"low-cf":-0.25}[lbl])
            ax.bar(x, vals, width=0.2, label=lbl, color=color, alpha=0.7)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["outer\n[-16,-8]", "inner\n[-8,0]", "post\n[+8,+16]"])
        ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(fontsize=7)
    fig.suptitle("Exp 25 — Sign-alternation and ACF by window")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "alt_acf_windows.png", dpi=120)
    plt.close()

    # ── summary.txt ──────────────────────────────────────────────────────────
    lines = [
        "Exp 25 — Gate Approach Dynamics\n",
        "=" * 50 + "\n\n",
        f"Responses: {len(surr_esc_obs)}\n",
        f"Gate tokens: {len(all_gate_rows)}\n\n",

        "── AAFT surrogate z-scores ──\n",
        f"  z_escalation: n={len(z_esc)}  mean={z_esc.mean():.3f}  >+1.65 frac={(z_esc>1.65).mean():.3f}\n"
        if len(z_esc) else "  z_escalation: insufficient\n",
        f"  z_alt (decrease): n={len(z_alt)}  mean={z_alt.mean():.3f}  <-1.65 frac={(z_alt<-1.65).mean():.3f}\n"
        if len(z_alt) else "  z_alt: insufficient\n",
        f"  z_acf (increase): n={len(z_acf)}  mean={z_acf.mean():.3f}  >+1.65 frac={(z_acf>1.65).mean():.3f}\n\n"
        if len(z_acf) else "  z_acf: insufficient\n\n",

        "── Window statistics ──\n",
        describe("ALL   ", all_gate_rows),
        describe("high-cf (committed)", high),
        describe("mid-cf              ", mid),
        describe("low-cf  (leisure)   ", low),

        "\n── Regime interactions ──\n",
        regime_int(high, low, "escalation_ratio"),
        regime_int(high, low, "inner_abs_dH"),

        f"\n── Conjecture D: escalation ~ committed_frac ──\n",
        f"  Spearman ρ={rho_D:.3f}  p={p_D:.4f}  n={len(esc_arr)}\n\n",

        "── Verdict ──\n",
    ]

    # verdicts
    def verdict(z_arr, direction, label):
        if not len(z_arr): return f"  {label}: insufficient data\n"
        if direction == '>' and z_arr.mean() > 1.65:
            return f"  {label}: CONFIRMED (z={z_arr.mean():.2f})\n"
        elif direction == '<' and z_arr.mean() < -1.65:
            return f"  {label}: CONFIRMED (z={z_arr.mean():.2f})\n"
        return f"  {label}: NULL (z={z_arr.mean():.2f})\n"

    lines += [
        "  Conjecture A (oscillation increases): PRE-FALSIFIED (not retested)\n",
        verdict(z_esc, '>', "Conjecture B — escalation ratio"),
        verdict(z_acf, '>', "Conjecture C — ACF lag-1 increase"),
        f"  Conjecture D — escalation ~ cf: ρ={rho_D:.3f}  {'CONFIRMED' if p_D < 0.05 else 'NULL'}\n",
    ]

    summary = "".join(lines)
    print("\n" + summary)
    (OUT / "summary.txt").write_text(summary)
    print(f"Outputs in {OUT}/")


if __name__ == "__main__":
    main()
