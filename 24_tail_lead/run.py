"""
Exp 24 — Tail Lead: Does tail mass precede H spikes at gate tokens?

tail_mass(t) = 1 - sum(exp(top_5_logprobs[t]))  -- probability in ranks 6+

Steps:
  1. Peri-gate profiles of H and tail_mass aligned to gate t=0, window ±20
  2. Lead time: onset of tail dip vs onset of H rise before the gate
  3. Residual tail profile (tail_mass after regressing out H)
  4. AAFT surrogate null on tail_mass series
  5. Regime split by committed_frac tercile

Outputs: runs/tail_lead/
"""

import json
import numpy as np
from pathlib import Path
from scipy.stats import mannwhitneyu, wilcoxon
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
OUT = REPO / "runs" / "tail_lead"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)

# ── parameters ────────────────────────────────────────────────────────────────

MIN_TOKENS   = 80
W            = 20     # half-window for peri-gate profile
MIN_GATE_SEP = W + 2  # non-overlapping gate tokens
POLY_DEG     = 2
ONSET_SD     = 1.0    # SD units for onset detection
BASELINE_LO  = W      # baseline window: [g-W, g-W+8] (outermost pre-gate)
BASELINE_HI  = W - 4  # inner edge of baseline
N_SURR       = 100
RNG          = np.random.default_rng(42)

# ── helpers ───────────────────────────────────────────────────────────────────

def compute_H(top_lps):
    lps = np.array(top_lps, dtype=float)
    probs = np.exp(lps)
    probs /= probs.sum(axis=1, keepdims=True)
    return -(probs * np.log(probs + 1e-12)).sum(axis=1)


def compute_tail(top_lps):
    """1 - sum(exp(raw logprobs)) at each token. Range [0, 1]."""
    lps = np.array(top_lps, dtype=float)
    return 1.0 - np.exp(lps).sum(axis=1).clip(0, 1)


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


def detrend(x):
    t = np.arange(len(x))
    return x - np.polyval(np.polyfit(t, x, POLY_DEG), t)


def aaft_surrogate(x, rng):
    n = len(x)
    ranks = np.argsort(np.argsort(x))
    gaussian = np.sort(rng.standard_normal(n))[ranks]
    ft = np.fft.rfft(gaussian)
    phases = rng.uniform(0, 2 * np.pi, len(ft))
    phases[0] = 0.0
    if n % 2 == 0: phases[-1] = 0.0
    ft_rand = np.abs(ft) * np.exp(1j * phases)
    rand_g = np.fft.irfft(ft_rand, n=n)
    sorted_x = np.sort(x)
    return sorted_x[np.argsort(np.argsort(rand_g))]


def onset_before_gate(profile, baseline_mean, baseline_std, direction):
    """
    Find the first index (scanning from offset=-1 backwards toward -W)
    where profile crosses baseline_mean +/- direction*ONSET_SD.
    direction: -1 for dip (tail), +1 for rise (H).
    Returns offset relative to gate (negative), or nan if not found.
    offsets in profile: index 0 = t-W, index W = t=0 (gate).
    Scan from index W-1 down to 0.
    """
    threshold = baseline_mean + direction * ONSET_SD * baseline_std
    for i in range(W - 1, -1, -1):
        if direction == -1 and profile[i] < threshold:
            return i - W  # convert to offset
        if direction == 1 and profile[i] > threshold:
            return i - W
    return np.nan


def residual_tail(H, tail):
    """Linear regression of H out of tail, per response."""
    X = np.column_stack([H, np.ones(len(H))])
    coef, _, _, _ = np.linalg.lstsq(X, tail, rcond=None)
    return tail - X @ coef


# ── load responses ────────────────────────────────────────────────────────────

def load_records():
    records = []

    for log_path in LOGS:
        if not log_path.exists():
            continue
        with open(log_path) as f:
            for line in f:
                if not line.strip():
                    continue
                entry = json.loads(line)
                for model, resp in entry.get("responses", {}).items():
                    lps = resp.get("top_logprobs")
                    if not lps or len(lps) < MIN_TOKENS:
                        continue
                    records.append({"source": log_path.stem, "model": model,
                                    "top_lps": lps})

    if RAW_DIR.exists():
        for fp in sorted(RAW_DIR.glob("*.json")):
            try:
                entry = json.loads(fp.read_text())
                lps = entry.get("top_logprobs")
                if not lps or len(lps) < MIN_TOKENS:
                    continue
                records.append({"source": fp.stem, "model": entry.get("model", "unknown"),
                                 "top_lps": lps})
            except Exception:
                continue

    return records


# ── per-response analysis ─────────────────────────────────────────────────────

def analyse_response(rec):
    """
    Returns list of per-gate-token dicts (profile rows),
    and (obs_z_depth, obs_z_lead, n_gates, committed_frac).
    Returns None if too few gate tokens.
    """
    H    = compute_H(rec["top_lps"])
    tail = compute_tail(rec["top_lps"])
    T    = len(H)
    theta = otsu_threshold(H)
    all_gates = np.where(H > theta)[0]

    # non-overlapping gates
    gates = []
    last = -MIN_GATE_SEP
    for g in all_gates:
        if g - last >= MIN_GATE_SEP and g - W >= 0 and g + W < T:
            gates.append(g)
            last = g

    if len(gates) < 3:
        return None, None

    committed_frac = float(np.mean(H <= theta))

    # residual tail (H-independent component)
    tail_r = residual_tail(H, tail)

    # ── collect profiles ──────────────────────────────────────────────────────
    profile_rows = []
    lead_times   = []

    for g in gates:
        H_seg    = H[g - W : g + W + 1]        # length 2W+1
        tail_seg = tail[g - W : g + W + 1]
        tailr_seg = tail_r[g - W : g + W + 1]

        # baseline: outermost 8 tokens of pre-gate window
        bl_H    = H_seg[:8]
        bl_tail = tail_seg[:8]

        # onset detection
        onset_H    = onset_before_gate(H_seg[:W+1],    bl_H.mean(),    bl_H.std(ddof=1)+1e-8,  +1)
        onset_tail = onset_before_gate(tail_seg[:W+1],  bl_tail.mean(), bl_tail.std(ddof=1)+1e-8, -1)

        lead = np.nan
        if not np.isnan(onset_H) and not np.isnan(onset_tail):
            lead = float(onset_H - onset_tail)  # positive = tail leads H

        row = {"source": rec["source"], "model": rec["model"],
               "gate_pos": int(g), "committed_frac": committed_frac,
               "onset_H": onset_H, "onset_tail": onset_tail, "lead": lead}
        # store profile values
        for i, offset in enumerate(range(-W, W + 1)):
            row[f"H_{offset}"]    = float(H_seg[i])
            row[f"tail_{offset}"] = float(tail_seg[i])
            row[f"tailr_{offset}"] = float(tailr_seg[i])
        profile_rows.append(row)
        if not np.isnan(lead):
            lead_times.append(lead)

    # ── surrogate null ────────────────────────────────────────────────────────
    # Observed: pre-gate dip depth and mean lead
    obs_pre_dip = float(np.mean([
        r[f"tail_{-1}"] - np.mean([r[f"tail_{o}"] for o in range(-W, -W+8)])
        for r in profile_rows
    ]))  # negative = dip; more negative = deeper

    obs_mean_lead = float(np.nanmean(lead_times)) if lead_times else np.nan

    surr_dips  = []
    surr_leads = []
    for _ in range(N_SURR):
        surr_tail = aaft_surrogate(tail, RNG)
        surr_leads_resp = []
        surr_dip_resp   = []
        last_s = -MIN_GATE_SEP
        for g in all_gates:
            if g - last_s < MIN_GATE_SEP or g - W < 0 or g + W >= T:
                continue
            last_s = g
            s_seg   = surr_tail[g - W : g + W + 1]
            bl_s    = s_seg[:8]
            surr_dip_resp.append(s_seg[W - 1] - bl_s.mean())
            o_tail = onset_before_gate(s_seg[:W+1], bl_s.mean(), bl_s.std(ddof=1)+1e-8, -1)
            o_H    = onset_before_gate(H[g-W:g+1],
                                        H[g-W:g-W+8].mean(),
                                        H[g-W:g-W+8].std(ddof=1)+1e-8, +1)
            if not np.isnan(o_tail) and not np.isnan(o_H):
                surr_leads_resp.append(float(o_H - o_tail))
        if surr_dip_resp:
            surr_dips.append(np.mean(surr_dip_resp))
        if surr_leads_resp:
            surr_leads.append(np.nanmean(surr_leads_resp))

    def z_score(obs, null):
        if len(null) < 10 or np.isnan(obs): return np.nan
        mu, sd = np.mean(null), np.std(null, ddof=1)
        if sd < 1e-12: return np.nan
        return (obs - mu) / sd

    # dip: more negative = deeper; z < -1.65 = confirmed
    z_depth = z_score(obs_pre_dip, surr_dips)
    # lead: positive = tail leads; z > +1.65 = confirmed
    z_lead  = z_score(obs_mean_lead, surr_leads) if surr_leads else np.nan

    surr_info = {"z_depth": z_depth, "z_lead": z_lead,
                 "obs_dip": obs_pre_dip, "obs_lead": obs_mean_lead,
                 "n_gates": len(gates), "committed_frac": committed_frac,
                 "source": rec["source"], "model": rec["model"]}

    return profile_rows, surr_info


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    records = load_records()
    print(f"Loaded {len(records)} responses")

    all_profiles = []
    all_surr     = []
    skipped      = 0

    for i, rec in enumerate(records):
        if i % 100 == 0:
            print(f"  {i}/{len(records)} ...")
        profiles, surr = analyse_response(rec)
        if profiles is None:
            skipped += 1
            continue
        all_profiles.extend(profiles)
        all_surr.append(surr)

    print(f"Done. {len(all_surr)} responses, {len(all_profiles)} gate tokens, {skipped} skipped")

    # ── write profiles.tsv ────────────────────────────────────────────────────
    offsets = list(range(-W, W + 1))
    h_cols    = [f"H_{o}"     for o in offsets]
    tail_cols = [f"tail_{o}"  for o in offsets]
    tailr_cols= [f"tailr_{o}" for o in offsets]
    meta_cols = ["source","model","gate_pos","committed_frac","onset_H","onset_tail","lead"]
    header = meta_cols + h_cols + tail_cols + tailr_cols

    with open(OUT / "profiles.tsv", "w") as f:
        f.write("\t".join(header) + "\n")
        for r in all_profiles:
            vals = [str(r[c]) for c in header]
            f.write("\t".join(vals) + "\n")

    # ── write surrogate_z.tsv ─────────────────────────────────────────────────
    surr_header = ["source","model","committed_frac","n_gates",
                   "obs_dip","obs_lead","z_depth","z_lead"]
    with open(OUT / "surrogate_z.tsv", "w") as f:
        f.write("\t".join(surr_header) + "\n")
        for s in all_surr:
            f.write("\t".join(str(s[c]) for c in surr_header) + "\n")

    # ── aggregate stats ───────────────────────────────────────────────────────
    cfs = np.array([r["committed_frac"] for r in all_profiles])
    t33, t67 = np.percentile(cfs, 33), np.percentile(cfs, 67)

    def subset(rows, lo, hi):
        return [r for r in rows if lo <= r["committed_frac"] < hi]

    high_cf = subset(all_profiles, t67, 2.0)
    mid_cf  = subset(all_profiles, t33, t67)
    low_cf  = subset(all_profiles, 0.0, t33)

    # mean profiles
    def mean_profile(rows, col_prefix):
        arr = np.array([[r[f"{col_prefix}_{o}"] for o in offsets] for r in rows])
        return arr.mean(0), arr.std(0) / np.sqrt(len(rows))

    # ── figures ───────────────────────────────────────────────────────────────

    # Fig 1: mean H and tail_mass profiles ALL
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, col, label, color in [
        (axes[0], "H",    "H (top-5 entropy)", "steelblue"),
        (axes[1], "tail", "tail_mass (prob ranks 6+)", "darkorange"),
    ]:
        for rows, lbl, ls in [
            (all_profiles, "ALL",     "-"),
            (high_cf,      "high-cf", "--"),
            (low_cf,       "low-cf",  ":"),
        ]:
            if not rows: continue
            mu, se = mean_profile(rows, col)
            ax.plot(offsets, mu, ls=ls, label=lbl, color=color if lbl=="ALL" else None)
            ax.fill_between(offsets, mu - 2*se, mu + 2*se, alpha=0.15)
        ax.axvline(0, color="red", lw=0.8, ls="--")
        ax.set_xlabel("offset from gate token")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.legend(fontsize=8)

    fig.suptitle("Exp 24 — Peri-gate profiles: H vs tail_mass")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "profiles_H_tail.png", dpi=120)
    plt.close()

    # Fig 2: tail_resid profile
    fig, ax = plt.subplots(figsize=(7, 4))
    for rows, lbl, ls in [
        (all_profiles, "ALL",     "-"),
        (high_cf,      "high-cf", "--"),
        (low_cf,       "low-cf",  ":"),
    ]:
        if not rows: continue
        mu, se = mean_profile(rows, "tailr")
        ax.plot(offsets, mu, ls=ls, label=lbl)
        ax.fill_between(offsets, mu - 2*se, mu + 2*se, alpha=0.12)
    ax.axvline(0, color="red", lw=0.8, ls="--")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("offset from gate token")
    ax.set_ylabel("tail_resid (tail_mass | H)")
    ax.set_title("Exp 24 — Residual tail profile (H regressed out)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "profile_tailresid.png", dpi=120)
    plt.close()

    # Fig 3: lead time distribution
    leads_all  = [r["lead"] for r in all_profiles if not np.isnan(r["lead"])]
    leads_high = [r["lead"] for r in high_cf      if not np.isnan(r["lead"])]
    leads_low  = [r["lead"] for r in low_cf       if not np.isnan(r["lead"])]

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.arange(-W, W + 2) - 0.5
    for vals, lbl, color in [(leads_all, "ALL", "gray"),
                              (leads_high, "high-cf", "steelblue"),
                              (leads_low,  "low-cf",  "darkorange")]:
        if vals:
            ax.hist(vals, bins=bins, alpha=0.5, label=f"{lbl} (n={len(vals)})",
                    color=color, density=True)
    ax.axvline(0, color="red", lw=1, ls="--", label="no lead")
    ax.set_xlabel("lead time (tokens, positive = tail leads H)")
    ax.set_ylabel("density")
    ax.set_title("Exp 24 — Lead time distribution")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "lead_hist.png", dpi=120)
    plt.close()

    # ── surrogate z aggregate ─────────────────────────────────────────────────
    z_depths = np.array([s["z_depth"] for s in all_surr
                          if not np.isnan(s["z_depth"])])
    z_leads  = np.array([s["z_lead"]  for s in all_surr
                          if not np.isnan(s["z_lead"])])

    # ── summary.txt ──────────────────────────────────────────────────────────
    def describe_leads(label, rows):
        leads = [r["lead"] for r in rows if not np.isnan(r["lead"])]
        if not leads:
            return f"{label}: no valid leads\n"
        leads_arr = np.array(leads)
        try:
            stat, p = wilcoxon(leads_arr, alternative="greater")
        except Exception:
            p = np.nan
        return (f"{label}  n_leads={len(leads)}\n"
                f"  mean lead = {leads_arr.mean():.2f}  median = {np.median(leads_arr):.2f}\n"
                f"  >0 frac = {(leads_arr > 0).mean():.3f}\n"
                f"  Wilcoxon lead>0: p={p:.4f}\n")

    def regime_interaction(high_rows, low_rows):
        h = [r["lead"] for r in high_rows if not np.isnan(r["lead"])]
        l = [r["lead"] for r in low_rows  if not np.isnan(r["lead"])]
        if not h or not l: return "  interaction: insufficient data\n"
        stat, p = mannwhitneyu(h, l, alternative="greater")
        return (f"  Regime interaction (high-cf lead > low-cf lead):\n"
                f"    high-cf mean={np.mean(h):.2f}  low-cf mean={np.mean(l):.2f}\n"
                f"    MW p={p:.4f}\n")

    # surrogate tail pre-gate dip profile (ALL)
    mu_tail_all, _ = mean_profile(all_profiles, "tail")
    bl_mean_all = mu_tail_all[:8].mean()
    pre_dip_obs = mu_tail_all[W - 8 : W].min() - bl_mean_all  # min in [-8, -1]

    lines = [
        "Exp 24 — Tail Lead Summary\n",
        "=" * 50 + "\n\n",
        f"Responses analysed: {len(all_surr)}\n",
        f"Gate tokens:        {len(all_profiles)}\n",
        f"Gate tokens (ALL, valid window): {len(all_profiles)}\n\n",

        "── Peri-gate tail_mass profile ──\n",
        f"Pre-gate dip (min tail over [-8,-1] vs baseline [-20,-13]):\n",
        f"  observed  = {pre_dip_obs:+.4f}\n\n",

        "── AAFT surrogate z-scores (per-response) ──\n",
        f"  z_depth (dip < surrogate):  n={len(z_depths)}  "
        f"mean={z_depths.mean():.3f}  "
        f"<-1.65 frac={( z_depths < -1.65).mean():.3f}\n"
        if len(z_depths) else "  z_depth: insufficient data\n",
        f"  z_lead  (lead > surrogate): n={len(z_leads)}  "
        f"mean={z_leads.mean():.3f}  "
        f">+1.65 frac={(z_leads > 1.65).mean():.3f}\n\n"
        if len(z_leads) else "  z_lead: insufficient data\n\n",

        "── Lead times ──\n",
        describe_leads("ALL   ", all_profiles),
        describe_leads("high-cf (committed)", high_cf),
        describe_leads("mid-cf              ", mid_cf),
        describe_leads("low-cf  (leisure)   ", low_cf),
        "\n",
        regime_interaction(high_cf, low_cf),
        "\n── Verdict ──\n",
    ]

    # verdict
    verdict_depth = "NULL"
    verdict_lead  = "NULL"
    if len(z_depths) and z_depths.mean() < -1.65:
        verdict_depth = "CONFIRMED (pre-gate dip exceeds surrogate)"
    if len(z_leads) and z_leads.mean() > 1.65:
        verdict_lead = "CONFIRMED (lead time exceeds surrogate)"

    lines += [
        f"  Pre-gate dip:  {verdict_depth}\n",
        f"  Lead time:     {verdict_lead}\n",
    ]

    summary = "".join(lines)
    print("\n" + summary)
    (OUT / "summary.txt").write_text(summary)
    print(f"\nOutputs in {OUT}/")


if __name__ == "__main__":
    main()
