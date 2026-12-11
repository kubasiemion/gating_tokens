"""
Exp 29 Round 2 — Improved signal engineering.

Implements M1–M5 from the Round 2 addendum in README.md.
Pre-registered predictions recorded in README before running.

M1 — Schuster periodogram (replaces FFT for sparse spike trains)
M2 — ISI histograms (T=0.7, 1.3, 2.0 on counting groove)
M3 — Phase Locking Value at T=1.3 (breakaway runs)
M4 — Model-relative frequency bins (Davinci robustness check)
M5 — Self-similarity under dilation (H profile around gate events)
"""

import json, re
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from collections import defaultdict
from datetime import date

ROOT    = Path(__file__).parents[3]
EXP_DIR = Path(__file__).parent
EXP13   = ROOT / "classifier/experiments/13_attractor_temp_sweep/raw"
CONSOL  = ROOT / "classifier/data/responses_consolidated.jsonl"

TODAY = date.today().isoformat()

# ── signal primitives ─────────────────────────────────────────────────────────

def h_raw(top_lps):
    H = []
    for row in top_lps:
        lps = np.array(row, dtype=float)
        lps -= lps.max()
        ps = np.exp(lps); ps /= ps.sum()
        H.append(float(-(ps * np.log(ps + 1e-12)).sum()))
    return np.array(H)

def otsu(H):
    counts, bins = np.histogram(H, bins=100)
    centers = (bins[:-1] + bins[1:]) / 2
    total = counts.sum(); best_var = 0.0; theta = centers[0]; w0 = 0
    for i in range(len(counts)):
        w0 += counts[i]; w1 = total - w0
        if w0 == 0 or w1 == 0: continue
        mu0 = np.sum(counts[:i+1]*centers[:i+1])/w0
        mu1 = np.sum(counts[i+1:]*centers[i+1:])/w1
        var = w0 * w1 * (mu0 - mu1)**2
        if var > best_var: best_var, theta = var, centers[i]
    return theta

def gate_times(H):
    """Return integer token indices where H > Otsu threshold."""
    if len(H) < 40:
        return np.array([], dtype=int)
    theta = otsu(H)
    return np.where(H > theta)[0]

# ── M1: Schuster periodogram ──────────────────────────────────────────────────

FREQS = np.linspace(0.005, 0.5, 512)   # cycles/token

def schuster(gt, n_total):
    """
    P(ω) = (1/N) |Σ_j exp(-2πi ω t_j)|²
    Returns (power_array, complex_Z_array) over FREQS.
    power is Schuster-normalized; Z carries phase for PLV.
    """
    N = len(gt)
    if N == 0:
        return np.zeros(len(FREQS)), np.zeros(len(FREQS), dtype=complex)
    phases = -2 * np.pi * np.outer(FREQS, gt.astype(float))   # (n_freqs, N)
    Z = np.exp(1j * phases).sum(axis=1)                        # (n_freqs,)
    return np.abs(Z)**2 / N, Z / N

def schuster_features(gt, n_total):
    """Extract band powers using Schuster periodogram."""
    P, Z = schuster(gt, n_total)
    N = len(gt)

    def band_power(lo, hi):
        mask = (FREQS >= lo) & (FREQS <= hi)
        return float(P[mask].sum()) if mask.any() else 0.0

    def band_dominant(lo, hi):
        mask = (FREQS >= lo) & (FREQS <= hi)
        if not mask.any(): return 0.0
        return float(FREQS[mask][np.argmax(P[mask])])

    S_dc      = band_power(0.000, 0.010)
    S_sub     = band_power(0.010, 0.020)
    S_carrier = band_power(0.020, 0.055)
    S_total   = float(P.sum()) + 1e-12

    f_dom = band_dominant(0.010, 0.080)
    T_dom = round(1.0/f_dom, 1) if f_dom > 0 else 0.0

    return dict(
        N_gates   = N,
        gate_frac = round(N / n_total, 3),
        T_dom     = T_dom,
        f_dom     = round(f_dom, 4),
        ratio_sub = round(S_sub / (S_carrier + 1e-12), 3),
        ratio_dc  = round(S_dc  / (S_carrier + 1e-12), 3),
        S_sub     = round(S_sub / S_total, 4),
        S_carrier = round(S_carrier / S_total, 4),
    ), Z

# ── load exp13 ────────────────────────────────────────────────────────────────

def load_exp13():
    runs = defaultdict(list)
    for fpath in sorted(EXP13.glob("*.json")):
        m = re.match(r'(gpt4o|flash)_T([\d.]+)_run(\d+)', fpath.stem)
        if not m: continue
        model, T, run = m.group(1), float(m.group(2)), int(m.group(3))
        d = json.loads(fpath.read_text())
        tl = d.get('top_lps', [])
        if len(tl) < 40: continue
        H = h_raw(tl)
        gt = gate_times(H)
        runs[(model, T)].append(dict(H=H, gt=gt, run=run,
                                     finish=d.get('finish_reason','?')))
    return runs

# ── M2: ISI histograms ────────────────────────────────────────────────────────

def isi_histogram(runs_list, label, bins=None):
    """Pool ISIs across runs, return histogram info."""
    all_isis = []
    for r in runs_list:
        gt = r['gt']
        if len(gt) >= 2:
            all_isis.extend(np.diff(gt).tolist())
    if not all_isis:
        print(f"  {label}: no gate events")
        return
    isis = np.array(all_isis)
    if bins is None:
        bins = np.arange(1, min(200, isis.max()+2), 1)
    counts, edges = np.histogram(isis, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2

    # find peaks: top-5 by count
    top_idx = np.argsort(counts)[::-1][:5]
    top_peaks = sorted(centers[top_idx[:3]])

    print(f"  {label}: N_isis={len(isis)}, "
          f"median={np.median(isis):.1f}t, mean={isis.mean():.1f}t, "
          f"top-3 peak centers≈{[round(p,0) for p in top_peaks]}t")

    # check for bimodal: is there a trough between 30t and 80t?
    mask = (centers >= 20) & (centers <= 100)
    if mask.sum() > 5:
        local = counts[mask]
        local_c = centers[mask]
        trough_val = local.min()
        trough_pos = local_c[np.argmin(local)]
        peak_before = local[local_c < trough_pos].max() if (local_c < trough_pos).any() else 0
        peak_after  = local[local_c > trough_pos].max() if (local_c > trough_pos).any() else 0
        if peak_before > 0 and peak_after > 0:
            ratio = min(peak_before, peak_after) / (trough_val + 1)
            print(f"    bimodal check (20-100t): trough@{trough_pos:.0f}t "
                  f"valley={trough_val} peaks={peak_before},{peak_after} "
                  f"modality_ratio={ratio:.1f}")

    return isis

# ── M3: PLV at T=1.3 ─────────────────────────────────────────────────────────

OMEGA_CARRIER = 1.0 / 35.0          # ~0.0286 cyc/tok baseline
OMEGA_SUB     = OMEGA_CARRIER / 2   # ~0.0143 cyc/tok

def plv_at_t13(runs_list):
    """
    Compute PLV at ω_sub for breakaway runs (ratio_sub > 1).
    Pre-registered: PLV >= 0.7 → clean bifurcation; < 0.4 → spectral spreading.
    """
    phases = []
    breakaway_runs = []
    all_runs = []

    for r in runs_list:
        gt = r['gt']
        if len(gt) < 4:
            continue
        feat, Z = schuster_features(gt, len(r['H']))
        all_runs.append((r['run'], feat['ratio_sub'], feat['T_dom'],
                         feat['gate_frac']))
        if feat['ratio_sub'] > 1.0:
            # phase at ω_sub
            N = len(gt)
            z_sub = np.exp(-2j * np.pi * OMEGA_SUB * gt.astype(float)).sum() / N
            phases.append(np.angle(z_sub))
            breakaway_runs.append(r['run'])

    print(f"\n  All T=1.3 runs (Schuster ratio_sub):")
    for run_id, rs, td, gf in sorted(all_runs):
        flag = "  ← breakaway" if rs > 1.0 else ""
        print(f"    run{run_id:02d}: ratio_sub={rs:.3f}  T_dom={td:.1f}t  "
              f"gate%={gf:.3f}{flag}")

    if len(phases) < 2:
        print(f"  PLV: not enough breakaway runs ({len(phases)}), cannot compute")
        return None

    phases = np.array(phases)
    plv = float(np.abs(np.exp(1j * phases).mean()))
    mean_phase = float(np.degrees(np.angle(np.exp(1j * phases).mean())))
    print(f"\n  PLV at ω_sub≈{OMEGA_SUB:.4f} ({1/OMEGA_SUB:.0f}t period):")
    print(f"    breakaway runs: {breakaway_runs}")
    print(f"    phases (deg): {[round(np.degrees(p),1) for p in phases]}")
    print(f"    PLV = {plv:.3f}  (mean_phase = {mean_phase:.1f}°)")

    verdict = ("PHASE-LOCKED → clean bifurcation" if plv >= 0.7 else
               "RANDOM → spectral spreading" if plv < 0.4 else
               "AMBIGUOUS (0.4–0.7)")
    print(f"    Verdict: {verdict}  [pre-registered: ≥0.7=locked, <0.4=noise]")
    return plv, phases, breakaway_runs

# ── M4: model-relative bins (Davinci) ────────────────────────────────────────

def davinci_relative_bins():
    """Check Davinci outlier with f_dom-normalized bins."""
    records = []
    with open(CONSOL) as f:
        for line in f:
            r = json.loads(line)
            if 'davinci' in r.get('model','').lower():
                tl = r.get('top_logprobs', r.get('top_lps', []))
                if len(tl) >= 80:
                    records.append(tl)

    if not records:
        print("  No davinci records found.")
        return

    results = []
    for tl in records:
        H = h_raw(tl)
        gt = gate_times(H)
        if len(gt) < 4: continue
        feat, _ = schuster_features(gt, len(H))
        f_dom = feat['f_dom']
        if f_dom <= 0: continue

        # static bins
        static_ratio = feat['ratio_sub']

        # model-relative bins: subharmonic=[f_dom/4, f_dom/2], carrier=[f_dom/2, 2*f_dom]
        P, _ = schuster(gt, len(H))
        def bp(lo, hi):
            mask = (FREQS >= lo) & (FREQS <= hi)
            return float(P[mask].sum()) if mask.any() else 0.0
        S_car_rel = bp(f_dom/2, 2*f_dom)
        S_sub_rel = bp(f_dom/4, f_dom/2)
        rel_ratio = round(S_sub_rel / (S_car_rel + 1e-12), 3)

        results.append(dict(f_dom=f_dom, T_dom=feat['T_dom'],
                             static=static_ratio, relative=rel_ratio,
                             gate_frac=feat['gate_frac']))

    print(f"\n  Davinci: {len(results)} responses")
    if results:
        print(f"  {'T_dom':>6}  {'f_dom':>6}  {'static_ratio':>13}  "
              f"{'relative_ratio':>15}  {'gate%':>6}")
        for r in results:
            print(f"  {r['T_dom']:>6.1f}  {r['f_dom']:>6.4f}  "
                  f"{r['static']:>13.3f}  {r['relative']:>15.3f}  "
                  f"{r['gate_frac']:>6.3f}")
        statics  = [r['static']  for r in results]
        relatives = [r['relative'] for r in results]
        print(f"  Median static ratio_sub = {np.median(statics):.3f}")
        print(f"  Median relative ratio_sub = {np.median(relatives):.3f}")
        print(f"  (outlier survives normalization if relative >> 1 still)")

# ── M5: self-similarity under dilation ────────────────────────────────────────

WINDOW = 40   # tokens either side of gate event

def gate_neighborhood_profile(runs_list, label, min_events=30):
    """Mean H(τ) centered on gate events, τ in [-WINDOW, WINDOW]."""
    profiles = []
    total_events = 0
    for r in runs_list:
        H = r['H']
        gt = r['gt']
        n = len(H)
        for t in gt:
            lo, hi = t - WINDOW, t + WINDOW + 1
            if lo < 0 or hi > n: continue
            profiles.append(H[lo:hi])
            total_events += 1
    if len(profiles) < min_events:
        print(f"  {label}: only {len(profiles)} gate events, need {min_events} — skip")
        return None, total_events
    profiles = np.array(profiles)
    mean_profile = profiles.mean(axis=0)
    tau = np.arange(-WINDOW, WINDOW+1)
    return mean_profile, total_events

def self_similarity_check(runs_t07, runs_t13_breakaway):
    """
    Compare H(τ) profile at T=0.7 (period-1) vs T=1.3 breakaway (period-2 candidate).
    Pre-registered: period-2 profile ≈ period-1 profile stretched by 2× in time.
    """
    p1, n1 = gate_neighborhood_profile(runs_t07, "T=0.7 (period-1)")
    p2, n2 = gate_neighborhood_profile(runs_t13_breakaway, "T=1.3 breakaway")

    if p1 is None or p2 is None:
        print("  Self-similarity: insufficient events in one or both conditions.")
        return

    tau = np.arange(-WINDOW, WINDOW+1)

    # Summary: key profile stats
    print(f"  T=0.7  profile: N_events={n1}, "
          f"peak_H={p1.max():.3f}@τ={tau[np.argmax(p1)]}, "
          f"half-width≈{_half_width(p1, tau):.1f}t")
    print(f"  T=1.3b profile: N_events={n2}, "
          f"peak_H={p2.max():.3f}@τ={tau[np.argmax(p2)]}, "
          f"half-width≈{_half_width(p2, tau):.1f}t")

    hw1 = _half_width(p1, tau)
    hw2 = _half_width(p2, tau)
    if hw1 > 0:
        dilation = hw2 / hw1
        print(f"  Dilation ratio (half-widths): {dilation:.2f}x "
              f"(expected ≈2.0 for period-doubling self-similarity)")
        if 1.6 < dilation < 2.6:
            print(f"  → CONSISTENT with 2× dilation")
        elif dilation < 1.3:
            print(f"  → NOT dilated — profiles similar width")
        else:
            print(f"  → INCONSISTENT with clean 2× dilation (ratio={dilation:.2f})")

    # Correlation of stretched p1 with p2
    # Stretch p1 by 2× via linear interpolation over the central window
    tau_half = np.arange(-WINDOW//2, WINDOW//2+1)
    tau_full = np.arange(-WINDOW, WINDOW+1)
    p1_stretched = np.interp(tau_half, tau_full / 2.0, p1)
    # p2 central window
    center = WINDOW
    p2_center = p2[center - WINDOW//2 : center + WINDOW//2 + 1]
    if len(p1_stretched) == len(p2_center) and len(p1_stretched) > 5:
        corr = float(np.corrcoef(p1_stretched, p2_center)[0, 1])
        print(f"  Correlation(stretched p1, central p2) = {corr:.3f} "
              f"(high → self-similar under dilation)")

def _half_width(profile, tau):
    """Approximate half-width at half-max of profile around τ=0."""
    center_idx = len(tau) // 2
    peak = profile[center_idx]
    half = peak / 2
    above = np.where(profile >= half)[0]
    if len(above) == 0: return 0.0
    return float(tau[above[-1]] - tau[above[0]]) / 2

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    runs = load_exp13()

    lines = []
    def pr(*args):
        s = " ".join(str(a) for a in args)
        print(s)
        lines.append(s)

    pr(f"\n{'='*70}")
    pr(f"### Peek 9 — {TODAY}: Round 2 signal engineering")
    pr(f"")
    pr(f"*M1 Schuster, M2 ISI, M3 PLV, M4 Davinci relative bins, M5 self-similarity.*")

    # ── M1+M2: Schuster + ISI on counting groove ─────────────────────────────
    pr(f"\n#### M1 — Schuster periodogram on counting groove (exp 13, GPT-4o)")
    pr(f"")
    pr(f"{'T':>5}  {'n_runs':>6}  {'T_dom':>6}  {'ratio_sub':>10}  {'ratio_dc':>9}  {'gate%':>6}")
    pr(f"{'-'*55}")

    schuster_by_T = {}
    for T in sorted(set(k[1] for k in runs if k[0]=='gpt4o')):
        cell = runs[('gpt4o', T)]
        row_feats = []
        for r in cell:
            if len(r['gt']) < 4: continue
            feat, _ = schuster_features(r['gt'], len(r['H']))
            row_feats.append(feat)
        if not row_feats: continue
        def med(k): return round(np.median([f[k] for f in row_feats]), 3)
        pr(f"{T:>5.1f}  {len(row_feats):>6}  {med('T_dom'):>6.1f}  "
           f"{med('ratio_sub'):>10.3f}  {med('ratio_dc'):>9.3f}  "
           f"{med('gate_frac'):>6.3f}")
        schuster_by_T[T] = row_feats

    pr(f"\n#### M2 — ISI histograms")
    pr(f"")
    pr(f"Pre-registered: period-1 → single peak ~35t; period-2 → secondary peak ~70t")
    pr(f"")
    for T, label in [(0.7, "T=0.7 (period-1)"),
                     (1.3, "T=1.3 (transition)"),
                     (2.0, "T=2.0 (DC collapse)")]:
        cell = runs.get(('gpt4o', T), [])
        pr(f"  {label}:")
        isi_histogram(cell, label)

    # ── M3: PLV ───────────────────────────────────────────────────────────────
    pr(f"\n#### M3 — PLV at T=1.3")
    pr(f"")
    pr(f"Pre-registered: PLV >= 0.7 = phase-locked (clean bifurcation); "
       f"< 0.4 = spectral spreading")
    pr(f"")
    cell_13 = runs.get(('gpt4o', 1.3), [])
    plv_result = plv_at_t13(cell_13)

    # ── M4: Davinci relative bins ─────────────────────────────────────────────
    pr(f"\n#### M4 — Davinci model-relative frequency bins")
    pr(f"")
    davinci_relative_bins()

    # ── M5: self-similarity ───────────────────────────────────────────────────
    pr(f"\n#### M5 — Self-similarity under dilation")
    pr(f"")
    pr(f"Pre-registered: period-2 gate neighborhood ≈ period-1 neighborhood × 2t")
    pr(f"")
    cell_07  = runs.get(('gpt4o', 0.7), [])
    cell_13  = runs.get(('gpt4o', 1.3), [])

    # breakaway = runs where schuster ratio_sub > 1
    breakaway_13 = []
    for r in cell_13:
        if len(r['gt']) >= 4:
            feat, _ = schuster_features(r['gt'], len(r['H']))
            if feat['ratio_sub'] > 1.0:
                breakaway_13.append(r)

    pr(f"  Using T=0.7 (all {len(cell_07)} runs) as period-1 reference")
    pr(f"  Using T=1.3 breakaway runs ({len(breakaway_13)} runs, ratio_sub>1) "
       f"as period-2 candidate")
    self_similarity_check(cell_07, breakaway_13)

    # ── write to README ───────────────────────────────────────────────────────
    peek_text = "\n".join(lines)
    readme = EXP_DIR / "README.md"
    content = readme.read_text()
    marker = "\n## Round 2"
    if marker in content:
        # insert before Round 2 section (which we added as addendum)
        content = content.replace(marker, "\n" + peek_text + "\n" + marker)
    else:
        marker2 = "\n## Pivot"
        content = content.replace(marker2, "\n" + peek_text + marker2)
    readme.write_text(content)
    print("\n✓ Peek 9 appended to README.md")

if __name__ == "__main__":
    main()
