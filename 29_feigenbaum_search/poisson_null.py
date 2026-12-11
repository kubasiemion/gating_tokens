"""
Exp 29 — Poisson null model for gate spike train spectral analysis.

Question: are the Schuster T_dom and ratio_sub measurements from the real gate
spike trains distinguishable from what a homogeneous Poisson process with the
same gate_frac would produce?

Null model: for each real run, generate N_NULL=200 Poisson null trains — same
N_gates, same sequence length, events placed uniformly at random without
replacement. Run Schuster on each null. Compare real statistics to null
distribution.

p-value convention: fraction of null runs whose statistic >= real statistic.
p < 0.05 → real is in the top 5% of Poisson → distinguishable from noise.

Also implements burst-cluster ISI: groups gate events within W_BURST tokens,
computes inter-burst intervals, compares burst-centre Schuster to Poisson null.
This is the correct ISI observable for the carrier (the raw ISI prediction
was falsified in Peek 9 — see README Round 2).
"""

import json, re
import numpy as np
from pathlib import Path
from collections import defaultdict
from datetime import date

ROOT   = Path(__file__).parents[3]
EXP_DIR = Path(__file__).parent
EXP13  = ROOT / "classifier/experiments/13_attractor_temp_sweep/raw"

TODAY    = date.today().isoformat()
N_NULL   = 200      # null draws per run
W_BURST  = 10       # tokens: gate events within this window = same burst
FREQS    = np.linspace(0.005, 0.5, 512)

# ── signal primitives (duplicated from analyze_round2 for self-containment) ──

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
        mu0 = np.sum(counts[:i+1]*centers[:i+1]) / w0
        mu1 = np.sum(counts[i+1:]*centers[i+1:]) / w1
        var = w0 * w1 * (mu0 - mu1)**2
        if var > best_var: best_var, theta = var, centers[i]
    return theta

def gate_times(H):
    if len(H) < 40:
        return np.array([], dtype=int)
    return np.where(H > otsu(H))[0]

# ── Schuster (same as analyze_round2) ─────────────────────────────────────────

def schuster(gt, n_total):
    N = len(gt)
    if N == 0:
        return np.zeros(len(FREQS)), np.zeros(len(FREQS), dtype=complex)
    phases = -2 * np.pi * np.outer(FREQS, gt.astype(float))
    Z = np.exp(1j * phases).sum(axis=1)
    return np.abs(Z)**2 / N, Z / N

def schuster_stats(gt, n_total):
    """Returns T_dom, ratio_sub, ratio_dc, peak_power."""
    P, _ = schuster(gt, n_total)

    def bp(lo, hi):
        mask = (FREQS >= lo) & (FREQS <= hi)
        return float(P[mask].sum()) if mask.any() else 0.0

    def peak_f(lo, hi):
        mask = (FREQS >= lo) & (FREQS <= hi)
        if not mask.any(): return 0.0, 0.0
        idx = np.argmax(P[mask])
        return float(FREQS[mask][idx]), float(P[mask][idx])

    S_dc  = bp(0.000, 0.010)
    S_sub = bp(0.010, 0.020)
    S_car = bp(0.020, 0.055)
    S_tot = float(P.sum()) + 1e-12

    f_dom, pk = peak_f(0.010, 0.080)
    T_dom = round(1.0/f_dom, 1) if f_dom > 0 else 0.0

    return dict(
        T_dom     = T_dom,
        peak_pwr  = round(pk, 4),
        ratio_sub = round(S_sub / (S_car + 1e-12), 4),
        ratio_dc  = round(S_dc  / (S_car + 1e-12), 4),
    )

# ── Poisson null ──────────────────────────────────────────────────────────────

def poisson_null_stats(n_total, n_gates, n_null=N_NULL, rng=None):
    """
    Generate n_null Poisson null trains (uniform placement, fixed N).
    Returns array of stat dicts.
    """
    if rng is None:
        rng = np.random.default_rng()
    results = []
    for _ in range(n_null):
        gt_null = np.sort(rng.choice(n_total, size=n_gates, replace=False))
        results.append(schuster_stats(gt_null, n_total))
    return results

def p_value(real_val, null_vals):
    """Fraction of null runs whose statistic >= real. Lower = more significant."""
    return float(np.mean([v >= real_val for v in null_vals]))

# ── burst-cluster ISI ─────────────────────────────────────────────────────────

def burst_clusters(gt, w=W_BURST):
    """
    Group gate events into bursts: consecutive events within w tokens.
    Returns list of bursts, each a list of gate indices.
    """
    if len(gt) == 0:
        return []
    bursts = [[gt[0]]]
    for t in gt[1:]:
        if t - bursts[-1][-1] <= w:
            bursts[-1].append(t)
        else:
            bursts.append([t])
    return bursts

def burst_centre_isis(gt, w=W_BURST):
    """Inter-burst intervals between burst centres. Returns array of intervals."""
    bursts = burst_clusters(gt, w)
    if len(bursts) < 2:
        return np.array([])
    centres = np.array([np.mean(b) for b in bursts])
    return np.diff(centres)

# ── main analysis ─────────────────────────────────────────────────────────────

def main():
    rng = np.random.default_rng(42)

    # load exp13 GPT-4o runs
    runs = defaultdict(list)
    for fpath in sorted(EXP13.glob("gpt4o_*.json")):
        m = re.match(r'gpt4o_T([\d.]+)_run(\d+)', fpath.stem)
        if not m: continue
        T = float(m.group(1))
        d = json.loads(fpath.read_text())
        tl = d.get('top_lps', [])
        if len(tl) < 40: continue
        H = h_raw(tl)
        gt = gate_times(H)
        runs[T].append(dict(H=H, gt=gt, n=len(H)))

    print(f"\n{'='*72}")
    print(f"### Peek 10 — {TODAY}: Poisson null model validation")
    print(f"")
    print(f"N_NULL={N_NULL} per run. W_BURST={W_BURST}t for burst clustering.")
    print(f"p-value = fraction of null runs with statistic >= real value.")
    print(f"gate_frac < 0.05: UNRELIABLE (burst-of-1 degenerate, Peek 9).")

    # ── Part 1: per-temperature Schuster null test ────────────────────────────
    print(f"\n#### Part 1 — Schuster T_dom vs Poisson null (GPT-4o counting groove)")
    print(f"")
    hdr = (f"{'T':>5}  {'n_runs':>6}  {'gate%':>6}  {'N_gt':>5}  "
           f"{'real_Tdom':>9}  {'null_p50':>8}  {'null_p95':>8}  "
           f"{'p_Tdom':>7}  {'p_rsub':>7}  {'verdict':>20}")
    print(hdr)
    print("-" * len(hdr))

    summary_rows = []
    for T in sorted(runs.keys()):
        cell = runs[T]
        real_stats = []
        p_Tdoms = []
        p_rsubs = []
        null_Tdoms_all = []

        for r in cell:
            gt = r['gt']
            n  = r['n']
            N  = len(gt)
            if N < 4:
                continue

            rs = schuster_stats(gt, n)
            null_s = poisson_null_stats(n, N, rng=rng)

            null_Tdoms = [s['T_dom'] for s in null_s]
            null_rsubs = [s['ratio_sub'] for s in null_s]

            p_td = p_value(rs['T_dom'],     null_Tdoms)
            p_rs = p_value(rs['ratio_sub'], null_rsubs)

            real_stats.append(rs)
            p_Tdoms.append(p_td)
            p_rsubs.append(p_rs)
            null_Tdoms_all.extend(null_Tdoms)

        if not real_stats:
            continue

        gate_frac = np.mean([len(r['gt'])/r['n'] for r in cell])
        N_gt_med  = int(np.median([len(r['gt']) for r in cell]))
        real_Tdom = np.median([s['T_dom'] for s in real_stats])
        null_p50  = np.percentile(null_Tdoms_all, 50)
        null_p95  = np.percentile(null_Tdoms_all, 95)
        med_pTd   = np.median(p_Tdoms)
        med_pRs   = np.median(p_rsubs)

        reliable  = gate_frac >= 0.05
        sig_td    = med_pTd < 0.05
        verdict   = ("DISTINGUISHABLE" if sig_td and reliable else
                     "NOT DIST."       if reliable else
                     "UNRELIABLE (low N)")

        row = dict(T=T, gate_frac=gate_frac, N_gt=N_gt_med,
                   real_Tdom=real_Tdom, null_p50=null_p50, null_p95=null_p95,
                   p_Tdom=med_pTd, p_rsub=med_pRs, verdict=verdict)
        summary_rows.append(row)

        print(f"{T:>5.1f}  {len(real_stats):>6}  {gate_frac:>6.3f}  "
              f"{N_gt_med:>5}  {real_Tdom:>9.1f}  {null_p50:>8.1f}  "
              f"{null_p95:>8.1f}  {med_pTd:>7.3f}  {med_pRs:>7.3f}  "
              f"{verdict:>20}")

    # ── Part 2: burst-cluster ISI null test ───────────────────────────────────
    print(f"\n#### Part 2 — Burst-cluster ISI vs Poisson null")
    print(f"")
    print(f"Burst window W={W_BURST}t. Inter-burst interval = time between burst centres.")
    print(f"Pre-registered: real inter-burst ISI median > null median → burst")
    print(f"clustering is supra-Poisson at the burst-envelope timescale.")
    print(f"")
    print(f"{'T':>5}  {'n_runs':>6}  {'n_bursts':>8}  {'real_IBI':>9}  "
          f"{'null_IBI':>9}  {'p_IBI':>7}  {'mean_burst_sz':>13}")
    print("-" * 70)

    for T in sorted(runs.keys()):
        cell = runs[T]
        real_ibis = []
        null_ibis_all = []
        burst_sizes = []
        p_ibis = []

        for r in cell:
            gt = r['gt']
            n  = r['n']
            N  = len(gt)
            if N < 4: continue

            # real burst structure
            bursts = burst_clusters(gt, W_BURST)
            ibis   = burst_centre_isis(gt, W_BURST)
            if len(ibis) == 0: continue

            burst_sizes.extend([len(b) for b in bursts])
            real_ibis.extend(ibis.tolist())

            # null burst structure: Poisson null gate times → burst → IBI
            null_ibi_meds = []
            for _ in range(50):   # 50 null draws per run for IBI (cheaper)
                gt_null = np.sort(rng.choice(n, size=N, replace=False))
                null_ib = burst_centre_isis(gt_null, W_BURST)
                if len(null_ib) > 0:
                    null_ibi_meds.append(float(np.median(null_ib)))
            null_ibis_all.extend(null_ibi_meds)

            if null_ibi_meds:
                p_ibis.append(p_value(float(np.median(ibis)), null_ibi_meds))

        if not real_ibis:
            continue

        gate_frac = np.mean([len(r['gt'])/r['n'] for r in cell])
        n_bursts  = int(np.mean([len(burst_clusters(r['gt'], W_BURST))
                                  for r in cell if len(r['gt']) >= 4]))
        real_med  = np.median(real_ibis)
        null_med  = np.median(null_ibis_all) if null_ibis_all else float('nan')
        med_p     = np.median(p_ibis) if p_ibis else float('nan')
        mean_sz   = np.mean(burst_sizes) if burst_sizes else float('nan')

        print(f"{T:>5.1f}  {len(cell):>6}  {n_bursts:>8}  {real_med:>9.1f}  "
              f"{null_med:>9.1f}  {med_p:>7.3f}  {mean_sz:>13.2f}")

    # ── Part 3: deep dive T=0.7 — single-run breakdown ───────────────────────
    print(f"\n#### Part 3 — T=0.7 single-run breakdown (burst-of-1 calibration)")
    print(f"")
    print(f"Each run: gate positions, burst structure, real vs null T_dom.")
    print(f"")

    for r_idx, r in enumerate(sorted(runs.get(0.7, []),
                                      key=lambda x: len(x['gt']))):
        gt = r['gt']
        n  = r['n']
        N  = len(gt)
        if N < 2:
            print(f"  run {r_idx}: N_gates={N} — too few to analyse")
            continue

        rs      = schuster_stats(gt, n)
        null_s  = poisson_null_stats(n, N, n_null=200, rng=rng)
        null_td = [s['T_dom'] for s in null_s]
        p_td    = p_value(rs['T_dom'], null_td)

        bursts   = burst_clusters(gt, W_BURST)
        sz_dist  = [len(b) for b in bursts]
        n_single = sz_dist.count(1)

        print(f"  run {r_idx}: N_gates={N}  gate%={N/n:.3f}  "
              f"T_dom={rs['T_dom']:.1f}t  p={p_td:.3f}  "
              f"bursts={len(bursts)} (singles={n_single}/{len(bursts)})  "
              f"gate_positions={gt[:8].tolist()}{'...' if N>8 else ''}")

    # ── Verdict ───────────────────────────────────────────────────────────────
    print(f"\n#### Verdict")
    print(f"")
    reliable = [r for r in summary_rows if r['gate_frac'] >= 0.05]
    dist     = [r for r in reliable if r['p_Tdom'] < 0.05]
    not_dist = [r for r in reliable if r['p_Tdom'] >= 0.05]
    unreliable = [r for r in summary_rows if r['gate_frac'] < 0.05]

    print(f"  Unreliable (gate_frac < 0.05): T = "
          f"{[r['T'] for r in unreliable]}")
    print(f"  Reliable + DISTINGUISHABLE from Poisson: T = "
          f"{[r['T'] for r in dist]}")
    print(f"  Reliable + NOT distinguishable: T = "
          f"{[r['T'] for r in not_dist]}")
    print(f"")

    if dist:
        print(f"  Gate spike train structure is real (not Poisson) at T = "
              f"{[r['T'] for r in dist]}.")
    if not_dist:
        print(f"  Cannot rule out Poisson at T = {[r['T'] for r in not_dist]}.")
    if unreliable:
        print(f"  T = {[r['T'] for r in unreliable]}: measurement unreliable "
              f"regardless of null — gate_frac too low (burst-of-1 regime).")

    # ── append to README ──────────────────────────────────────────────────────
    print(f"\n[Results above. Run manually to regenerate; do not auto-append — "
          f"paste the Peek into README after reviewing.]")

if __name__ == "__main__":
    main()
