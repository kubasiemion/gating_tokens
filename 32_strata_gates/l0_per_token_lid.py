#!/usr/bin/env python3
"""
l0_per_token_lid.py — Per-token local intrinsic dimensionality via Levina-Bickel MLE.

Usage:
  python3 l0_per_token_lid.py --model pythia-70m   (uses pre-existing Sub-I geography)
  python3 l0_per_token_lid.py --model pythia-14m   (computes geography inline)
  python3 l0_per_token_lid.py --model pythia-160m
  python3 l0_per_token_lid.py --compare            (print cross-model summary table)

For each token embedding x_i, find k nearest neighbours at distances r_1 ≤ ... ≤ r_k.
Levina-Bickel MLE:
  d̂_i = [ (1/(k-1)) Σ_{j=1}^{k-1} ln(r_k / r_j) ]^{-1}

Pre-registered predictions (70M baseline):
  PL1: median LID(switchboard) > median LID(interior) at step143000.
  PL2: LID gap (SW−INT) grows from step1000 to step143000.
  PL3: within switchboard, Q3 tokens have higher LID than Q1 tokens.

Scale extension predictions (post-hoc, registered before running):
  PS1: Q3/Q1 ratio survives at 160M (strata sharper → suit-conditional pull stronger).
       Falsification: ratio < 10× at 160M.
  PS2: Q3/Q1 ratio collapses at 14M and 31M (no semantic strata → no domain pull).
       Falsification: ratio > 10× at 14M or 31M.
  PS3: Middle zone median LID is the highest zone at all scales above threshold (70M, 160M).
       Falsification: interior > middle at 70M or 160M.

Output (per model):
  subL_per_token_lid/results/per_token_lid_{model}_step143000.json
  subL_per_token_lid/results/lid_summary_{model}.json
"""
import argparse, json, warnings
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from transformers import AutoTokenizer, GPTNeoXForCausalLM

warnings.filterwarnings("ignore")

BASE      = Path(__file__).parent
RESULTS   = BASE / "subL_per_token_lid" / "results"

N_CLUSTERS = 20
BND_PCT    =  5   # bottom N% cross_dist = switchboard
INT_PCT    = 50   # top N% cross_dist    = interior
K_VALUES   = [20, 50, 100]
K_PRIMARY  = 50


# ── embedding / model helpers ────────────────────────────────────────────────

def load_embedding(ckpt_dir, step):
    path = ckpt_dir / step
    m = GPTNeoXForCausalLM.from_pretrained(str(path), torch_dtype=torch.float32)
    emb = m.gpt_neox.embed_in.weight.detach().float().numpy()
    del m
    return emb


# ── geography (inline for non-70M models) ───────────────────────────────────

def compute_geography(emb):
    """K-means + cross_dist → per-token zone dict. Same params as Sub-I/l0_token_geography."""
    V = len(emb)
    print("    K-means (k=20)...", flush=True)
    km        = KMeans(n_clusters=N_CLUSTERS, n_init=3, random_state=42)
    labels    = km.fit_predict(emb)
    centroids = km.cluster_centers_

    valid_strata = [k for k in range(N_CLUSTERS) if (labels == k).sum() >= 100]

    print("    cross-distances...", flush=True)
    cross_dists = np.full(V, np.inf)
    for k in valid_strata:
        mask = labels == k
        vecs = emb[mask]
        idx  = np.where(mask)[0]
        min_d = np.full(len(vecs), np.inf)
        for j in valid_strata:
            if j == k:
                continue
            d = np.linalg.norm(vecs - centroids[j][None, :], axis=1)
            min_d = np.minimum(min_d, d)
        cross_dists[idx] = min_d

    finite = cross_dists[np.isfinite(cross_dists)]
    bnd_thr = np.percentile(finite, BND_PCT)
    int_thr = np.percentile(finite, INT_PCT)

    geo = {}
    for i in range(V):
        cd = float(cross_dists[i]) if np.isfinite(cross_dists[i]) else None
        pr = None
        if cd is not None:
            pr = float((cross_dists[i] > bnd_thr).sum() / len(finite) * 100)
        zone = ("switchboard" if (cd is not None and cross_dists[i] <= bnd_thr) else
                "interior"   if (cd is not None and cross_dists[i] >= int_thr) else
                "middle")
        geo[i] = dict(id=i, zone=zone, cross_dist=cd,
                      pct_rank=pr, stratum=int(labels[i]))
    return geo


def load_or_compute_geography(model_name, ckpt_dir):
    """Load Sub-I geography JSON for 70M, else compute inline at step143000."""
    if model_name == "pythia-70m":
        geo_path = BASE / "results" / "token_geography_step143000.json"
        if geo_path.exists():
            print(f"  Loading geography from {geo_path}...", flush=True)
            with open(geo_path) as f:
                recs = json.load(f)
            geo = {r['id']: r for r in recs}
            print(f"  {len(geo)} records loaded")
            return geo

    print(f"  Computing geography for {model_name} at step143000...", flush=True)
    emb = load_embedding(ckpt_dir, "step143000")
    geo = compute_geography(emb)
    zones = {}
    for r in geo.values():
        zones[r['zone']] = zones.get(r['zone'], 0) + 1
    print(f"  zones: {zones}")
    return geo


# ── frequency quartiles ──────────────────────────────────────────────────────

def get_freq_quartiles(ckpt_dir, geo):
    """BOS forward pass → freq rank → Q1–Q4 within switchboard (Q1=most frequent)."""
    path = ckpt_dir / "step143000"
    print("  Frequency pass for quartile labels...", flush=True)
    m   = GPTNeoXForCausalLM.from_pretrained(str(path), torch_dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    bos_id = tok.bos_token_id or 0
    with torch.no_grad():
        m.eval()
        out = m(torch.tensor([[bos_id]]))
    logits = out.logits[0, -1, :].float().numpy()
    del m

    log_z    = np.log(np.sum(np.exp(logits - logits.max()))) + logits.max()
    log_freq = logits - log_z
    freq_rank = stats.rankdata(-log_freq)   # rank 1 = most frequent

    V = len(freq_rank)
    sw_ids = sorted(i for i in geo if geo[i]['zone'] == 'switchboard' and i < V)
    sw_sorted = sorted(sw_ids, key=lambda i: freq_rank[i])

    n_sw = len(sw_sorted)
    freq_quartile = {}
    for idx, tok_id in enumerate(sw_sorted):
        q = min(int(idx * 4 / n_sw), 3)
        freq_quartile[tok_id] = f"Q{q + 1}"

    print(f"  Q breakdown: "
          + "  ".join(f"Q{q+1}={sum(1 for v in freq_quartile.values() if v==f'Q{q+1}')}"
                      for q in range(4)),
          flush=True)
    return freq_quartile


# ── LID estimator ────────────────────────────────────────────────────────────

def per_token_lid_mle(emb, k):
    """Levina-Bickel MLE per token. Returns (V,); NaN for degenerate neighbourhoods."""
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm='auto',
                          metric='euclidean', n_jobs=-1)
    nn.fit(emb)
    dists, _ = nn.kneighbors(emb)   # (V, k+1); col0 = self (dist≈0)
    dists = dists[:, 1:]             # (V, k)

    r_k = dists[:, -1]
    r_j = dists[:, :-1]

    valid      = (r_j.min(axis=1) > 1e-10) & (r_k > 1e-10)
    log_ratios = np.log(r_k[:, None] / np.maximum(r_j, 1e-10))
    mean_log   = np.mean(log_ratios, axis=1)
    return np.where(valid & (mean_log > 1e-10), 1.0 / mean_log, np.nan)


# ── stats helpers ────────────────────────────────────────────────────────────

def gstats(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)])
    if len(v) == 0:
        return dict(n=0)
    return dict(n=int(len(v)), mean=float(np.mean(v)),
                median=float(np.median(v)),
                p25=float(np.percentile(v, 25)),
                p75=float(np.percentile(v, 75)),
                std=float(np.std(v)))


def ks2(a, b):
    a = [x for x in a if x is not None and np.isfinite(x)]
    b = [x for x in b if x is not None and np.isfinite(x)]
    if not a or not b:
        return None
    res = stats.ks_2samp(a, b)
    return dict(D=float(res.statistic), p=float(res.pvalue),
                median_a=float(np.median(a)), median_b=float(np.median(b)),
                direction="a>b" if np.median(a) > np.median(b) else "a<b")


# ── per-model analysis ───────────────────────────────────────────────────────

def run_model(model_name):
    ckpt_dir = BASE / "checkpoints" / model_name

    print(f"\n{'='*64}")
    print(f"  {model_name}")
    print(f"{'='*64}")

    geo           = load_or_compute_geography(model_name, ckpt_dir)
    freq_quartile = get_freq_quartiles(ckpt_dir, geo)

    # Only step143000 for scale comparison (step1000 already done for 70M)
    steps = ["step143000"]
    if model_name == "pythia-70m":
        steps.append("step1000")

    all_results = {}

    for step in steps:
        ckpt_path = ckpt_dir / step
        if not ckpt_path.exists():
            print(f"\n[{step}] missing, skip")
            continue

        print(f"\n  [{step}]", flush=True)
        emb = load_embedding(ckpt_dir, step)
        V   = len(emb)
        print(f"  d_model={emb.shape[1]}  V={V}", flush=True)

        lid_by_k = {}
        for k in K_VALUES:
            print(f"  [k={k}] NearestNeighbours...", flush=True)
            lid_by_k[k] = per_token_lid_mle(emb, k)
            print(f"    valid={np.sum(np.isfinite(lid_by_k[k]))}/{V}"
                  f"  global_median={np.nanmedian(lid_by_k[k]):.2f}")

        records = []
        for i in range(V):
            if i not in geo:
                continue
            g   = geo[i]
            rec = dict(id=i, zone=g['zone'], cross_dist=g['cross_dist'],
                       pct_rank=g['pct_rank'], stratum=g['stratum'],
                       freq_quartile=freq_quartile.get(i))
            for k in K_VALUES:
                v = lid_by_k[k][i]
                rec[f'lid_k{k}'] = float(v) if np.isfinite(v) else None
            records.append(rec)

        out_json = RESULTS / f"per_token_lid_{model_name}_{step}.json"
        with open(out_json, 'w') as f:
            json.dump(records, f, ensure_ascii=False)
        print(f"  Saved {len(records)} records → {out_json}")

        def lid_vals(zone=None, quartile=None, k=K_PRIMARY):
            return [r[f'lid_k{k}'] for r in records
                    if (zone is None or r['zone'] == zone)
                    and (quartile is None or r['freq_quartile'] == quartile)]

        zones = ('switchboard', 'middle', 'interior')
        quart = ('Q1', 'Q2', 'Q3', 'Q4')

        print(f"\n  Zone distributions (k={K_PRIMARY}):")
        zone_stats = {}
        for z in zones:
            s = gstats(lid_vals(zone=z))
            zone_stats[z] = s
            if s['n'] > 0:
                print(f"    {z:12s}: n={s['n']:6d}  median={s['median']:.1f}"
                      f"  IQR=[{s['p25']:.1f}, {s['p75']:.1f}]")

        print(f"\n  Freq quartiles within switchboard (k={K_PRIMARY}):")
        q_stats = {}
        for q in quart:
            s = gstats(lid_vals(zone='switchboard', quartile=q))
            q_stats[q] = s
            if s['n'] > 0:
                print(f"    {q}: n={s['n']:4d}  median={s['median']:.1f}"
                      f"  IQR=[{s['p25']:.1f}, {s['p75']:.1f}]")

        ks_pl1    = ks2(lid_vals('switchboard'), lid_vals('interior'))
        ks_pl3    = ks2(lid_vals('switchboard', 'Q3'), lid_vals('switchboard', 'Q1'))
        ks_sw_mid = ks2(lid_vals('switchboard'), lid_vals('middle'))

        print(f"\n  KS tests (k={K_PRIMARY}):")
        for label, result in [("SW vs INT", ks_pl1), ("Q3 vs Q1", ks_pl3),
                               ("SW vs MID", ks_sw_mid)]:
            if result:
                print(f"    {label}: D={result['D']:.3f}  p={result['p']:.2e}"
                      f"  {result['direction']}"
                      f"  med_a={result['median_a']:.1f}  med_b={result['median_b']:.1f}")

        sensitivity = {}
        print(f"\n  SW vs INT sensitivity across k:")
        for k in K_VALUES:
            sw_k  = lid_vals('switchboard', k=k)
            int_k = lid_vals('interior',    k=k)
            s_sw  = gstats(sw_k); s_int = gstats(int_k)
            ks_k  = ks2(sw_k, int_k)
            sensitivity[f'k{k}'] = dict(switchboard=s_sw, interior=s_int, ks=ks_k)
            if s_sw['n'] > 0 and s_int['n'] > 0 and ks_k:
                print(f"    k={k:3d}: SW={s_sw['median']:.1f}  INT={s_int['median']:.1f}"
                      f"  D={ks_k['D']:.3f}  {ks_k['direction']}")

        # Q3/Q1 ratio
        sw_q3 = gstats(lid_vals('switchboard', 'Q3'))
        sw_q1 = gstats(lid_vals('switchboard', 'Q1'))
        q3q1_ratio = (sw_q3['median'] / sw_q1['median']
                      if sw_q1.get('median', 0) > 0 else None)
        if q3q1_ratio:
            print(f"\n  Q3/Q1 ratio: {q3q1_ratio:.1f}×")

        all_results[step] = dict(
            zone_stats=zone_stats, quartile_stats=q_stats,
            sensitivity=sensitivity,
            ks_tests=dict(PL1=ks_pl1, PL3=ks_pl3, SW_vs_MID=ks_sw_mid),
            q3q1_ratio=q3q1_ratio,
        )

    # PL2 for 70M
    if "step143000" in all_results and "step1000" in all_results:
        sw1  = all_results["step1000"]["zone_stats"]["switchboard"].get("median", 0)
        int1 = all_results["step1000"]["zone_stats"]["interior"].get("median", 0)
        sw2  = all_results["step143000"]["zone_stats"]["switchboard"].get("median", 0)
        int2 = all_results["step143000"]["zone_stats"]["interior"].get("median", 0)
        gap1 = sw1 - int1; gap2 = sw2 - int2
        verdict = "PL2 CONFIRMED" if gap2 > gap1 else "PL2 FALSIFIED"
        print(f"\n  PL2 gap step1000={gap1:+.1f}  step143000={gap2:+.1f}  → {verdict}")
        all_results["PL2"] = dict(gap_step1000=gap1, gap_step143000=gap2, verdict=verdict)

    out = RESULTS / f"lid_summary_{model_name}.json"
    with open(out, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Saved → {out}")

    return all_results


# ── cross-model comparison ───────────────────────────────────────────────────

def compare_models():
    models = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m"]
    d_model = {"pythia-14m": 128, "pythia-31m": 256,
               "pythia-70m": 512, "pythia-160m": 768}

    summaries = {}
    for m in models:
        p = RESULTS / f"lid_summary_{m}.json"
        if p.exists():
            with open(p) as f:
                summaries[m] = json.load(f)

    if not summaries:
        print("No summary files found.")
        return

    print(f"\n{'='*72}")
    print("  CROSS-SCALE COMPARISON — Per-token Local LID (k=50, step143000)")
    print(f"{'='*72}")

    print(f"\n── Zone medians ──")
    header = f"  {'model':<14} {'d':>4}  {'sw_med':>8}  {'mid_med':>8}  {'int_med':>8}  {'mid>int?':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for m in models:
        if m not in summaries:
            continue
        s = summaries[m].get("step143000", {})
        zs = s.get("zone_stats", {})
        sw  = zs.get("switchboard", {}).get("median", float("nan"))
        mid = zs.get("middle",      {}).get("median", float("nan"))
        intr= zs.get("interior",    {}).get("median", float("nan"))
        mid_wins = "YES" if mid > intr else "no"
        print(f"  {m:<14} {d_model[m]:>4}  {sw:>8.0f}  {mid:>8.0f}  {intr:>8.0f}  {mid_wins:>8}")

    print(f"\n── Q3/Q1 ratio within switchboard ──")
    print(f"  {'model':<14} {'d':>4}  {'Q1_med':>8}  {'Q2_med':>8}  {'Q3_med':>8}  {'Q4_med':>8}  {'Q3/Q1':>8}")
    print("  " + "-" * 68)
    for m in models:
        if m not in summaries:
            continue
        s  = summaries[m].get("step143000", {})
        qs = s.get("quartile_stats", {})
        q1 = qs.get("Q1", {}).get("median", float("nan"))
        q2 = qs.get("Q2", {}).get("median", float("nan"))
        q3 = qs.get("Q3", {}).get("median", float("nan"))
        q4 = qs.get("Q4", {}).get("median", float("nan"))
        ratio = s.get("q3q1_ratio") or (q3/q1 if q1 > 0 else float("nan"))
        print(f"  {m:<14} {d_model[m]:>4}  {q1:>8.0f}  {q2:>8.0f}  {q3:>8.0f}  {q4:>8.0f}  {ratio:>8.1f}×")

    print(f"\n── KS: SW vs INT (PL1) ──")
    for m in models:
        if m not in summaries:
            continue
        s  = summaries[m].get("step143000", {})
        ks = s.get("ks_tests", {}).get("PL1")
        if ks:
            print(f"  {m:<14}: D={ks['D']:.3f}  p={ks['p']:.2e}  {ks['direction']}")

    print(f"\n── KS: Q3 vs Q1 (PL3) ──")
    for m in models:
        if m not in summaries:
            continue
        s  = summaries[m].get("step143000", {})
        ks = s.get("ks_tests", {}).get("PL3")
        if ks:
            print(f"  {m:<14}: D={ks['D']:.3f}  p={ks['p']:.2e}  {ks['direction']}"
                  f"  med_Q3={ks['median_a']:.0f}  med_Q1={ks['median_b']:.0f}")

    # PS verdicts
    print(f"\n── Scale predictions ──")
    for m in ["pythia-14m", "pythia-31m"]:
        if m not in summaries:
            continue
        s  = summaries[m].get("step143000", {})
        ks = s.get("ks_tests", {}).get("PL3")
        ratio = s.get("q3q1_ratio")
        ratio_str = f"{ratio:.1f}" if ratio is not None else "N/A"
        verdict = "PS2 CONFIRMED" if (ratio is None or ratio < 10) else "PS2 FALSIFIED"
        print(f"  {m}: Q3/Q1={ratio_str}×  → {verdict}")
    for m in ["pythia-160m"]:
        if m not in summaries:
            continue
        s  = summaries[m].get("step143000", {})
        ratio = s.get("q3q1_ratio")
        ratio_str = f"{ratio:.1f}" if ratio is not None else "N/A"
        verdict = "PS1 CONFIRMED" if (ratio and ratio >= 10) else "PS1 FALSIFIED"
        print(f"  {m}: Q3/Q1={ratio_str}×  → {verdict}")

    # PS3 — middle highest?
    print(f"\n── PS3: middle > interior? ──")
    for m in ["pythia-70m", "pythia-160m"]:
        if m not in summaries:
            continue
        s  = summaries[m].get("step143000", {})
        zs = s.get("zone_stats", {})
        mid  = zs.get("middle",   {}).get("median", 0)
        intr = zs.get("interior", {}).get("median", 0)
        verdict = "PS3 CONFIRMED" if mid > intr else "PS3 FALSIFIED"
        print(f"  {m}: middle={mid:.0f}  interior={intr:.0f}  → {verdict}")


# ── entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default="pythia-70m",
                        help="Model to run, e.g. pythia-14m, pythia-70m, pythia-160m")
    parser.add_argument("--compare", action="store_true",
                        help="Print cross-model comparison table from existing summaries")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)

    if args.compare:
        compare_models()
        return

    run_model(args.model)


if __name__ == "__main__":
    main()
