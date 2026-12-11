#!/usr/bin/env python3
"""
l0_lid_sweep.py — TwoNN intrinsic dimension sweep across Pythia-70M checkpoints.

Sub-H: tracks mean local intrinsic dimension of L0 embedding table across
all 10 training checkpoints. Tests three-phase temporal dissociation:

  PH1 — Phase 1 local maximum: step64 LID > step0 or step256
  PH2 — Phase 2 monotone drop: LID decreases through step4000
  PH3 — Inflection at step4000: Phase 2 slope > 2× Phase 3 slope
  PH4 — Phase 3 plateau/slow continuation

Estimator: TwoNN (Facco et al. 2017).
  d̂ = N / Σ_i ln(r2_i / r1_i)
where r1, r2 are distances to 1st and 2nd nearest neighbour.

Surrogate null (Gaussian, same global covariance) at step0, step64,
step4000, step143000 — 20 draws each.

Output: subH_lid_sweep/results/lid_sweep.json
"""
import json, warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from transformers import GPTNeoXForCausalLM

warnings.filterwarnings("ignore")

CKPT_DIR  = Path(__file__).parent / "checkpoints" / "pythia-70m"
RESULTS   = Path(__file__).parent / "subH_lid_sweep" / "results"

STEPS_ALL  = ["step0", "step64", "step256", "step1000", "step4000",
              "step16000", "step32000", "step64000", "step100000", "step143000"]
STEPS_SURR = ["step0", "step64", "step4000", "step143000"]

N_SAMPLE = 10_000   # tokens subsampled from vocabulary for each checkpoint
N_SURR   = 20       # surrogate draws per step
SEED     = 42


# ── estimator ────────────────────────────────────────────────────────────────

def twonn_lid(vecs: np.ndarray) -> dict:
    """
    TwoNN estimator on a point cloud.

    Returns dict:
      mean_lid, median_lid, p25, p75 — distribution of per-token estimates
      global_lid — single estimate from full sample (d̂ = N / Σ ln μ)
      n_used     — points after removing duplicates (r1 ≈ 0)
    """
    # n_neighbors=3: querying the fitted set returns [self(0), r1, r2] in cols 0,1,2
    nbrs = NearestNeighbors(n_neighbors=3, algorithm='auto').fit(vecs)
    dists, _ = nbrs.kneighbors(vecs)
    r1 = dists[:, 1]   # first non-self neighbour
    r2 = dists[:, 2]   # second non-self neighbour

    # Remove degenerate points (duplicate embeddings → r1 = 0)
    valid = r1 > 1e-12
    r1, r2 = r1[valid], r2[valid]
    n = len(r1)
    if n < 10:
        nan = float('nan')
        return dict(mean_lid=nan, median_lid=nan, p25=nan, p75=nan,
                    global_lid=nan, n_used=n)

    mu = r2 / r1                          # μ_i ≥ 1 by construction
    log_mu = np.log(mu)

    # Global estimate: MLE for Pareto exponent
    global_lid = float(n / log_mu.sum())

    # Per-token estimates: d_i = 1 / ln(μ_i) (each point contributes one estimate)
    per_token = 1.0 / log_mu
    per_token = per_token[np.isfinite(per_token) & (per_token > 0) & (per_token < 2000)]

    return dict(
        mean_lid   = float(np.mean(per_token)),
        median_lid = float(np.median(per_token)),
        p25        = float(np.percentile(per_token, 25)),
        p75        = float(np.percentile(per_token, 75)),
        global_lid = global_lid,
        n_used     = n,
    )


# ── data loading ─────────────────────────────────────────────────────────────

def load_embedding(ckpt_path: Path) -> np.ndarray:
    m = GPTNeoXForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=torch.float32)
    emb = m.gpt_neox.embed_in.weight.detach().float().numpy()
    del m
    return emb


def subsample(emb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(emb)
    idx = rng.choice(n, min(N_SAMPLE, n), replace=False)
    return emb[idx]


def make_surrogate(emb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Gaussian with same global covariance (same recipe as Sub-E/F)."""
    n, d = emb.shape
    pca = PCA(n_components=min(d, n - 1))
    pca.fit(emb)
    std = np.sqrt(pca.explained_variance_)
    z = rng.standard_normal((n, len(std))) * std[None, :]
    return (z @ pca.components_ + pca.mean_[None, :]).astype(np.float32)


# ── statistics ───────────────────────────────────────────────────────────────

def surr_stats(vals: list) -> dict:
    v = [x for x in vals if np.isfinite(x)]
    if not v:
        nan = float('nan')
        return dict(mean=nan, sd=nan, p05=nan, p95=nan)
    return dict(mean=float(np.mean(v)), sd=float(np.std(v)),
                p05=float(np.percentile(v, 5)),
                p95=float(np.percentile(v, 95)))


def zscore(val: float, surr_vals: list) -> float:
    v = [x for x in surr_vals if np.isfinite(x)]
    if not v or not np.isfinite(val):
        return float('nan')
    s = float(np.std(v))
    return float((val - np.mean(v)) / s) if s > 1e-12 else float('nan')


# ── slope helper ─────────────────────────────────────────────────────────────

def log_slope(lid_a: float, lid_b: float, step_a: int, step_b: int) -> float:
    """ΔLID / Δlog_step between two checkpoints."""
    if not (np.isfinite(lid_a) and np.isfinite(lid_b)):
        return float('nan')
    return (lid_b - lid_a) / (np.log(step_b) - np.log(step_a))


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / "lid_sweep.json"
    rng = np.random.default_rng(SEED)
    all_results = {}

    for step in STEPS_ALL:
        ckpt_path = CKPT_DIR / step
        if not ckpt_path.exists():
            print(f"[{step}] missing, skip")
            continue

        print(f"\n── {step} ──────────────────────────────────────", flush=True)
        emb = load_embedding(ckpt_path)
        print(f"  Embedding: {emb.shape}", flush=True)

        sample = subsample(emb, rng)
        trained = twonn_lid(sample)
        print(f"  global_lid={trained['global_lid']:.2f}"
              f"  mean_lid={trained['mean_lid']:.2f}"
              f"  n_used={trained['n_used']}", flush=True)

        entry = dict(trained=trained)

        if step in STEPS_SURR:
            print(f"  Surrogate null ({N_SURR} draws)...", flush=True)
            s_global, s_mean = [], []

            for i in range(N_SURR):
                surr   = make_surrogate(emb, rng)
                s_samp = subsample(surr, rng)
                m      = twonn_lid(s_samp)
                s_global.append(m['global_lid'])
                s_mean.append(m['mean_lid'])
                if (i + 1) % 5 == 0:
                    print(f"    {i+1}/{N_SURR}", flush=True)

            ss_global = surr_stats(s_global)
            ss_mean   = surr_stats(s_mean)
            z_global  = zscore(trained['global_lid'], s_global)
            z_mean    = zscore(trained['mean_lid'],   s_mean)

            print(f"  z_global={z_global:+.2f}  z_mean={z_mean:+.2f}"
                  f"  surr_global_mean={ss_global['mean']:.2f}", flush=True)

            entry.update(dict(
                surrogate_global = ss_global,
                surrogate_mean   = ss_mean,
                z_global         = z_global,
                z_mean           = z_mean,
                below_surr_p05   = bool(
                    np.isfinite(trained['global_lid']) and
                    trained['global_lid'] < ss_global['p05']
                ),
            ))

        all_results[step] = entry

    # ── PH3 slope ratio ───────────────────────────────────────────────────────
    step_nums = dict(step0=1, step64=64, step256=256, step1000=1000, step4000=4000,
                     step16000=16000, step32000=32000, step64000=64000,
                     step100000=100000, step143000=143000)

    def get_lid(step):
        if step not in all_results:
            return float('nan')
        return all_results[step]['trained']['global_lid']

    slope_phase2 = log_slope(get_lid("step1000"), get_lid("step4000"),
                             step_nums["step1000"], step_nums["step4000"])
    slope_phase3 = log_slope(get_lid("step4000"), get_lid("step32000"),
                             step_nums["step4000"], step_nums["step32000"])
    slope_ratio  = float(abs(slope_phase2) / abs(slope_phase3)) if (
        np.isfinite(slope_phase2) and np.isfinite(slope_phase3) and
        abs(slope_phase3) > 1e-12
    ) else float('nan')

    all_results["_ph3_slopes"] = dict(
        slope_phase2 = slope_phase2,
        slope_phase3 = slope_phase3,
        slope_ratio  = slope_ratio,
        ph3_confirmed = bool(np.isfinite(slope_ratio) and slope_ratio > 2.0),
    )

    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_path}")

    # ── summary table ─────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print(f"{'step':>12}  {'global_lid':>10}  {'mean_lid':>10}  {'z_global':>9}")
    print("-" * 72)
    for step in STEPS_ALL:
        if step not in all_results:
            continue
        t = all_results[step]['trained']
        z = all_results[step].get('z_global', float('nan'))
        zstr = f"{z:+.2f}" if np.isfinite(z) else "   —"
        print(f"{step:>12}  {t['global_lid']:>10.2f}  {t['mean_lid']:>10.2f}  {zstr:>9}")

    # ── PH verdicts ───────────────────────────────────────────────────────────
    print("\nPH VERDICTS")

    lid_s0  = get_lid("step0")
    lid_s64 = get_lid("step64")
    lid_s256 = get_lid("step256")
    lid_s1k  = get_lid("step1000")
    lid_s4k  = get_lid("step4000")
    lid_s32k = get_lid("step32000")
    lid_s143k = get_lid("step143000")

    ph1 = bool(np.isfinite(lid_s64) and (lid_s64 > lid_s0 or lid_s64 > lid_s256))
    print(f"  PH1 (step64 local max): {ph1}"
          f"  lid(64)={lid_s64:.2f}  lid(0)={lid_s0:.2f}  lid(256)={lid_s256:.2f}")

    # PH2: monotone drop from max(step64,step0) to step4000
    phase2_steps = ["step64", "step256", "step1000", "step4000"]
    lids_p2 = [get_lid(s) for s in phase2_steps if s in all_results]
    ph2 = bool(all(np.isfinite(x) for x in lids_p2) and
               all(lids_p2[i] >= lids_p2[i+1] for i in range(len(lids_p2)-1)))
    print(f"  PH2 (Phase 2 monotone drop): {ph2}"
          f"  {' → '.join(f'{x:.1f}' for x in lids_p2)}")

    slopes = all_results["_ph3_slopes"]
    print(f"  PH3 (inflection at step4000): {slopes['ph3_confirmed']}"
          f"  slope_p2={slopes['slope_phase2']:.3f}"
          f"  slope_p3={slopes['slope_phase3']:.3f}"
          f"  ratio={slopes['slope_ratio']:.2f}x")

    phase3_steps = ["step32000", "step64000", "step100000", "step143000"]
    lids_p3 = [get_lid(s) for s in phase3_steps if s in all_results]
    p2_drop = lid_s4k - lid_s32k if np.isfinite(lid_s4k) and np.isfinite(lid_s32k) else float('nan')
    p2_total = lid_s64 - lid_s4k  if np.isfinite(lid_s64) and np.isfinite(lid_s4k) else float('nan')
    ph4 = bool(np.isfinite(p2_drop) and np.isfinite(p2_total) and
               p2_total > 1e-3 and abs(p2_drop) < 0.1 * abs(p2_total))
    print(f"  PH4 (Phase 3 plateau): {ph4}"
          f"  P3 drop={p2_drop:.2f}  P2 total drop={p2_total:.2f}")


if __name__ == "__main__":
    main()
