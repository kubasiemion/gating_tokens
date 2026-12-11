#!/usr/bin/env python3
"""
l0_hinge_geometry.py — Hinge geometry tests for L0 embedding table.

Sub-F: discriminating tests for whether the Sub-D/E crease signal has hinge
structure. Three measurements:

  1. Mutual alignment  — both strata in a pair pointing toward each other
                         (symmetric; global anisotropy is one-sided at most)
  2. Face-to-face ratio — dist_along_leading / dist_perp_to_leading < 1
                          → strata are closer in fold direction than perpendicular
  3. Boundary token ID  — local intrinsic dimension drop at stratum interface
                          (boundary tokens occupy lower-D subspace than interior)

Pre-registered predictions PE1-PE4 in subF_hinge_geometry/README.md.
Surrogate null (same global covariance, no local structure) run at
step0, step4000, step143000.

Output: subF_hinge_geometry/results/l0_hinge_geometry.json
"""
import json, warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from transformers import GPTNeoXForCausalLM

warnings.filterwarnings("ignore")

CKPT_DIR = Path(__file__).parent / "checkpoints" / "pythia-70m"
RESULTS  = Path(__file__).parent / "subF_hinge_geometry" / "results"

STEPS_ALL  = ["step0", "step64", "step256", "step1000", "step4000",
              "step32000", "step143000"]
STEPS_SURR = ["step0", "step4000", "step143000"]

N_CLUSTERS    = 20
MIN_STRATUM   = 200
N_RUNS        = 3
N_SURR        = 20
MAX_ID_SAMPLE = 500   # tokens per group for intrinsic dimension estimate
K_ID          = 5     # k-NN order for Levina-Bickel estimator


def load_embedding(ckpt_path):
    m = GPTNeoXForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=torch.float32)
    emb = m.gpt_neox.embed_in.weight.detach().float().numpy()
    del m
    return emb


def make_surrogate(emb, rng):
    """Gaussian with same global covariance as emb (same recipe as Sub-E)."""
    n, d = emb.shape
    pca = PCA(n_components=min(d, n - 1))
    pca.fit(emb)
    std = np.sqrt(pca.explained_variance_)
    z = rng.standard_normal((n, len(std))) * std[None, :]
    return (z @ pca.components_ + pca.mean_[None, :]).astype(np.float32)


def levina_bickel_id(vecs, k_nn=K_ID, max_sample=MAX_ID_SAMPLE, seed=42):
    """
    Levina-Bickel intrinsic dimension estimator.
    Subsamples to max_sample for speed. Returns NaN if insufficient points.
    """
    rng = np.random.default_rng(seed)
    n = len(vecs)
    if n > max_sample:
        vecs = vecs[rng.choice(n, max_sample, replace=False)]
        n = max_sample
    if n < k_nn + 2:
        return float('nan')

    nbrs = NearestNeighbors(n_neighbors=k_nn + 1, algorithm='auto').fit(vecs)
    dists, _ = nbrs.kneighbors(vecs)
    dists = dists[:, 1:]          # drop self (distance = 0)

    r_k = dists[:, -1]            # k-th NN distance (outermost)
    eps = 1e-30
    # sum of log(r_k / r_m) for m = 1 .. k-1
    log_ratios = np.log(r_k[:, None] / (dists[:, :-1] + eps) + eps)
    d_hat = (k_nn - 1) / (log_ratios.sum(axis=1) + eps)
    d_hat = d_hat[np.isfinite(d_hat) & (d_hat > 0) & (d_hat < 1000)]
    return float(np.mean(d_hat)) if len(d_hat) > 0 else float('nan')


def compute_hinge_metrics(emb, labels, centroids, n_clusters, seed=42):
    """
    For a clustered embedding matrix, compute all three hinge measurements.

    Returns dict:
      mutual_align_mean  — mean of (cos_k + cos_j)/2 over nearest-neighbour pairs
      single_align_mean  — mean of cos_k (one-sided; replicates Sub-D bnd_align)
      face_ratio_mean    — mean of dist_along_leading / dist_perp_to_leading
      boundary_id        — Levina-Bickel ID for boundary token set
      interior_id        — Levina-Bickel ID for interior token set
      n_bnd / n_int      — token counts per group
      n_pairs            — number of valid nearest-neighbour pairs
    """
    # PCA per stratum → leading eigenvector
    stratum_leading = {}
    for k in range(n_clusters):
        vecs = emb[labels == k]
        if len(vecs) < MIN_STRATUM:
            continue
        n_comp = min(32, len(vecs) - 1, emb.shape[1])
        if n_comp < 2:
            continue
        pca = PCA(n_components=n_comp)
        pca.fit(vecs)
        stratum_leading[k] = pca.components_[0]

    valid = list(stratum_leading.keys())
    _nan = float('nan')
    if len(valid) < 2:
        return dict(mutual_align_mean=_nan, single_align_mean=_nan,
                    face_ratio_mean=_nan, boundary_id=_nan, interior_id=_nan,
                    n_bnd=0, n_int=0, n_pairs=0)

    # Nearest-neighbour pairs: measurements 1 and 2
    mutual_aligns, single_aligns, face_ratios = [], [], []

    for k in valid:
        others = [(j, np.linalg.norm(centroids[k] - centroids[j]))
                  for j in valid if j != k]
        nearest_j, _ = min(others, key=lambda x: x[1])

        diff = centroids[nearest_j] - centroids[k]
        dist_total = np.linalg.norm(diff)
        if dist_total < 1e-12:
            continue
        dir_k_to_j = diff / dist_total

        leading_k = stratum_leading[k]

        # single-sided boundary alignment (replicates Sub-D bnd_align)
        cos_k = float(abs(np.dot(leading_k, dir_k_to_j)))
        single_aligns.append(cos_k)

        # mutual alignment: does nearest_j also point back toward k?
        if nearest_j in stratum_leading:
            leading_j = stratum_leading[nearest_j]
            cos_j = float(abs(np.dot(leading_j, -dir_k_to_j)))
            mutual_aligns.append((cos_k + cos_j) / 2.0)

        # face-to-face ratio: dist along leading eigvec vs perpendicular
        dist_along = abs(np.dot(diff, leading_k))
        dist_perp  = np.sqrt(max(dist_total**2 - dist_along**2, 1e-24))
        face_ratios.append(float(dist_along / dist_perp))

    # Boundary token intrinsic dimension: measurement 3
    # Proxy: distance from each token to nearest centroid of a different stratum
    cross_dists = np.full(len(emb), np.inf)
    for k in valid:
        indices_k = np.where(labels == k)[0]
        vecs_k    = emb[indices_k]
        min_d     = np.full(len(vecs_k), np.inf)
        for j in valid:
            if j == k:
                continue
            d = np.linalg.norm(vecs_k - centroids[j][None, :], axis=1)
            min_d = np.minimum(min_d, d)
        cross_dists[indices_k] = min_d

    eps_bnd  = np.percentile(cross_dists, 5)
    eps_int  = np.percentile(cross_dists, 50)
    bnd_mask = cross_dists < eps_bnd
    int_mask = cross_dists > eps_int

    bnd_id = levina_bickel_id(emb[bnd_mask], seed=seed) if bnd_mask.sum() >= 20 else _nan
    int_id = levina_bickel_id(emb[int_mask], seed=seed) if int_mask.sum() >= 20 else _nan

    return dict(
        mutual_align_mean = float(np.mean(mutual_aligns)) if mutual_aligns else _nan,
        single_align_mean = float(np.mean(single_aligns)) if single_aligns else _nan,
        face_ratio_mean   = float(np.mean(face_ratios))   if face_ratios   else _nan,
        boundary_id       = bnd_id,
        interior_id       = int_id,
        n_bnd             = int(bnd_mask.sum()),
        n_int             = int(int_mask.sum()),
        n_pairs           = len(mutual_aligns),
    )


def _finite(vals):
    return [x for x in vals if np.isfinite(x)]


def surr_stats(vals):
    v = _finite(vals)
    if not v:
        return dict(mean=float('nan'), sd=float('nan'), p05=float('nan'), p95=float('nan'))
    return dict(mean=float(np.mean(v)), sd=float(np.std(v)),
                p05=float(np.percentile(v, 5)),
                p95=float(np.percentile(v, 95)))


def zscore(val, vals):
    v = _finite(vals)
    if not v or not np.isfinite(val):
        return float('nan')
    s = np.std(v)
    return float((val - np.mean(v)) / s) if s > 1e-12 else float('nan')


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / "l0_hinge_geometry.json"
    rng = np.random.default_rng(0)
    all_results = {}

    for step in STEPS_ALL:
        ckpt_path = CKPT_DIR / step
        if not ckpt_path.exists():
            print(f"[{step}] missing, skip")
            continue

        print(f"\n── {step} ──────────────────────────────────────", flush=True)
        emb = load_embedding(ckpt_path)
        print(f"  Embedding: {emb.shape}", flush=True)

        print("  K-means...", flush=True)
        km        = KMeans(n_clusters=N_CLUSTERS, n_init=N_RUNS, random_state=42)
        labels    = km.fit_predict(emb)
        centroids = km.cluster_centers_

        print("  Hinge metrics...", flush=True)
        trained = compute_hinge_metrics(emb, labels, centroids, N_CLUSTERS)
        print(f"  mutual={trained['mutual_align_mean']:.3f}"
              f"  single={trained['single_align_mean']:.3f}"
              f"  face_r={trained['face_ratio_mean']:.3f}"
              f"  bnd_id={trained['boundary_id']:.2f}"
              f"  int_id={trained['interior_id']:.2f}", flush=True)

        entry = dict(trained=trained)

        if step in STEPS_SURR:
            print(f"  Surrogate null ({N_SURR} draws)...", flush=True)
            s_mutual, s_single, s_face, s_bnd_id, s_int_id = [], [], [], [], []

            for i in range(N_SURR):
                surr   = make_surrogate(emb, rng)
                km_s   = KMeans(n_clusters=N_CLUSTERS, n_init=N_RUNS, random_state=i)
                lb_s   = km_s.fit_predict(surr)
                ct_s   = km_s.cluster_centers_
                m      = compute_hinge_metrics(surr, lb_s, ct_s, N_CLUSTERS, seed=i)
                s_mutual.append(m['mutual_align_mean'])
                s_single.append(m['single_align_mean'])
                s_face.append(m['face_ratio_mean'])
                s_bnd_id.append(m['boundary_id'])
                s_int_id.append(m['interior_id'])
                if (i + 1) % 5 == 0:
                    print(f"    {i+1}/{N_SURR}", flush=True)

            surr_summary = dict(
                mutual_align = surr_stats(s_mutual),
                single_align = surr_stats(s_single),
                face_ratio   = surr_stats(s_face),
                boundary_id  = surr_stats(s_bnd_id),
                interior_id  = surr_stats(s_int_id),
            )
            zm = zscore(trained['mutual_align_mean'], s_mutual)
            zs = zscore(trained['single_align_mean'], s_single)
            zf = zscore(trained['face_ratio_mean'],   s_face)
            zb = zscore(trained['boundary_id'],       s_bnd_id)
            zi = zscore(trained['interior_id'],       s_int_id)

            print(f"  z_mutual={zm:+.2f}  z_face={zf:+.2f}"
                  f"  z_bnd_id={zb:+.2f}", flush=True)

            entry.update(dict(
                surrogate           = surr_summary,
                z_mutual            = zm,
                z_single            = zs,
                z_face              = zf,
                z_bnd_id            = zb,
                z_int_id            = zi,
                mutual_exceeds_p95  = bool(
                    np.isfinite(trained['mutual_align_mean']) and
                    trained['mutual_align_mean'] > surr_stats(s_mutual)['p95']
                ),
                face_below_surr_p05 = bool(
                    np.isfinite(trained['face_ratio_mean']) and
                    trained['face_ratio_mean'] < surr_stats(s_face)['p05']
                ),
                id_drop_confirmed   = bool(
                    np.isfinite(trained['boundary_id']) and
                    np.isfinite(trained['interior_id']) and
                    trained['boundary_id'] < trained['interior_id']
                ),
            ))

        all_results[step] = entry

    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_path}")

    # Summary table
    print("\n" + "=" * 84)
    print(f"{'step':>12}  {'mutual':>8}  {'single':>8}  {'face_r':>8}  {'bnd_id':>8}  {'int_id':>8}")
    print("-" * 84)
    for step in STEPS_ALL:
        if step not in all_results:
            continue
        t = all_results[step]['trained']
        print(f"{step:>12}  {t['mutual_align_mean']:>8.3f}  {t['single_align_mean']:>8.3f}"
              f"  {t['face_ratio_mean']:>8.3f}  {t['boundary_id']:>8.2f}  {t['interior_id']:>8.2f}")

    print("\nSURROGATE NULL VERDICTS")
    for step in STEPS_SURR:
        if step not in all_results or 'z_mutual' not in all_results[step]:
            continue
        r = all_results[step]
        print(f"  {step}: z_mutual={r['z_mutual']:+.2f}"
              f"  z_face={r['z_face']:+.2f}"
              f"  z_bnd_id={r['z_bnd_id']:+.2f}"
              f"  mutual_p95={r['mutual_exceeds_p95']}"
              f"  face_p05={r['face_below_surr_p05']}"
              f"  id_drop={r['id_drop_confirmed']}")


if __name__ == "__main__":
    main()
