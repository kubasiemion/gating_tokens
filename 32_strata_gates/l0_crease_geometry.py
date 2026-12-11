#!/usr/bin/env python3
"""
l0_crease_geometry.py — Oriented sheet analysis of L0 embedding geometry.

Hypothesis: within-stratum embedding vectors at L0 are anisotropic — they have
preferred directions (crease lines) pointing toward stratum boundaries. If true,
the embedding table pre-scores fold directions for the upper layers.

Clean falsification: flat eigenvalue spectrum within strata (isotropic), no
stable leading direction, eigenvalue gap ≈ 1 throughout training.

Method:
1. Load embedding table at each checkpoint (no forward passes needed)
2. Cluster into strata via k-means on the full embedding matrix
3. Within each stratum: PCA → eigenvalue spectrum, leading direction, gap ratio
4. Track crease sharpness (eigenvalue gap) across training steps
5. Check whether leading eigenvectors point toward stratum boundaries (centroid direction)

Output: results/l0_crease_geometry.json
"""
import json, warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from transformers import GPTNeoXForCausalLM

warnings.filterwarnings("ignore")

CKPT_DIR = Path(__file__).parent / "checkpoints" / "pythia-70m"
RESULTS   = Path(__file__).parent / "results"

# Checkpoints to sweep — use the same 13 as Sub-B
STEPS = ["step0", "step64", "step256", "step1000", "step4000",
         "step16000", "step32000", "step64000", "step100000", "step143000"]

N_CLUSTERS   = 20    # number of strata (k-means k)
N_COMPONENTS = 32    # PCA components per stratum
MIN_STRATUM  = 200   # minimum tokens in a stratum to analyse
N_RUNS       = 3     # k-means restarts


def load_embedding(ckpt_path):
    m = GPTNeoXForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=torch.float32)
    emb = m.gpt_neox.embed_in.weight.detach().float().numpy()
    del m
    return emb  # shape (vocab_size, d_model)


def stratum_geometry(vecs):
    """
    Given a matrix of embedding vectors in one stratum, compute:
    - eigenvalue spectrum (first N_COMPONENTS values)
    - eigenvalue gap: lambda_1 / lambda_2
    - alignment: cosine of leading eigenvector with centroid direction
      (centroid direction = mean vector of the stratum, normalised)
    """
    n, d = vecs.shape
    n_comp = min(N_COMPONENTS, n - 1, d)
    if n_comp < 2:
        return None

    pca = PCA(n_components=n_comp)
    pca.fit(vecs)

    ev   = pca.explained_variance_          # eigenvalues (variance)
    evr  = pca.explained_variance_ratio_    # normalised
    gap  = float(ev[0] / ev[1]) if ev[1] > 1e-12 else float('inf')

    # leading eigenvector
    leading = pca.components_[0]            # shape (d,)

    # centroid direction (intra-stratum mean, normalised)
    centroid = vecs.mean(axis=0)
    cnorm    = np.linalg.norm(centroid)
    if cnorm > 1e-12:
        centroid_dir = centroid / cnorm
        alignment    = float(abs(np.dot(leading, centroid_dir)))
    else:
        alignment = float('nan')

    return dict(
        n_tokens     = n,
        eigenvalues  = ev[:8].tolist(),
        evr_top8     = evr[:8].tolist(),
        gap          = gap,
        alignment    = alignment,              # cos(leading, centroid)
        ev1_frac     = float(evr[0]),          # fraction of variance in PC1
        ev2_frac     = float(evr[1]),
        isotropy     = float(ev[-1] / ev[0])   # min/max ratio: 1=isotropic, 0=needlelike
    )


def inter_stratum_alignment(embeddings, labels, centroids, n_clusters):
    """
    For each stratum, compute alignment of its leading PCA direction
    with the direction toward its nearest OTHER stratum centroid.
    High alignment = crease points toward neighbor stratum = fold-facilitating geometry.
    """
    results = []
    for k in range(n_clusters):
        mask = labels == k
        vecs = embeddings[mask]
        if vecs.shape[0] < MIN_STRATUM:
            continue

        n_comp = min(N_COMPONENTS, vecs.shape[0] - 1, vecs.shape[1])
        if n_comp < 2:
            continue

        pca = PCA(n_components=n_comp)
        pca.fit(vecs)
        leading = pca.components_[0]

        # direction to nearest other centroid
        centroid_k = centroids[k]
        dists = [np.linalg.norm(centroid_k - centroids[j]) for j in range(n_clusters) if j != k]
        nearest_j = np.argmin(dists)
        if nearest_j >= k:
            nearest_j += 1
        boundary_dir = centroids[nearest_j] - centroid_k
        bnorm = np.linalg.norm(boundary_dir)
        if bnorm < 1e-12:
            continue
        boundary_dir /= bnorm

        boundary_alignment = float(abs(np.dot(leading, boundary_dir)))
        results.append(dict(
            stratum=k,
            n=int(vecs.shape[0]),
            gap=float(pca.explained_variance_[0] / pca.explained_variance_[1]),
            boundary_alignment=boundary_alignment,
        ))
    return results


def main():
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "l0_crease_geometry.json"

    all_results = {}

    for step in STEPS:
        ckpt_path = CKPT_DIR / step
        if not ckpt_path.exists():
            print(f"[{step}] missing, skip")
            continue

        print(f"\n── {step} ──────────────────────────────────────", flush=True)
        emb = load_embedding(ckpt_path)
        print(f"  Embedding: {emb.shape}, norm mean={np.linalg.norm(emb, axis=1).mean():.3f}")

        # Global PCA — how much variance does PC1 capture across the full matrix?
        global_pca = PCA(n_components=min(32, emb.shape[1]))
        global_pca.fit(emb)
        global_ev  = global_pca.explained_variance_
        global_gap = float(global_ev[0] / global_ev[1])
        global_ev1_frac = float(global_pca.explained_variance_ratio_[0])
        print(f"  Global gap={global_gap:.3f}  PC1_frac={global_ev1_frac:.3f}")

        # K-means clustering into strata
        print(f"  K-means k={N_CLUSTERS}...", flush=True)
        km = KMeans(n_clusters=N_CLUSTERS, n_init=N_RUNS, random_state=42)
        labels = km.fit_predict(emb)
        centroids = km.cluster_centers_   # shape (k, d)

        sizes = [int((labels == k).sum()) for k in range(N_CLUSTERS)]
        print(f"  Stratum sizes: min={min(sizes)}  max={max(sizes)}  mean={np.mean(sizes):.0f}")

        # Per-stratum geometry
        stratum_results = []
        for k in range(N_CLUSTERS):
            mask = labels == k
            vecs = emb[mask]
            if vecs.shape[0] < MIN_STRATUM:
                continue
            g = stratum_geometry(vecs)
            if g:
                g['stratum'] = k
                stratum_results.append(g)

        gaps       = [r['gap'] for r in stratum_results]
        alignments = [r['alignment'] for r in stratum_results]
        isotropies = [r['isotropy'] for r in stratum_results]
        ev1_fracs  = [r['ev1_frac'] for r in stratum_results]

        print(f"  Strata analysed: {len(stratum_results)}")
        print(f"  Gap:      mean={np.mean(gaps):.3f}  median={np.median(gaps):.3f}  max={np.max(gaps):.3f}")
        print(f"  Isotropy: mean={np.mean(isotropies):.4f}  (1=sphere, 0=needle)")
        print(f"  PC1 frac: mean={np.mean(ev1_fracs):.3f}")
        print(f"  Centroid alignment: mean={np.mean(alignments):.3f}")

        # Inter-stratum boundary alignment
        inter = inter_stratum_alignment(emb, labels, centroids, N_CLUSTERS)
        boundary_aligns = [r['boundary_alignment'] for r in inter]
        print(f"  Boundary alignment: mean={np.mean(boundary_aligns):.3f}  "
              f"(leading eigvec vs direction to nearest stratum)")

        all_results[step] = dict(
            global_gap      = global_gap,
            global_ev1_frac = global_ev1_frac,
            global_ev       = global_ev[:8].tolist(),
            n_strata        = len(stratum_results),
            gap_mean        = float(np.mean(gaps)),
            gap_median      = float(np.median(gaps)),
            gap_max         = float(np.max(gaps)),
            isotropy_mean   = float(np.mean(isotropies)),
            ev1_frac_mean   = float(np.mean(ev1_fracs)),
            centroid_align_mean    = float(np.mean(alignments)),
            boundary_align_mean    = float(np.mean(boundary_aligns)),
            boundary_align_median  = float(np.median(boundary_aligns)),
            stratum_details = stratum_results,
            inter_stratum   = inter,
        )

    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_path}")

    # Summary table
    print("\n" + "="*72)
    print(f"{'step':>12}  {'glob_gap':>8}  {'str_gap':>8}  {'isotropy':>8}  {'bnd_align':>9}")
    print("-"*72)
    for step in STEPS:
        if step not in all_results:
            continue
        r = all_results[step]
        print(f"{step:>12}  {r['global_gap']:>8.3f}  {r['gap_mean']:>8.3f}  "
              f"{r['isotropy_mean']:>8.4f}  {r['boundary_align_mean']:>9.3f}")


if __name__ == "__main__":
    main()
