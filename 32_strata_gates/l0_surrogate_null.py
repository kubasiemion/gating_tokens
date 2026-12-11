#!/usr/bin/env python3
"""
l0_surrogate_null.py — Surrogate null for L0 crease geometry.

Opus critique: PD0 was a strawman. Global anisotropy in trained embedding tables
is well-documented (representation degeneration). K-means + PCA on an anisotropic
cloud mechanically produces low isotropy and positive bnd_align without any special
crease structure. The real null is: does the trained table exceed a Gaussian surrogate
with the same global covariance?

Method:
  For each target checkpoint (step4000, step143000):
  1. Load trained embedding table E (vocab_size × d_model)
  2. Compute global PCA of E → principal directions + eigenvalues
  3. Generate N_SURR surrogate tables by sampling from N(0, global_cov):
     same shape, same global covariance, no additional structure
  4. K-means cluster each (trained + surrogate) with same k=20
  5. Compute isotropy, gap, bnd_align for each
  6. Compare: trained metrics vs surrogate distribution

If trained bnd_align > surrogate 95th percentile → signal beyond global anisotropy.
If trained bnd_align ≤ surrogate median → global anisotropy explains everything.

Output: results/l0_surrogate_null.json
"""
import json, warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from transformers import GPTNeoXForCausalLM

warnings.filterwarnings("ignore")

CKPT_DIR   = Path(__file__).parent / "checkpoints" / "pythia-70m"
RESULTS    = Path(__file__).parent / "results"
STEPS      = ["step4000", "step143000"]
N_SURR     = 20      # surrogate draws per checkpoint
N_CLUSTERS = 20
MIN_STRATUM = 200
N_RUNS     = 3


def load_embedding(ckpt_path):
    m = GPTNeoXForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=torch.float32)
    emb = m.gpt_neox.embed_in.weight.detach().float().numpy()
    del m
    return emb


def cluster_metrics(emb, seed=42):
    """K-means cluster emb, compute per-stratum isotropy/gap/bnd_align, return means."""
    km = KMeans(n_clusters=N_CLUSTERS, n_init=N_RUNS, random_state=seed)
    labels = km.fit_predict(emb)
    centroids = km.cluster_centers_

    gaps, isotropies, bnd_aligns = [], [], []

    for k in range(N_CLUSTERS):
        vecs = emb[labels == k]
        if vecs.shape[0] < MIN_STRATUM:
            continue
        n_comp = min(32, vecs.shape[0] - 1, vecs.shape[1])
        if n_comp < 2:
            continue

        pca = PCA(n_components=n_comp)
        pca.fit(vecs)
        ev = pca.explained_variance_

        gap      = float(ev[0] / ev[1]) if ev[1] > 1e-12 else float('inf')
        isotropy = float(ev[-1] / ev[0]) if ev[0] > 1e-12 else 1.0

        leading = pca.components_[0]
        # boundary direction: toward nearest other centroid
        dists = [np.linalg.norm(centroids[k] - centroids[j])
                 for j in range(N_CLUSTERS) if j != k]
        nearest_j = int(np.argmin(dists))
        if nearest_j >= k:
            nearest_j += 1
        bdir = centroids[nearest_j] - centroids[k]
        bnorm = np.linalg.norm(bdir)
        bnd_align = float(abs(np.dot(leading, bdir / bnorm))) if bnorm > 1e-12 else 0.0

        gaps.append(gap)
        isotropies.append(isotropy)
        bnd_aligns.append(bnd_align)

    return dict(
        gap      = float(np.mean(gaps)),
        isotropy = float(np.mean(isotropies)),
        bnd_align= float(np.mean(bnd_aligns)),
        n_strata = len(gaps),
    )


def make_surrogate(emb, rng):
    """
    Sample a surrogate matrix with the same global covariance as emb.
    Uses global PCA: project, sample scaled Gaussian, rotate back.
    """
    n, d = emb.shape
    # global PCA
    pca = PCA(n_components=min(d, n - 1))
    pca.fit(emb)
    std = np.sqrt(pca.explained_variance_)          # shape (n_comp,)
    # sample in PC space
    z = rng.standard_normal((n, len(std))) * std[None, :]
    # rotate back to original space
    surrogate = z @ pca.components_ + pca.mean_[None, :]
    return surrogate.astype(np.float32)


def main():
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "l0_surrogate_null.json"
    rng = np.random.default_rng(0)
    results = {}

    for step in STEPS:
        ckpt_path = CKPT_DIR / step
        if not ckpt_path.exists():
            print(f"[{step}] missing, skip")
            continue

        print(f"\n── {step} ──────────────────────────────────────", flush=True)
        emb = load_embedding(ckpt_path)
        print(f"  Embedding shape: {emb.shape}")

        # Trained metrics
        print("  Computing trained metrics...", flush=True)
        trained = cluster_metrics(emb)
        print(f"  Trained:  gap={trained['gap']:.3f}  isotropy={trained['isotropy']:.4f}"
              f"  bnd_align={trained['bnd_align']:.3f}")

        # Surrogate metrics
        print(f"  Computing {N_SURR} surrogates...", flush=True)
        surr_gaps, surr_isos, surr_bnd = [], [], []
        for i in range(N_SURR):
            surr = make_surrogate(emb, rng)
            m = cluster_metrics(surr, seed=i)
            surr_gaps.append(m['gap'])
            surr_isos.append(m['isotropy'])
            surr_bnd.append(m['bnd_align'])
            if (i + 1) % 5 == 0:
                print(f"    {i+1}/{N_SURR} done", flush=True)

        # Statistics
        def stats(vals):
            return dict(mean=float(np.mean(vals)), sd=float(np.std(vals)),
                        p05=float(np.percentile(vals, 5)),
                        p50=float(np.percentile(vals, 50)),
                        p95=float(np.percentile(vals, 95)))

        surr_stats = dict(gap=stats(surr_gaps), isotropy=stats(surr_isos),
                          bnd_align=stats(surr_bnd))

        # Z-scores vs surrogate
        def zscore(val, vals):
            s = np.std(vals)
            return float((val - np.mean(vals)) / s) if s > 1e-12 else float('nan')

        z_gap      = zscore(trained['gap'],       surr_gaps)
        z_iso      = zscore(trained['isotropy'],  surr_isos)
        z_bnd      = zscore(trained['bnd_align'], surr_bnd)
        p95_bnd    = float(np.percentile(surr_bnd, 95))
        exceeds_p95 = trained['bnd_align'] > p95_bnd

        print(f"\n  Surrogate bnd_align: mean={np.mean(surr_bnd):.3f}"
              f"  p95={p95_bnd:.3f}")
        print(f"  Trained   bnd_align: {trained['bnd_align']:.3f}"
              f"  z={z_bnd:+.2f}  exceeds_p95={exceeds_p95}")
        print(f"  Surrogate isotropy:  mean={np.mean(surr_isos):.4f}")
        print(f"  Trained   isotropy:  {trained['isotropy']:.4f}  z={z_iso:+.2f}")
        print(f"  Surrogate gap:       mean={np.mean(surr_gaps):.3f}")
        print(f"  Trained   gap:       {trained['gap']:.3f}  z={z_gap:+.2f}")

        results[step] = dict(trained=trained, surrogate=surr_stats,
                             z_gap=z_gap, z_iso=z_iso, z_bnd=z_bnd,
                             bnd_exceeds_p95=exceeds_p95)

    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")

    # Verdict
    print("\n" + "="*60)
    print("VERDICT")
    print("="*60)
    for step, r in results.items():
        verdict = "SIGNAL" if r['bnd_exceeds_p95'] else "NULL"
        print(f"  {step}: bnd_align z={r['z_bnd']:+.2f}  [{verdict}]"
              f"  isotropy z={r['z_iso']:+.2f}  gap z={r['z_gap']:+.2f}")


if __name__ == "__main__":
    main()
