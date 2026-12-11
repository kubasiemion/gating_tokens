#!/usr/bin/env python3
"""
kill_test_qk_l0.py — Do Q/K low-rank directions at step143000 align with
L0 embedding leading directions at step4000?

The retro-adaptive claim: L0 and Q/K were both shaped by the same top-down
gradient after step64. If true, their dominant geometric directions should
align above chance in the shared d_model=512 space.

Opus warning: two direction-sets in a shared anisotropic space show baseline
alignment for free. Surrogate null (Gaussian with same global covariance as
L0) corrects for this.

Measurements:
  Layers 3, 4, 5; matrices Q and K.
  For Q/K: top-K_DIRS right singular vectors of the weight matrix
           (directions in input/hidden-state space Q/K is most sensitive to).
  For L0:  top-K_DIRS global PCA eigenvectors of the embedding table.
  Alignment: mean cosine of principal angles between the two K-dim subspaces.

Also sweeps Q/K steps (step0, step4000, step143000) to show whether alignment
develops with training (control vs kill-test).

Surrogate null run for each Q/K step.

Output: results/kill_test_qk_l0.json
"""
import json, warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from transformers import GPTNeoXForCausalLM

warnings.filterwarnings("ignore")

CKPT_DIR   = Path(__file__).parent / "checkpoints" / "pythia-70m"
RESULTS    = Path(__file__).parent / "results"

STEP_L0    = "step4000"          # switchboard is built by here
STEPS_QK   = ["step0", "step4000", "step143000"]  # step0 = control
LAYERS     = [3, 4, 5]           # crystallized layers
K_DIRS     = 50                  # directions per subspace
N_SURR     = 20
D_MODEL    = 512


def load_embedding(ckpt_path):
    m = GPTNeoXForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=torch.float32)
    emb = m.gpt_neox.embed_in.weight.detach().float().numpy()
    del m
    return emb


def load_qk_weights(ckpt_path, layers):
    """Return dict layer -> {Q: (512,512), K: (512,512)}."""
    m = GPTNeoXForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=torch.float32)
    out = {}
    for layer in layers:
        qkv = m.gpt_neox.layers[layer].attention.query_key_value.weight
        qkv = qkv.detach().float().numpy()   # (3*512, 512)
        out[layer] = dict(Q=qkv[:D_MODEL, :], K=qkv[D_MODEL:2*D_MODEL, :])
    del m
    return out


def top_right_singular(W, k):
    """Top-k right singular vectors of W as columns of a (d, k) matrix."""
    _, _, Vh = np.linalg.svd(W, full_matrices=False)
    return Vh[:k, :].T   # (d, k)


def top_pca_dirs(X, k):
    """Top-k PCA eigenvectors of X as columns of a (d, k) matrix."""
    pca = PCA(n_components=k)
    pca.fit(X)
    return pca.components_.T   # (d, k)


def subspace_alignment(A, B):
    """
    Mean cosine of principal angles between column-spaces of A and B.
    A, B: (d, k) — not required to be orthonormal.
    Returns scalar in [0, 1]: 1 = identical subspaces, 0 = orthogonal.
    """
    Aq, _ = np.linalg.qr(A)
    Bq, _ = np.linalg.qr(B)
    M     = Aq.T @ Bq             # (k, k)
    svals = np.linalg.svd(M, compute_uv=False)
    return float(np.mean(np.clip(svals, 0, 1)))


def make_surrogate(emb, rng):
    n, d = emb.shape
    pca  = PCA(n_components=min(d, n - 1))
    pca.fit(emb)
    std  = np.sqrt(pca.explained_variance_)
    z    = rng.standard_normal((n, len(std))) * std[None, :]
    return (z @ pca.components_ + pca.mean_[None, :]).astype(np.float32)


def stats(vals):
    v = [x for x in vals if np.isfinite(x)]
    if not v:
        return dict(mean=float('nan'), sd=float('nan'), p95=float('nan'))
    return dict(mean=float(np.mean(v)), sd=float(np.std(v)),
                p95=float(np.percentile(v, 95)))


def zscore(val, vals):
    v = [x for x in vals if np.isfinite(x)]
    s = np.std(v)
    return float((val - np.mean(v)) / s) if s > 1e-12 else float('nan')


def main():
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "kill_test_qk_l0.json"
    rng = np.random.default_rng(0)

    # --- L0 embedding at STEP_L0 ---
    print(f"Loading L0 embedding ({STEP_L0})...", flush=True)
    emb    = load_embedding(CKPT_DIR / STEP_L0)
    l0_dirs = top_pca_dirs(emb, K_DIRS)
    print(f"  shape={emb.shape}  l0_dirs={l0_dirs.shape}")

    # --- Surrogate null: 20 Gaussian draws from L0 global covariance ---
    print(f"\nGenerating {N_SURR} L0 surrogates...", flush=True)
    surr_l0_dirs = []
    for i in range(N_SURR):
        surr = make_surrogate(emb, rng)
        surr_l0_dirs.append(top_pca_dirs(surr, K_DIRS))
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{N_SURR}", flush=True)

    all_results = {}

    # --- Sweep Q/K steps ---
    for step_qk in STEPS_QK:
        print(f"\n── Q/K from {step_qk} ──────────────────────────", flush=True)
        qk_weights = load_qk_weights(CKPT_DIR / step_qk, LAYERS)

        step_results = {}
        for layer in LAYERS:
            for mat in ['Q', 'K']:
                key = f"L{layer}_{mat}"
                W   = qk_weights[layer][mat]
                qk  = top_right_singular(W, K_DIRS)

                # trained alignment
                trained_align = subspace_alignment(qk, l0_dirs)

                # surrogate alignments
                surr_aligns = [subspace_alignment(qk, sd) for sd in surr_l0_dirs]
                st = stats(surr_aligns)
                z  = zscore(trained_align, surr_aligns)
                exceeds = trained_align > st['p95']

                step_results[key] = dict(
                    trained      = trained_align,
                    surr_mean    = st['mean'],
                    surr_p95     = st['p95'],
                    surr_sd      = st['sd'],
                    z            = z,
                    exceeds_p95  = exceeds,
                )
                verdict = "SIGNAL" if exceeds else "NULL"
                print(f"  {key}: trained={trained_align:.4f}"
                      f"  surr_mean={st['mean']:.4f}  surr_p95={st['p95']:.4f}"
                      f"  z={z:+.2f}  [{verdict}]")

        all_results[step_qk] = step_results

    # --- Summary table ---
    print("\n" + "=" * 72)
    print(f"{'':>12}", end="")
    for step_qk in STEPS_QK:
        print(f"  {step_qk:>14}", end="")
    print()
    print(f"{'(z vs surr)':>12}", end="")
    for _ in STEPS_QK:
        print(f"  {'z':>14}", end="")
    print()
    print("-" * 72)
    for layer in LAYERS:
        for mat in ['Q', 'K']:
            key = f"L{layer}_{mat}"
            print(f"{key:>12}", end="")
            for step_qk in STEPS_QK:
                z = all_results[step_qk][key]['z']
                print(f"  {z:>+14.2f}", end="")
            print()

    with open(out_path, 'w') as f:
        json.dump(dict(step_l0=STEP_L0, k_dirs=K_DIRS, results=all_results), f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
