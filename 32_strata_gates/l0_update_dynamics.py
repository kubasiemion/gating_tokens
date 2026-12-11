#!/usr/bin/env python3
"""
l0_update_dynamics.py — Rails vs scars: do Phase 3 updates flow along
the Phase 2 crease directions, or do they ignore them?

Sub-G: two measurements using step4000 crease directions as reference.

R5 — Crease persistence (geometric):
  Use step4000 K-means labels as fixed token groups across all checkpoints.
  At each step t, recompute per-stratum PCA on current embedding values.
  cos(leading_k_t, leading_k_4000) tracks how much crease directions rotate.

R4 — Update-flow projection (gradient):
  For each consecutive checkpoint pair, compute ΔE = E_b - E_a.
  For tokens in each step4000 stratum:
    frac_parallel = |dot(ΔE_i, leading_k_4000)| / ||ΔE_i||
  Random baseline in 512D: E[|cos θ|] = sqrt(2/π)/sqrt(512) ≈ 0.035.
  Above baseline = rails (gradient flowing along crease), at baseline = scars.

Pre-registered predictions PG1-PG4 in subG_update_dynamics/README.md.

Output: subG_update_dynamics/results/l0_update_dynamics.json
"""
import json, warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from transformers import GPTNeoXForCausalLM

warnings.filterwarnings("ignore")

CKPT_DIR    = Path(__file__).parent / "checkpoints" / "pythia-70m"
RESULTS     = Path(__file__).parent / "subG_update_dynamics" / "results"

STEPS = ["step0", "step64", "step256", "step1000", "step4000",
         "step16000", "step32000", "step64000", "step100000", "step143000"]

STEP_REF    = "step4000"   # reference step for crease directions and cluster labels
N_CLUSTERS  = 20
MIN_STRATUM = 200
N_RUNS      = 3
N_PCA       = 32

RANDOM_BASELINE = float(np.sqrt(2 / np.pi) / np.sqrt(512))  # ≈ 0.035


def load_embedding(ckpt_path):
    m = GPTNeoXForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=torch.float32)
    emb = m.gpt_neox.embed_in.weight.detach().float().numpy()
    del m
    return emb


def leading_eigvec(vecs, n_pca=N_PCA):
    n_comp = min(n_pca, len(vecs) - 1, vecs.shape[1])
    if n_comp < 1:
        return None
    pca = PCA(n_components=n_comp)
    pca.fit(vecs)
    return pca.components_[0]


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / "l0_update_dynamics.json"

    # --- Load all embeddings ---
    print("Loading embeddings...", flush=True)
    embeddings = {}
    for step in STEPS:
        ckpt = CKPT_DIR / step
        if not ckpt.exists():
            print(f"  [{step}] missing, skip")
            continue
        embeddings[step] = load_embedding(ckpt)
        print(f"  [{step}] loaded {embeddings[step].shape}", flush=True)

    available = [s for s in STEPS if s in embeddings]

    # --- Reference: cluster + crease directions at STEP_REF ---
    print(f"\nClustering at {STEP_REF}...", flush=True)
    emb_ref = embeddings[STEP_REF]
    km      = KMeans(n_clusters=N_CLUSTERS, n_init=N_RUNS, random_state=42)
    labels  = km.fit_predict(emb_ref)

    ref_dirs = {}
    for k in range(N_CLUSTERS):
        vecs = emb_ref[labels == k]
        if len(vecs) < MIN_STRATUM:
            continue
        v = leading_eigvec(vecs)
        if v is not None:
            ref_dirs[k] = v

    valid_strata = list(ref_dirs.keys())
    print(f"  Valid strata: {len(valid_strata)}", flush=True)

    # ================================================================
    # R5 — Crease persistence
    # ================================================================
    print("\n── R5: Crease persistence ──────────────────────────────", flush=True)
    persistence = {}

    for step in available:
        emb_t  = embeddings[step]
        cosines = []
        for k in valid_strata:
            vecs_t = emb_t[labels == k]
            v_t = leading_eigvec(vecs_t)
            if v_t is None:
                continue
            cos = float(abs(np.dot(v_t, ref_dirs[k])))
            cosines.append(cos)

        mean_cos = float(np.mean(cosines))
        persistence[step] = dict(mean_cos=mean_cos, n_strata=len(cosines))
        print(f"  {step:>12}  cos={mean_cos:.4f}  (n={len(cosines)})", flush=True)

    # ================================================================
    # R4 — Update-flow projection (rails vs scars)
    # ================================================================
    print("\n── R4: Update-flow projection ──────────────────────────", flush=True)
    rails = {}

    for i in range(len(available) - 1):
        step_a = available[i]
        step_b = available[i + 1]
        emb_a  = embeddings[step_a]
        emb_b  = embeddings[step_b]

        fracs = []
        for k in valid_strata:
            mask   = labels == k
            delta  = emb_b[mask] - emb_a[mask]          # (n_k, 512)
            norms  = np.linalg.norm(delta, axis=1)       # (n_k,)
            moving = norms > 1e-10
            if moving.sum() < 5:
                continue

            dots  = np.abs(delta[moving] @ ref_dirs[k])  # |cos| × norm
            frac  = dots / norms[moving]                  # |cos(angle)|
            fracs.append(float(np.mean(frac)))

        pair_key = f"{step_a}->{step_b}"
        mean_frac = float(np.mean(fracs)) if fracs else float('nan')
        excess    = mean_frac - RANDOM_BASELINE
        rails[pair_key] = dict(
            mean_frac_parallel = mean_frac,
            excess_over_random = excess,
            random_baseline    = RANDOM_BASELINE,
            n_strata           = len(fracs),
            step_a             = step_a,
            step_b             = step_b,
        )
        verdict = "RAILS" if mean_frac > RANDOM_BASELINE * 2 else "scars"
        print(f"  {pair_key:>28}  frac={mean_frac:.4f}"
              f"  excess={excess:+.4f}  [{verdict}]", flush=True)

    # ================================================================
    # Summary tables
    # ================================================================
    print("\n" + "=" * 60)
    print("R5 — CREASE PERSISTENCE (cos with step4000 directions)")
    print("-" * 60)
    for step in available:
        if step in persistence:
            p = persistence[step]
            bar = "█" * int(p['mean_cos'] * 40)
            print(f"  {step:>12}  {p['mean_cos']:.4f}  {bar}")

    print("\nR4 — UPDATE-FLOW PROJECTION")
    print(f"  random baseline = {RANDOM_BASELINE:.4f}")
    print("-" * 60)
    for pair_key, r in rails.items():
        excess = r['excess_over_random']
        verdict = "RAILS" if r['mean_frac_parallel'] > RANDOM_BASELINE * 2 else "scars"
        print(f"  {pair_key:>28}  {r['mean_frac_parallel']:.4f}"
              f"  ({excess:+.4f} vs baseline)  [{verdict}]")

    # Save
    results = dict(
        step_ref       = STEP_REF,
        random_baseline= RANDOM_BASELINE,
        persistence    = persistence,
        rails          = rails,
    )
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
