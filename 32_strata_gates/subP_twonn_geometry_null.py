#!/usr/bin/env python3
"""
subP_twonn_geometry_null.py — Synthetic geometry null for TwoNN intrinsic dimension.

Question: Does TwoNN correctly estimate intrinsic dimension across different geometric
configurations — particularly k-branch stars (junctions of 1D rays)?

Fable's critique: "a star of k one-dimensional branches reads as dimension ≈ 1 with
multiplicity, not dimension k." But this is the LB-MLE argument. TwoNN operates on
distance *ratios* (r2/r1), not volume scaling, and may behave differently at junction
points where neighbors arrive from multiple directions at similar distances (r2/r1 → 1).

This script tests TwoNN on synthetic point clouds of known geometry to calibrate what
the estimator actually reports, then re-runs Sub-L's pipeline on the actual Q3/Q1
embedding vectors so we know exactly which number is real.

Geometries tested (all embedded in 512D):
  1. 1D line                     true d=1
  2. 2D plane (disk)             true d=2
  3. 3D sphere surface           true d=3
  4. 10D ball (uniform)          true d=10
  5. k-branch star, thin         true d=1 on branches, singularity at junction
  6. k-branch star, thick (2D)   true d=2 on branches, singularity at junction
  7. k-branch star, 512D ambient (branches in random orthogonal directions)
  8. k Gaussian clusters         locally d≈128 (each cluster)
  9. Random 512D (ambient full)  true d=512 (estimator saturation test)

For k-branch stars: report global TwoNN LID *and* separate estimates for
  junction points (‖x‖ < 0.15) vs branch points (‖x‖ ≥ 0.15).

Then: reload Pythia-70M embedding matrix, compute TwoNN on Q3 vs Q1 embedding
vectors directly (k=3, same as Sub-N pipeline). This is the audit of Sub-L.
"""

import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.neighbors import NearestNeighbors
import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM

ROOT     = Path(__file__).parent
GEO_FILE = ROOT / "results" / "token_geography_step143000.json"
CKPT_DIR = ROOT / "checkpoints" / "pythia-70m" / "step143000"
OUT_DIR  = ROOT / "subP_twonn_geometry_null" / "results"

N        = 2000    # points per geometry
D_EMBED  = 512     # ambient dimension
K_STAR   = 6      # branches per star
RNG      = np.random.default_rng(42)


# ── TwoNN (identical to Sub-N/Sub-O pipeline) ─────────────────────────────────

def twonn(X: np.ndarray, k_nn: int = 3) -> dict:
    """
    TwoNN estimator on point cloud X (n, d).
    Returns global LID and per-point mu values.
    k_nn = number of neighbors (we use indices 1 and 2 for r1, r2).
    """
    n = len(X)
    if n < k_nn + 1:
        return {'lid': float('nan'), 'mu': np.array([]), 'n': n}
    nn              = NearestNeighbors(n_neighbors=k_nn, algorithm='auto').fit(X)
    dists, _        = nn.kneighbors(X)
    # dists[:, 0] = 0 (self), dists[:, 1] = r1, dists[:, 2] = r2
    r1              = dists[:, 1]
    r2              = dists[:, 2]
    mu              = r2 / (r1 + 1e-12)
    valid           = mu > 1.0
    mu_valid        = mu[valid]
    lid             = float(len(mu_valid) / np.sum(np.log(mu_valid))) if len(mu_valid) >= 5 else float('nan')
    return {'lid': lid, 'mu': mu, 'n': n, 'n_valid': int(valid.sum())}


def twonn_subset(X, mask, k_nn=3):
    """TwoNN on X but only reporting statistics for points where mask is True.
    Fits kNN on full X, then computes mu only for masked points."""
    if mask.sum() < 5:
        return float('nan')
    nn = NearestNeighbors(n_neighbors=k_nn, algorithm='auto').fit(X)
    dists, _ = nn.kneighbors(X[mask])
    r1 = dists[:, 1]; r2 = dists[:, 2]
    mu = r2 / (r1 + 1e-12)
    mu = mu[mu > 1.0]
    if len(mu) < 5:
        return float('nan')
    return float(len(mu) / np.sum(np.log(mu)))


# ── Point cloud generators ────────────────────────────────────────────────────

def random_orthonormal(k, d, rng):
    """k orthonormal vectors in R^d."""
    A = rng.standard_normal((d, k))
    Q, _ = np.linalg.qr(A)
    return Q[:, :k].T   # (k, d)


def gen_line(n, d=D_EMBED, rng=RNG):
    X = np.zeros((n, d))
    X[:, 0] = rng.uniform(0, 1, n)
    return X


def gen_plane(n, d=D_EMBED, rng=RNG):
    X = np.zeros((n, d))
    r     = np.sqrt(rng.uniform(0, 1, n))
    theta = rng.uniform(0, 2 * np.pi, n)
    X[:, 0] = r * np.cos(theta)
    X[:, 1] = r * np.sin(theta)
    return X


def gen_sphere(n, d_true, d=D_EMBED, rng=RNG):
    dirs  = random_orthonormal(d_true + 1, d, rng)      # (d_true+1, D)
    local = rng.standard_normal((n, d_true + 1))
    local /= np.linalg.norm(local, axis=1, keepdims=True)
    return local @ dirs


def gen_ball(n, d_true, d=D_EMBED, rng=RNG):
    dirs  = random_orthonormal(d_true, d, rng)
    local = rng.standard_normal((n, d_true))
    local /= (np.linalg.norm(local, axis=1, keepdims=True) + 1e-12)
    r = rng.uniform(0, 1, n) ** (1 / d_true)
    local = (local.T * r).T
    return local @ dirs


def gen_star(n, k, thick=False, d=D_EMBED, rng=RNG):
    """
    k-branch star.  thin: 1D rays.  thick: 2D ribbons (width 0.1).
    Branches point in random orthogonal directions in D-dim space.
    """
    n_per = n // k
    dirs  = random_orthonormal(k if not thick else k * 2, d, rng)  # branch axes
    X     = np.zeros((n, d))
    for b in range(k):
        sl  = slice(b * n_per, (b + 1) * n_per)
        t   = rng.uniform(0.01, 1.0, n_per)      # distance along branch
        X[sl] = np.outer(t, dirs[b])
        if thick:
            w = rng.uniform(-0.08, 0.08, n_per)  # width
            X[sl] += np.outer(w, dirs[k + b])
    # add a cluster of junction points near origin
    n_filled = k * n_per
    n_junc   = n - n_filled
    if n_junc > 0:
        noise = rng.standard_normal((n_junc, d)) * 0.01
        X[n_filled:] = noise
    return X


def gen_star_512d(n, k, d=D_EMBED, rng=RNG):
    """k-branch star where branches point in fully orthogonal 512D directions."""
    return gen_star(n, k, thick=False, d=d, rng=rng)


def gen_clusters(n, k, d_local=50, d=D_EMBED, rng=RNG):
    """k Gaussian clusters, each spread over a d_local-dim subspace."""
    n_per = n // k
    X     = np.zeros((n, d))
    for b in range(k):
        sl     = slice(b * n_per, (b + 1) * n_per)
        # random subspace of dimension d_local
        basis  = random_orthonormal(d_local, d, rng)          # (d_local, d)
        local  = rng.standard_normal((n_per, d_local)) * 0.15  # tight spread
        centre = rng.standard_normal(d) * 3.0
        centre /= np.linalg.norm(centre)
        X[sl]  = local @ basis + centre
    return X


def gen_random_hd(n, d=D_EMBED, rng=RNG):
    return rng.standard_normal((n, d))


# ── Synthetic test suite ──────────────────────────────────────────────────────

def run_synthetic():
    print("=" * 72)
    print("Synthetic geometry null — TwoNN calibration")
    print("=" * 72)
    print(f"  n={N}  ambient_dim={D_EMBED}  k_branches={K_STAR}  TwoNN k=3")
    print()

    configs = [
        ("1D line",                      1,      gen_line(N)),
        ("2D disk",                      2,      gen_plane(N)),
        ("3-sphere surface",             3,      gen_sphere(N, 3)),
        ("10D ball",                     10,     gen_ball(N, 10)),
        (f"{K_STAR}-star (thin)",        "1*",   gen_star(N, K_STAR, thick=False)),
        (f"{K_STAR}-star (thick, 2D)",   "2*",   gen_star(N, K_STAR, thick=True)),
        (f"{K_STAR}-star (512D dirs)",   "1*",   gen_star_512d(N, K_STAR)),
        (f"{K_STAR} clusters (local≈128)","128",  gen_clusters(N, K_STAR)),
        ("512D random (ambient)",        512,    gen_random_hd(N)),
    ]

    results = {}
    print(f"  {'geometry':40s}  {'true_d':>7}  {'lid_global':>10}  "
          f"{'lid_branch':>10}  {'lid_junc':>10}")
    print("  " + "-" * 85)

    for name, true_d, X in configs:
        X = X[:N].astype(np.float32)

        res_global = twonn(X)
        lid_g      = res_global['lid']

        # For stars: separate junction vs branch
        lid_j = lid_b = float('nan')
        if 'star' in name.lower():
            norms   = np.linalg.norm(X, axis=1)
            junc    = norms < 0.15
            branch  = norms >= 0.15
            lid_j   = twonn_subset(X, junc)
            lid_b   = twonn_subset(X, branch)

        results[name] = {'true_d': str(true_d), 'lid_global': lid_g,
                          'lid_junction': lid_j, 'lid_branch': lid_b}

        def fmt(v):
            if v != v:  return f"{'—':>10}"
            if v > 9999: return f"{'>>9999':>10}"
            return f"{v:>10.1f}"

        print(f"  {name:40s}  {str(true_d):>7}  {fmt(lid_g)}  {fmt(lid_b)}  {fmt(lid_j)}")

    print()
    return results


# ── Sub-L audit: TwoNN on actual Pythia embedding vectors ─────────────────────

def run_embedding_audit():
    print("=" * 72)
    print("Sub-L audit — TwoNN on Pythia-70M embedding vectors")
    print("=" * 72)

    print("  Loading tokeniser and embedding matrix...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    model     = GPTNeoXForCausalLM.from_pretrained(
        str(CKPT_DIR), torch_dtype=torch.float32
    )
    model.eval()

    # Embedding matrix: (50304, 512)
    E = model.gpt_neox.embed_in.weight.detach().float().numpy()
    print(f"  Embedding matrix: {E.shape}", flush=True)

    # Build zone map (same as all other sub-experiments)
    bos = tokenizer.bos_token_id or 0
    with torch.no_grad():
        lf = torch.log_softmax(
            model(torch.tensor([[bos]])).logits[0, -1, :], dim=-1
        ).numpy()
    fr = stats.rankdata(-lf)

    with open(GEO_FILE) as f:
        records = json.load(f)
    sw       = [r for r in records if r['zone'] == 'switchboard']
    sw_sort  = sorted(sw, key=lambda r: fr[r['id']])
    n        = len(sw_sort); q = n // 4
    quartile = {r['id']: ('Q1' if i < q else 'Q2' if i < 2*q
                           else 'Q3' if i < 3*q else 'Q4')
                for i, r in enumerate(sw_sort)}

    zones = {}
    for r in records:
        z = quartile.get(r['id'], r['zone']) if r['zone'] == 'switchboard' else r['zone']
        if z not in zones:
            zones[z] = []
        zones[z].append(r['id'])

    print(f"  Zone sizes: " +
          "  ".join(f"{z}={len(ids)}" for z, ids in sorted(zones.items())), flush=True)

    results = {}
    print()
    print(f"  {'zone':15s}  {'n':>6}  {'lid_twonn':>10}  {'note'}")
    print("  " + "-" * 55)

    for zone in ['Q1', 'Q2', 'Q3', 'Q4', 'middle', 'interior', 'switchboard']:
        if zone == 'switchboard':
            ids = [r['id'] for r in sw]
        else:
            ids = zones.get(zone, [])
        if not ids:
            continue
        X   = E[ids].astype(np.float32)
        res = twonn(X)
        lid = res['lid']

        # L2 norm stats for the zone
        norms = np.linalg.norm(X, axis=1)
        note  = f"n_valid={res['n_valid']}  ‖x‖ median={np.median(norms):.2f}"
        results[zone] = {'n': len(ids), 'lid_twonn': lid, 'note': note}

        def fmt(v): return f"{v:>10.1f}" if v == v else f"{'—':>10}"
        print(f"  {zone:15s}  {len(ids):>6}  {fmt(lid)}  {note}")

    # Ratios
    q3 = results.get('Q3', {}).get('lid_twonn', float('nan'))
    q1 = results.get('Q1', {}).get('lid_twonn', float('nan'))
    mi = results.get('middle', {}).get('lid_twonn', float('nan'))
    it = results.get('interior', {}).get('lid_twonn', float('nan'))
    print()
    print(f"  Q3/Q1 ratio  (TwoNN): {q3/q1:.1f}×   "
          f"[Sub-L LB-MLE was 81×  (13195/163)]")
    print(f"  middle/interior:      {mi/it:.1f}×")
    print(f"  middle vs ambient 512D: middle={mi:.1f}   "
          f"(512D random expected: {'high/saturated'})")

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    synth  = run_synthetic()
    print()
    embed  = run_embedding_audit()

    # Save
    out = {'synthetic': synth, 'embedding_audit': embed}
    out_path = OUT_DIR / "twonn_geometry_null.json"
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {out_path}")

    # Summary verdict
    print()
    print("=" * 72)
    print("Summary")
    print("=" * 72)

    star_thin  = synth.get(f"{K_STAR}-star (thin)", {})
    star_512   = synth.get(f"{K_STAR}-star (512D dirs)", {})
    line       = synth.get("1D line", {})

    print(f"  1D line LID:                {line.get('lid_global', float('nan')):.2f}   (true: 1)")
    print(f"  {K_STAR}-star global LID:           "
          f"{star_thin.get('lid_global', float('nan')):.2f}   (true: 1 on branches)")
    print(f"  {K_STAR}-star junction LID:         "
          f"{star_thin.get('lid_junction', float('nan')):.2f}   (junction points only)")
    print(f"  {K_STAR}-star branch LID:           "
          f"{star_thin.get('lid_branch', float('nan')):.2f}   (branch points only)")
    print(f"  {K_STAR}-star 512D dirs LID:        "
          f"{star_512.get('lid_global', float('nan')):.2f}   (same geometry, full ambient)")

    q3_lid = embed.get('Q3', {}).get('lid_twonn', float('nan'))
    q1_lid = embed.get('Q1', {}).get('lid_twonn', float('nan'))
    sw_lid = embed.get('switchboard', {}).get('lid_twonn', float('nan'))
    print()
    print(f"  Q3 TwoNN LID (embedding):   {q3_lid:.2f}")
    print(f"  Q1 TwoNN LID (embedding):   {q1_lid:.2f}")
    print(f"  Q3/Q1 ratio:                {q3_lid/q1_lid:.1f}×")
    print()

    # Interpret
    star_junc = star_thin.get('lid_junction', float('nan'))
    if star_junc == star_junc and q3_lid == q3_lid:
        if q3_lid <= 2 * star_junc:
            print("  Interpretation: Q3 LID is consistent with junction-point geometry.")
            print("  High LID at Q3 does NOT require genuine high dimensionality.")
        else:
            print("  Interpretation: Q3 LID exceeds junction-point LID — genuine")
            print("  high dimensionality or strong multi-domain neighbourhood structure.")


if __name__ == '__main__':
    main()
