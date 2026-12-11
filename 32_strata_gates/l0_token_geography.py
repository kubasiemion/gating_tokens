#!/usr/bin/env python3
"""
l0_token_geography.py — Which tokens live in the switchboard vs the buckets?

Uses step4000 L0 embedding geometry (peak bnd_align) to classify every token
in the Pythia-70M vocabulary by its stratum membership and boundary proximity.

Boundary proximity: distance from each token to the nearest centroid of a
*different* stratum (cross_dist). Low cross_dist = switchboard (boundary zone).
High cross_dist = bucket interior (crystallized attractor).

Output:
  results/token_geography.json   full per-token record (id, string, stratum,
                                  cross_dist, pct_rank, zone)
  results/token_geography.txt    human-readable summary tables

Also runs at step143000 for comparison (does the geography sharpen?).
"""
import json, unicodedata
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_DIR  = Path(__file__).parent / "checkpoints" / "pythia-70m"
RESULTS   = Path(__file__).parent / "results"

STEPS       = ["step4000", "step143000"]
N_CLUSTERS  = 20
N_RUNS      = 3
BND_PCT     = 5    # bottom N% cross_dist = switchboard
INT_PCT     = 50   # top N% cross_dist    = bucket interior
TOP_N       = 40   # tokens to show per zone / per stratum


def load_embedding(step):
    path = CKPT_DIR / step
    m = GPTNeoXForCausalLM.from_pretrained(str(path), torch_dtype=torch.float32)
    emb = m.gpt_neox.embed_in.weight.detach().float().numpy()
    del m
    return emb


def clean(s):
    """Make token string printable."""
    s = s.replace('\n', '↵').replace('\r', '↵').replace('\t', '→')
    return ''.join(c if unicodedata.category(c)[0] != 'C' else '?' for c in s)


def compute_cross_dists(emb, labels, centroids, valid_strata):
    """
    For each token, find the minimum distance to a centroid of a different stratum.
    Low value = switchboard (boundary zone). High value = bucket interior.
    """
    n = len(emb)
    cross_dists = np.full(n, np.inf)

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

    return cross_dists


def analyze_step(step, tok):
    print(f"\n{'='*72}")
    print(f"  {step}")
    print(f"{'='*72}")

    emb = load_embedding(step)
    V   = len(emb)
    print(f"  Vocabulary: {V}  Embedding dim: {emb.shape[1]}")

    print("  K-means...", flush=True)
    km        = KMeans(n_clusters=N_CLUSTERS, n_init=N_RUNS, random_state=42)
    labels    = km.fit_predict(emb)
    centroids = km.cluster_centers_

    # Only use strata large enough to be meaningful
    valid_strata = [k for k in range(N_CLUSTERS)
                    if (labels == k).sum() >= 100]

    print(f"  Valid strata: {len(valid_strata)} / {N_CLUSTERS}", flush=True)
    print("  Computing cross-distances...", flush=True)
    cross_dists = compute_cross_dists(emb, labels, centroids, valid_strata)

    # Percentile rank (0=boundary, 100=interior)
    finite_mask = np.isfinite(cross_dists)
    pct_ranks   = np.full(V, np.nan)
    fd = cross_dists[finite_mask]
    from scipy.stats import rankdata
    pct_ranks[finite_mask] = (rankdata(fd) - 1) / (len(fd) - 1) * 100

    bnd_thresh = np.percentile(fd, BND_PCT)
    int_thresh = np.percentile(fd, INT_PCT)

    # Build per-token records
    records = []
    for i in range(V):
        try:
            tok_str = tok.decode([i])
        except Exception:
            tok_str = f"<id={i}>"
        zone = "switchboard" if cross_dists[i] <= bnd_thresh else \
               "interior"    if cross_dists[i] >= int_thresh else "middle"
        records.append(dict(
            id         = i,
            string     = tok_str,
            stratum    = int(labels[i]),
            cross_dist = float(cross_dists[i]) if np.isfinite(cross_dists[i]) else None,
            pct_rank   = float(pct_ranks[i])   if np.isfinite(pct_ranks[i])   else None,
            zone       = zone,
        ))

    return records, labels, cross_dists, valid_strata, bnd_thresh, int_thresh


def print_zone(records, zone, title, n=TOP_N):
    subset = [r for r in records if r['zone'] == zone]
    subset.sort(key=lambda r: r['cross_dist'] or 1e9)
    if zone == 'interior':
        subset = subset[::-1]   # show most interior first
    print(f"\n── {title} (n={len(subset)}, showing {min(n,len(subset))}) ──")
    for r in subset[:n]:
        s = clean(r['string'])
        print(f"  [{r['id']:>6}] {s!r:<28}  stratum={r['stratum']:>2}"
              f"  cross_dist={r['cross_dist']:.4f}"
              f"  pct={r['pct_rank']:.1f}")


def print_strata(records, labels, n_clusters, valid_strata, n_per=15):
    print(f"\n── Per-stratum interior tokens ──")
    by_stratum = defaultdict(list)
    for r in records:
        if r['zone'] == 'interior':
            by_stratum[r['stratum']].append(r)

    stratum_sizes = [(k, (labels == k).sum()) for k in valid_strata]
    stratum_sizes.sort(key=lambda x: -x[1])

    for k, size in stratum_sizes:
        members = by_stratum[k]
        members.sort(key=lambda r: -(r['cross_dist'] or 0))
        tokens = [clean(r['string']) for r in members[:n_per]]
        print(f"  Stratum {k:>2} (size={size:>5}): "
              + "  ".join(f"{t!r}" for t in tokens))


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("Loading tokenizer...", flush=True)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")

    all_output = {}
    summary_lines = []

    for step in STEPS:
        ckpt_path = CKPT_DIR / step
        if not ckpt_path.exists():
            print(f"[{step}] missing, skip")
            continue

        records, labels, cross_dists, valid_strata, bnd_thr, int_thr = \
            analyze_step(step, tok)

        # Save full records
        out_json = RESULTS / f"token_geography_{step}.json"
        with open(out_json, 'w') as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        print(f"\n  Saved {len(records)} records → {out_json}")

        # Print tables
        print(f"\n  Thresholds: switchboard ≤ {bnd_thr:.4f} (p{BND_PCT})"
              f"  interior ≥ {int_thr:.4f} (p{INT_PCT})")

        print_zone(records, 'switchboard',
                   f"SWITCHBOARD — bottom {BND_PCT}% cross_dist")
        print_zone(records, 'interior',
                   f"INTERIOR BUCKETS — top {100-INT_PCT}% cross_dist")
        print_strata(records, labels, N_CLUSTERS, valid_strata)

        # Compact summary for the txt file
        bnd_tokens = [clean(r['string'])
                      for r in records if r['zone'] == 'switchboard']
        int_tokens = [clean(r['string'])
                      for r in records if r['zone'] == 'interior']
        summary_lines.append(f"\n=== {step} ===")
        summary_lines.append(f"Switchboard ({len(bnd_tokens)} tokens, p<{BND_PCT}):")
        summary_lines.append("  " + "  ".join(repr(t) for t in bnd_tokens[:80]))
        summary_lines.append(f"Interior ({len(int_tokens)} tokens, p>{INT_PCT}):")
        summary_lines.append("  " + "  ".join(repr(t) for t in int_tokens[:80]))

    out_txt = RESULTS / "token_geography.txt"
    with open(out_txt, 'w') as f:
        f.write('\n'.join(summary_lines))
    print(f"\nSummary → {out_txt}")


if __name__ == "__main__":
    main()
