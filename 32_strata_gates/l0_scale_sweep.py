#!/usr/bin/env python3
"""
l0_scale_sweep.py — Sub-K: Scale collapse across Pythia-14M/31M/70M/160M.

Three instruments applied identically to each available model size:

  I1 — TwoNN LID sweep across all checkpoints
       Primary: Phase2/Phase3 slope ratio on log-step scale.
       Secondary: surrogate z-score at step4000 and step143000.

  I2 — bnd_align sweep across all checkpoints
       bnd_align = mean |cos(leading PCA eigvec, direction to nearest other centroid)|
       per stratum, averaged over valid strata.
       Primary: step of peak bnd_align, and whether it is step4000 across all sizes.

  I3 — Token geography at step143000 only
       K-means (k=20), cross_dist, switchboard / interior zone assignments.
       Primary: which tokens are in the switchboard, and whether semantic strata survive.

Pre-registered predictions PK1–PK5 in subK_scale_collapse/README.md.

Outputs:
  subK_scale_collapse/results/scale_sweep.json    full results
  subK_scale_collapse/results/scale_sweep.txt     human-readable summary
"""
import json, warnings, unicodedata
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from transformers import AutoTokenizer, GPTNeoXForCausalLM

warnings.filterwarnings("ignore")

BASE      = Path(__file__).parent
CKPT_BASE = BASE / "checkpoints"
RESULTS   = BASE / "subK_scale_collapse" / "results"

MODELS = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m"]

STEPS = ["step0", "step64", "step256", "step1000", "step4000",
         "step16000", "step32000", "step64000", "step100000", "step143000"]

# Phase 2: the LID cliff
P2_STEPS = ("step1000", "step4000")
# Phase 3 reference window (same for all models)
P3_STEPS = ("step4000", "step32000")

N_CLUSTERS  = 20
MIN_STRATUM = 100
N_PCA       = 32
N_RUNS      = 3
N_SAMPLE    = 10000   # tokens for TwoNN
N_SURR      = 10      # surrogate draws for LID null
BND_PCT     = 5       # bottom N% cross_dist = switchboard
TOP_N_SW    = 30      # switchboard tokens to print
TOP_N_INT   = 12      # interior tokens per stratum to print
EPS         = 1e-12


def step_num(s):
    return int(s.replace("step", "")) if s != "step0" else 0


def load_embedding(ckpt_dir, step):
    path = ckpt_dir / step
    if not path.exists():
        return None
    m = GPTNeoXForCausalLM.from_pretrained(str(path), torch_dtype=torch.float32)
    emb = m.gpt_neox.embed_in.weight.detach().float().numpy()
    del m
    return emb


def clean(s):
    s = s.replace('\n', '↵').replace('\r', '↵').replace('\t', '→')
    return ''.join(c if unicodedata.category(c)[0] != 'C' else '?' for c in s)


# ─────────────────────────────────────────────────────────────────
# I1 — TwoNN LID
# ─────────────────────────────────────────────────────────────────

def twonn_lid(emb, n_sample=N_SAMPLE, seed=42):
    V = len(emb)
    rng = np.random.default_rng(seed)
    idx = rng.choice(V, size=min(n_sample, V), replace=False)
    vecs = emb[idx].astype(np.float32)
    nbrs = NearestNeighbors(n_neighbors=3, algorithm='auto').fit(vecs)
    dists, _ = nbrs.kneighbors(vecs)
    r1 = dists[:, 1]
    r2 = dists[:, 2]
    valid = r1 > EPS
    r1, r2 = r1[valid], r2[valid]
    n = len(r1)
    if n == 0:
        return np.nan
    log_mu = np.log(r2 / r1)
    return float(n / log_mu.sum())


def surr_lid(emb, n_sample=N_SAMPLE, n_draws=N_SURR, seed=0):
    """Gaussian surrogate: same global covariance, same N."""
    rng = np.random.default_rng(seed)
    V, D = emb.shape
    idx = rng.choice(V, size=min(n_sample, V), replace=False)
    vecs = emb[idx].astype(np.float64)
    cov = np.cov(vecs.T)
    L = np.linalg.cholesky(cov + np.eye(D) * 1e-6)
    lids = []
    for i in range(n_draws):
        z = rng.standard_normal((len(vecs), D))
        s = (z @ L.T).astype(np.float32)
        lids.append(twonn_lid(s, n_sample=len(s)))
    return float(np.mean(lids)), float(np.std(lids))


def compute_lid_sweep(ckpt_dir, model_name):
    print(f"  [I1] LID sweep...", flush=True)
    lid_curve = {}
    for step in STEPS:
        emb = load_embedding(ckpt_dir, step)
        if emb is None:
            continue
        g = twonn_lid(emb)
        lid_curve[step] = dict(global_lid=g)
        print(f"    {step:>12}  global_lid={g:.2f}", flush=True)

        # Surrogate null at key steps
        if step in ("step0", "step4000", "step143000"):
            sm, ss = surr_lid(emb)
            z = (g - sm) / ss if ss > EPS else np.nan
            lid_curve[step].update(surr_mean=sm, surr_std=ss, z=z)
            print(f"    {step:>12}  surr={sm:.2f}  z={z:+.2f}", flush=True)

    # Slope ratio on log-step scale
    avail = [s for s in STEPS if s in lid_curve and step_num(s) > 0]
    log_steps = {s: np.log(step_num(s)) for s in avail}

    def slope_between(s_a, s_b):
        if s_a not in lid_curve or s_b not in lid_curve:
            return np.nan
        dy = lid_curve[s_b]['global_lid'] - lid_curve[s_a]['global_lid']
        dx = log_steps[s_b] - log_steps[s_a]
        return dy / dx if abs(dx) > EPS else np.nan

    slope_p2 = slope_between(*P2_STEPS)
    slope_p3 = slope_between(*P3_STEPS)
    ratio = abs(slope_p2) / abs(slope_p3) if abs(slope_p3) > EPS else np.nan

    print(f"    slope_p2={slope_p2:.2f}  slope_p3={slope_p3:.2f}  ratio={ratio:.1f}×")
    return dict(curve=lid_curve, slope_p2=slope_p2, slope_p3=slope_p3, ratio=ratio)


# ─────────────────────────────────────────────────────────────────
# I2 — bnd_align sweep
# ─────────────────────────────────────────────────────────────────

def bnd_align_at_step(emb):
    """
    K-means → per-stratum PCA → mean |cos(leading eigvec, nearest-centroid dir)|
    Returns mean bnd_align over valid strata.
    """
    km = KMeans(n_clusters=N_CLUSTERS, n_init=N_RUNS, random_state=42)
    labels = km.fit_predict(emb)
    centroids = km.cluster_centers_

    aligns = []
    for k in range(N_CLUSTERS):
        vecs = emb[labels == k]
        if len(vecs) < MIN_STRATUM:
            continue
        n_comp = min(N_PCA, len(vecs) - 1, vecs.shape[1])
        if n_comp < 2:
            continue
        pca = PCA(n_components=n_comp)
        pca.fit(vecs)
        leading = pca.components_[0]

        # direction to nearest other centroid
        other = [j for j in range(N_CLUSTERS) if j != k]
        dists = [np.linalg.norm(centroids[k] - centroids[j]) for j in other]
        nearest = other[int(np.argmin(dists))]
        bdir = centroids[nearest] - centroids[k]
        bnorm = np.linalg.norm(bdir)
        if bnorm < EPS:
            continue
        bdir /= bnorm
        aligns.append(float(abs(np.dot(leading, bdir))))

    return float(np.mean(aligns)) if aligns else np.nan, len(aligns)


def compute_bnd_sweep(ckpt_dir, model_name, d_model):
    print(f"  [I2] bnd_align sweep...", flush=True)
    random_baseline = float(np.sqrt(2 / np.pi) / np.sqrt(d_model))
    bnd_curve = {}
    for step in STEPS:
        emb = load_embedding(ckpt_dir, step)
        if emb is None:
            continue
        ba, n_str = bnd_align_at_step(emb)
        excess = ba - random_baseline
        bnd_curve[step] = dict(bnd_align=ba, excess=excess,
                               n_strata=n_str, random_baseline=random_baseline)
        flag = "↑" if excess > 0 else " "
        print(f"    {step:>12}  bnd_align={ba:.4f}  excess={excess:+.4f} {flag}  "
              f"(baseline={random_baseline:.4f})", flush=True)

    # Peak step
    if bnd_curve:
        peak_step = max(bnd_curve, key=lambda s: bnd_curve[s]['bnd_align'])
        peak_val  = bnd_curve[peak_step]['bnd_align']
        print(f"    peak: {peak_step}  bnd_align={peak_val:.4f}")
    else:
        peak_step, peak_val = None, None

    return dict(curve=bnd_curve, peak_step=peak_step, peak_val=peak_val,
                random_baseline=random_baseline)


# ─────────────────────────────────────────────────────────────────
# I3 — Token geography at step143000
# ─────────────────────────────────────────────────────────────────

def compute_geography(ckpt_dir, model_name, tok):
    print(f"  [I3] Token geography at step143000...", flush=True)
    emb = load_embedding(ckpt_dir, "step143000")
    if emb is None:
        print(f"    step143000 missing, skip")
        return None

    V = len(emb)
    km = KMeans(n_clusters=N_CLUSTERS, n_init=N_RUNS, random_state=42)
    labels = km.fit_predict(emb)
    centroids = km.cluster_centers_

    valid_strata = [k for k in range(N_CLUSTERS) if (labels == k).sum() >= MIN_STRATUM]

    # Cross-dist for every token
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
    bnd_thresh = np.percentile(finite, BND_PCT)

    sw_ids  = [i for i in range(V) if cross_dists[i] <= bnd_thresh]
    sw_ids.sort(key=lambda i: cross_dists[i])

    # Decode switchboard
    sw_tokens = []
    for i in sw_ids[:TOP_N_SW]:
        try:
            s = tok.decode([i])
        except Exception:
            s = f"<id={i}>"
        sw_tokens.append(dict(id=i, string=s, cross_dist=float(cross_dists[i]),
                              stratum=int(labels[i])))

    # Per-stratum interior samples
    int_thresh = np.percentile(finite, 50)
    strata_samples = {}
    for k in valid_strata:
        mask = (labels == k) & (cross_dists >= int_thresh)
        int_ids = np.where(mask)[0]
        # sort by cross_dist descending (deepest interior first)
        int_ids = int_ids[np.argsort(-cross_dists[int_ids])]
        sample = []
        for i in int_ids[:TOP_N_INT]:
            try:
                s = tok.decode([i])
            except Exception:
                s = f"<id={i}>"
            sample.append(s)
        strata_samples[int(k)] = dict(
            size=int((labels == k).sum()),
            interior_sample=sample,
        )

    print(f"    switchboard: n={len(sw_ids)}  "
          f"top tokens: {[clean(t['string']) for t in sw_tokens[:15]]}")

    return dict(
        n_vocab       = V,
        d_model       = emb.shape[1],
        n_switchboard = len(sw_ids),
        bnd_thresh    = float(bnd_thresh),
        switchboard   = sw_tokens,
        strata        = strata_samples,
    )


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")

    all_results = {}
    summary_lines = []

    for model_name in MODELS:
        ckpt_dir = CKPT_BASE / model_name
        if not ckpt_dir.exists():
            print(f"\n[{model_name}] checkpoints not found at {ckpt_dir}, skip")
            continue

        available = [s for s in STEPS if (ckpt_dir / s).exists()]
        if not available:
            print(f"\n[{model_name}] no checkpoints found, skip")
            continue

        print(f"\n{'='*72}")
        print(f"  {model_name}  ({len(available)} checkpoints)")
        print(f"{'='*72}")

        # Detect d_model from first available checkpoint
        emb0 = load_embedding(ckpt_dir, available[0])
        d_model = emb0.shape[1]
        print(f"  d_model={d_model}  V={emb0.shape[0]}", flush=True)
        del emb0

        lid  = compute_lid_sweep(ckpt_dir, model_name)
        bnd  = compute_bnd_sweep(ckpt_dir, model_name, d_model)
        geo  = compute_geography(ckpt_dir, model_name, tok)

        all_results[model_name] = dict(
            d_model=d_model,
            available_steps=available,
            lid=lid,
            bnd=bnd,
            geo=geo,
        )

        # Summary line
        lid_ratio = lid.get('ratio', float('nan'))
        bnd_peak  = bnd.get('peak_step', '?')
        sw_n      = geo['n_switchboard'] if geo else '?'
        summary_lines.append(
            f"  {model_name:<16} d={d_model:>3}  "
            f"LID_ratio={lid_ratio:>6.1f}×  "
            f"bnd_peak={bnd_peak:<12}  "
            f"sw_n={sw_n}"
        )

    # ── Comparison tables ─────────────────────────────────────────
    print("\n" + "="*72)
    print("CROSS-SCALE SUMMARY")
    print("="*72)

    print("\n── I1: LID slope ratios (PK1 — is inflection at step4000 for all?) ──")
    print(f"  {'model':<16} {'d_model':>7} {'LID@step4k':>10} {'LID@step143k':>12} "
          f"{'slope_p2':>9} {'slope_p3':>9} {'ratio':>7}")
    print("-"*75)
    for model_name, r in all_results.items():
        curve = r['lid']['curve']
        g4k   = curve.get('step4000',  {}).get('global_lid', float('nan'))
        g143k = curve.get('step143000',{}).get('global_lid', float('nan'))
        sp2   = r['lid']['slope_p2']
        sp3   = r['lid']['slope_p3']
        ratio = r['lid']['ratio']
        print(f"  {model_name:<16} {r['d_model']:>7} {g4k:>10.2f} {g143k:>12.2f} "
              f"{sp2:>9.2f} {sp3:>9.2f} {ratio:>7.1f}×")

    print("\n── I2: bnd_align peak step (PK4 — is peak at step4000 for all?) ──")
    print(f"  {'model':<16} {'d_model':>7} {'baseline':>9} {'peak_step':<14} {'peak_val':>9}")
    print("-"*60)
    for model_name, r in all_results.items():
        print(f"  {model_name:<16} {r['d_model']:>7} "
              f"{r['bnd']['random_baseline']:>9.4f} "
              f"{str(r['bnd']['peak_step']):<14} "
              f"{r['bnd']['peak_val']:>9.4f}")

    print("\n── I2: bnd_align trajectory ──")
    header = f"  {'step':<12}" + "".join(f"  {m[-4:]:>8}" for m in all_results)
    print(header)
    print("-" * len(header))
    for step in STEPS:
        row = f"  {step:<12}"
        for r in all_results.values():
            val = r['bnd']['curve'].get(step, {}).get('bnd_align', float('nan'))
            row += f"  {val:>8.4f}" if np.isfinite(val) else f"  {'—':>8}"
        print(row)

    print("\n── I3: Switchboard tokens (PK3 — do digits/punctuation survive?) ──")
    for model_name, r in all_results.items():
        if r['geo'] is None:
            continue
        sw = [clean(t['string']) for t in r['geo']['switchboard'][:20]]
        print(f"  {model_name:<16}: {sw}")

    print("\n── I3: Strata samples at step143000 (PK2/PK5) ──")
    for model_name, r in all_results.items():
        if r['geo'] is None:
            continue
        print(f"\n  {model_name} (d={r['d_model']}):")
        strata = r['geo']['strata']
        by_size = sorted(strata.items(), key=lambda x: -x[1]['size'])
        for k, v in by_size[:8]:
            sample = [clean(s) for s in v['interior_sample'][:8]]
            print(f"    str{k:>2} (n={v['size']:>5}): "
                  + "  ".join(repr(s) for s in sample))

    print("\n── Overall verdict ──")
    for line in summary_lines:
        print(line)

    # Save
    out_json = RESULTS / "scale_sweep.json"
    with open(out_json, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved → {out_json}")

    # Human-readable txt
    out_txt = RESULTS / "scale_sweep.txt"
    with open(out_txt, 'w') as f:
        f.write("Scale sweep: Pythia 14M / 31M / 70M / 160M\n\n")
        for model_name, r in all_results.items():
            f.write(f"{'='*60}\n{model_name}\n{'='*60}\n")
            f.write(f"d_model={r['d_model']}\n")
            f.write(f"LID ratio (p2/p3): {r['lid']['ratio']:.1f}×\n")
            f.write(f"bnd_align peak: {r['bnd']['peak_step']}\n")
            if r['geo']:
                sw = [clean(t['string']) for t in r['geo']['switchboard'][:30]]
                f.write(f"Switchboard (n={r['geo']['n_switchboard']}): {sw}\n")
            f.write("\n")
    print(f"Saved → {out_txt}")


if __name__ == "__main__":
    main()
