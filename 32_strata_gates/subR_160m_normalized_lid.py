#!/usr/bin/env python3
"""
subR_160m_normalized_lid.py
Residual stream LID on Pythia-160M with per-layer whitening.

Addresses Fable Hole 2: Sub-N ran on Pythia-70M with raw (unwhitened) vectors,
conflating layer depth with geometry (deeper layers have larger activation norms).
This run corrects both issues:
  - Pythia-160M (12 layers, d_model=768) — above the joker window; SW > INT holds
    in static embeddings (Sub-L PS3 CONFIRMED)
  - Per-layer z-score whitening before TwoNN: for each layer independently, subtract
    mean and divide by per-dimension std; this makes LID across layers comparable

At 160M the Q3 suit-conditional joker mechanism has collapsed (Q3/Q1 ≈ 1.1×, Sub-L
PS1 FALSIFIED). The active prediction is at the SW/INT level: do switchboard tokens
occupy higher-dimensional neighbourhoods in the residual stream throughout the forward
pass, not just in the static embedding table?

Pre-registered predictions:
  PR1 (primary): LID(SW) > LID(INT) at the final layer (L12) after whitening.
                 Falsification: LID(SW) ≤ LID(INT) at L12.
  PR2:           SW/INT ratio grows from L0 → peak in L4-L8 → slight compress L12.
                 The fold geometry builds through the network, not front-loaded.
  PR3:           Middle zone has intermediate LID: LID(SW) > LID(middle) > LID(INT)
                 at L12. Falsification: middle ≤ INT or middle ≥ SW.

Usage (from 32_strata_gates/ directory):
    python subR_160m_normalized_lid.py
    python subR_160m_normalized_lid.py --device cuda
    python subR_160m_normalized_lid.py --n 10 --no-save   # quick test
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from transformers import AutoTokenizer, GPTNeoXForCausalLM

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT      = Path(__file__).parent
CKPT_DIR  = ROOT / "checkpoints" / "pythia-160m" / "step143000"
ZONE_CACHE = ROOT / "subR_160m_normalized_lid" / "results" / "zone_map_160m.json"
OUT_DIR   = ROOT / "subR_160m_normalized_lid" / "results"
LOG_FILES = [
    ROOT.parent.parent / "classify_compare_log.jsonl",
    ROOT.parent.parent / "classify_compare_flash_log.jsonl",
]

ZONE_COLS  = ["Q1", "Q2", "Q3", "Q4", "middle", "interior"]
N_STRATA   = 20      # k-means clusters for stratum derivation
N_MAX_VEC  = 3000    # max vectors per (zone, layer) for TwoNN
TWONN_K    = 4       # NearestNeighbors k (use k+1 for TwoNN)


# ── Device ────────────────────────────────────────────────────────────────────

def pick_device(requested):
    if requested:
        return torch.device(requested)
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


# ── Zone map ──────────────────────────────────────────────────────────────────

def build_zone_map_from_embeddings(model, tokenizer):
    """
    Derive zone assignment for all 50304 Pythia tokens from the 160M embedding table.

    Method (same as Sub-I on 70M):
      1. k-means on L2-normalised embedding matrix → stratum labels
      2. cross_dist[i] = mean cosine distance to nearest 10 tokens in OTHER strata
         (low cross_dist = token sits at a stratum boundary)
      3. Zone by percentile rank of cross_dist:
           switchboard = bottom 5%  (boundary tokens)
           middle      = 5–25%
           interior    = top 75%    (deep within a stratum)
      4. Q1/Q2/Q3/Q4 = frequency quartiles of switchboard tokens
         (frequency ≈ log-prob at BOS, same as Sub-N)

    Returns id_to_zone: dict[int → str]
    """
    print("  Building zone map from 160M embedding table...", flush=True)

    # Embedding matrix: (V, d_model)
    E = model.gpt_neox.embed_in.weight.detach().cpu().float().numpy()
    V, d = E.shape
    print(f"  Embedding table: {V} × {d}", flush=True)

    # L2-normalise rows
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    En = E / norms

    # k-means to find strata
    print(f"  k-means (k={N_STRATA}) on normalised embeddings...", flush=True)
    km = MiniBatchKMeans(n_clusters=N_STRATA, n_init=3, max_iter=300, random_state=42)
    labels = km.fit_predict(En)
    print(f"  Stratum sizes: {np.bincount(labels)}", flush=True)

    # cross_dist: for each token, mean cosine dist to its 10 nearest tokens in OTHER strata
    print("  Computing cross-stratum distances...", flush=True)
    nn = NearestNeighbors(n_neighbors=21, metric='euclidean', algorithm='auto', n_jobs=-1)
    nn.fit(En)
    dists, indices = nn.kneighbors(En)
    # dists[:, 0] = 0 (self); skip it
    cross_dist = np.zeros(V)
    for i in range(V):
        cross_neighbours = [
            (dists[i, j+1], indices[i, j+1])
            for j in range(20)
            if labels[indices[i, j+1]] != labels[i]
        ][:10]
        if cross_neighbours:
            cross_dist[i] = np.mean([d for d, _ in cross_neighbours])
        else:
            cross_dist[i] = 1.0  # isolated token: treat as interior

    # Percentile rank → zone
    from scipy.stats import rankdata
    pct = rankdata(cross_dist) / V
    zone_raw = np.where(pct <= 0.05, 'switchboard',
               np.where(pct <= 0.25, 'middle', 'interior'))

    # Frequency quartiles within switchboard (proxy: log-prob at BOS token)
    bos = tokenizer.bos_token_id or 0
    with torch.no_grad():
        logits = model(torch.tensor([[bos]])).logits[0, -1, :]
        lp = torch.log_softmax(logits, dim=-1).cpu().numpy()
    from scipy.stats import rankdata as rd
    freq_rank = rd(-lp)   # rank 1 = most frequent

    sw_ids = np.where(zone_raw == 'switchboard')[0]
    sw_freq = [(freq_rank[i], i) for i in sw_ids]
    sw_freq.sort()
    q = len(sw_freq) // 4
    sw_quartile = {}
    for rank_idx, (_, tok_id) in enumerate(sw_freq):
        sw_quartile[int(tok_id)] = (
            'Q1' if rank_idx < q else
            'Q2' if rank_idx < 2*q else
            'Q3' if rank_idx < 3*q else 'Q4'
        )

    id_to_zone = {}
    for i in range(V):
        if zone_raw[i] == 'switchboard':
            id_to_zone[i] = sw_quartile.get(i, 'Q1')
        else:
            id_to_zone[i] = zone_raw[i]

    # Stats
    from collections import Counter
    counts = Counter(id_to_zone.values())
    print("  Zone counts: " + " ".join(f"{z}={counts[z]}" for z in
          ['Q1','Q2','Q3','Q4','middle','interior']), flush=True)

    return id_to_zone


def load_or_build_zone_map(model, tokenizer):
    if ZONE_CACHE.exists():
        print(f"  Loading zone map from cache: {ZONE_CACHE}", flush=True)
        with open(ZONE_CACHE) as f:
            raw = json.load(f)
        return {int(k): v for k, v in raw.items()}

    ZONE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    id_to_zone = build_zone_map_from_embeddings(model, tokenizer)

    with open(ZONE_CACHE, 'w') as f:
        json.dump({str(k): v for k, v in id_to_zone.items()}, f)
    print(f"  Zone map cached → {ZONE_CACHE}", flush=True)
    return id_to_zone


# ── TwoNN ─────────────────────────────────────────────────────────────────────

def twonn_lid(X: np.ndarray) -> float:
    """TwoNN (Facco 2017). X already whitened by caller."""
    n = len(X)
    if n < 10:
        return float('nan')
    k = min(TWONN_K, n - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric='euclidean',
                          algorithm='auto', n_jobs=-1).fit(X)
    dists, _ = nn.kneighbors(X)
    r1, r2 = dists[:, 1], dists[:, 2]
    valid = (r1 > 1e-10) & (r2 > r1)
    if valid.sum() < 5:
        return float('nan')
    mu = r2[valid] / r1[valid]
    return float(len(mu) / np.sum(np.log(mu)))


# ── Per-layer whitening ───────────────────────────────────────────────────────

def whiten(X: np.ndarray) -> np.ndarray:
    """Z-score each dimension. Returns whitened copy."""
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.maximum(sd, 1e-8)
    return (X - mu) / sd


# ── Forward pass ──────────────────────────────────────────────────────────────

def collect_from_text(model, tokenizer, text, id_to_zone,
                      target_layers, device):
    ids = tokenizer(text, return_tensors='pt',
                    max_length=1024, truncation=True).input_ids.to(device)
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
    hidden = [h[0].float().cpu().numpy() for h in out.hidden_states]
    token_ids = ids[0].cpu().tolist()

    vectors = defaultdict(list)
    for pos, tok_id in enumerate(token_ids):
        zone = id_to_zone.get(tok_id)
        if zone not in ZONE_COLS:
            continue
        for L in target_layers:
            if L < len(hidden):
                vectors[(zone, L)].append(hidden[L][pos])
    return vectors


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',     default=None)
    parser.add_argument('--n',          type=int, default=None,
                        help='Max texts to process (default: all ~84)')
    parser.add_argument('--checkpoint', default=str(CKPT_DIR))
    parser.add_argument('--no-save',    action='store_true')
    parser.add_argument('--rebuild-zones', action='store_true',
                        help='Ignore zone cache and recompute')
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    print(f"Device: {device}", flush=True)

    # Load model (always on CPU first for zone map computation)
    ckpt_path = args.checkpoint
    print(f"Loading Pythia-160M from {ckpt_path}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
    model = GPTNeoXForCausalLM.from_pretrained(
        ckpt_path,
        torch_dtype=torch.float32,   # CPU for zone map
        output_hidden_states=False,
    )
    model.eval()

    # Zone map (build on CPU before moving model to device)
    if args.rebuild_zones and ZONE_CACHE.exists():
        ZONE_CACHE.unlink()
    print("Zone map:", flush=True)
    id_to_zone = load_or_build_zone_map(model, tokenizer)

    # Move to device
    if str(device) != 'cpu':
        dtype = torch.float16 if 'cuda' in str(device) else torch.float32
        model = GPTNeoXForCausalLM.from_pretrained(
            ckpt_path,
            torch_dtype=dtype,
            output_hidden_states=False,
        ).eval().to(device)
        print(f"  Model reloaded in {dtype} on {device}", flush=True)

    n_layers = model.config.num_hidden_layers  # 12 for pythia-160m
    target_layers = list(range(n_layers + 1))  # 0..12
    print(f"  Layers: {target_layers}  (0=embedding, {n_layers}=final)", flush=True)

    # Load texts
    texts = []
    for log_path in LOG_FILES:
        if not log_path.exists():
            print(f"  WARNING: {log_path} not found", flush=True)
            continue
        with open(log_path) as f:
            for line in f:
                entry = json.loads(line)
                resp  = entry['responses'].get('gpt-4o')
                if resp:
                    texts.append(entry['prompt'] + resp['text'])
    if args.n:
        texts = texts[:args.n]
    print(f"\nProcessing {len(texts)} texts...", flush=True)

    # Collect residual vectors
    pool: dict = defaultdict(list)
    t0 = time.perf_counter()
    for i, text in enumerate(texts):
        vecs = collect_from_text(model, tokenizer, text, id_to_zone,
                                 target_layers, device)
        for key, vs in vecs.items():
            pool[key].extend(vs)
        if (i + 1) % 10 == 0 or (i + 1) == len(texts):
            print(f"  {i+1}/{len(texts)}  ({time.perf_counter()-t0:.1f}s)",
                  flush=True)

    # Pool sizes at a representative layer
    mid = target_layers[len(target_layers) // 2]
    print(f"\nPool sizes at layer {mid}:")
    for z in ZONE_COLS:
        print(f"  {z:10s}: {len(pool[(z, mid)])}")

    # Per-layer whitening + TwoNN
    print(f"\nComputing whitened TwoNN LID per (zone, layer)...", flush=True)
    rng = np.random.default_rng(42)
    results = {}
    for L in target_layers:
        results[L] = {}
        # Build per-layer whitening parameters from ALL vectors at this layer
        all_vecs_L = []
        for z in ZONE_COLS:
            all_vecs_L.extend(pool[(z, L)])
        if len(all_vecs_L) < 100:
            for z in ZONE_COLS:
                results[L][z] = float('nan')
            continue
        # Fit whitening on the full layer distribution (not per-zone, to preserve relative geometry)
        all_arr = np.stack(all_vecs_L)
        mu_L = all_arr.mean(axis=0, keepdims=True)
        sd_L = all_arr.std(axis=0, keepdims=True)
        sd_L = np.maximum(sd_L, 1e-8)

        for z in ZONE_COLS:
            vecs = pool[(z, L)]
            if len(vecs) < 10:
                results[L][z] = float('nan')
                continue
            X = np.stack(vecs)
            X = (X - mu_L) / sd_L          # whiten using full-layer stats
            if len(X) > N_MAX_VEC:
                idx = rng.choice(len(X), N_MAX_VEC, replace=False)
                X = X[idx]
            results[L][z] = twonn_lid(X)

    # Print table
    print(f"\nWhitened TwoNN LID by zone × layer (Pythia-160M step143000):")
    hdr = f"{'layer':>8s}" + "".join(f"{z:>12s}" for z in ZONE_COLS)
    print(hdr)
    for L in target_layers:
        label = f"L{L}{'(emb)' if L==0 else '(fin)' if L==n_layers else ''}"
        row = f"{label:>8s}"
        for z in ZONE_COLS:
            v = results[L].get(z, float('nan'))
            row += f"{v:>12.2f}" if (v == v) else f"{'nan':>12s}"
        print(row)

    # Prediction verdicts
    final = n_layers
    sw_final  = (results[final].get('Q1', float('nan')) +
                 results[final].get('Q2', float('nan')) +
                 results[final].get('Q3', float('nan')) +
                 results[final].get('Q4', float('nan'))) / 4  # mean of SW quartiles
    # Use Q1 as SW proxy (most representative boundary tokens at 160M)
    q1_final  = results[final].get('Q1', float('nan'))
    mid_final = results[final].get('middle', float('nan'))
    int_final = results[final].get('interior', float('nan'))

    print(f"\nPrediction verdicts (final layer L{final}):")
    print(f"  Q1 (SW proxy) LID = {q1_final:.2f}")
    print(f"  middle LID        = {mid_final:.2f}")
    print(f"  interior LID      = {int_final:.2f}")

    if q1_final == q1_final and int_final == int_final:
        v1 = 'CONFIRMED' if q1_final > int_final else 'NOT CONFIRMED'
        print(f"  PR1 (SW > INT at L{final}): {v1}  ratio={q1_final/int_final:.3f}")
    if q1_final == q1_final and mid_final == mid_final and int_final == int_final:
        v3 = 'CONFIRMED' if q1_final > mid_final > int_final else 'NOT CONFIRMED'
        print(f"  PR3 (SW > mid > INT): {v3}")

    # SW/INT ratio across layers (for PR2)
    print(f"\nSW/INT ratio by layer (Q1/interior):")
    for L in target_layers:
        q1 = results[L].get('Q1', float('nan'))
        it = results[L].get('interior', float('nan'))
        if q1 == q1 and it == it and it > 0:
            label = f"L{L}{'(emb)' if L==0 else '(fin)' if L==n_layers else ''}"
            print(f"  {label:8s}: {q1/it:.3f}")

    if not args.no_save:
        out = {
            'model': 'pythia-160m',
            'checkpoint': str(ckpt_path),
            'device': str(device),
            'n_texts': len(texts),
            'n_layers': n_layers,
            'whitening': 'per-layer z-score on full-layer distribution',
            'pool_sizes': {z: len(pool[(z, mid)]) for z in ZONE_COLS},
            'results': {str(L): results[L] for L in target_layers},
        }
        label = f"n{args.n or 'all'}_{str(device).replace(':','')}"
        out_path = OUT_DIR / f"subR_{label}.json"
        with open(out_path, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved → {out_path}", flush=True)


if __name__ == '__main__':
    main()
