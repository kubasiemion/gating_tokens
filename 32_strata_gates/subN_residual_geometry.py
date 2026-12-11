#!/usr/bin/env python3
"""
subN_residual_geometry.py — Residual stream geometry at Q3 vs Q1 vs interior positions.

Motivation: Sub-M showed that H-peak gates and geometric jokers are different instruments.
Q3 tokens (anti-persistent word fragments + multi-domain numbers) never appear at H peaks
during generation because once the root token is chosen, fragments are predictable. But the
geometric claim from Sub-L is that Q3 embeddings sit at saddle points with 81× higher local
LID than Q1. If this geometry is real and load-bearing (not just a static artifact of the
embedding table), the residual stream AT Q3 token positions during a forward pass should
also show higher LID than at Q1 positions — because the forward pass has to route the
representation through that multi-domain neighbourhood.

Test:
  Collect residual stream vectors at Q3, Q1, middle, and interior token positions from
  all layers across 84 Pythia forward passes on real text. Compute TwoNN LID per zone
  per layer. Report as table.

Prediction (pre-registered):
  At late layers (≥ 4), LID(Q3 pool) > LID(Q1 pool) > LID(interior pool).
  The gap should be largest at the final layer before the LM head (layer 6 for Pythia-70M).

Falsification: LID(Q3) ≤ LID(Q1) at the final layer.

Device: auto-detects xpu → cuda → cpu. Pass --device explicitly to override.

Usage:
  python subN_residual_geometry.py                    # full run, auto device
  python subN_residual_geometry.py --device xpu       # force Arc
  python subN_residual_geometry.py --n 5 --no-save    # quick 5-completion test
  python subN_residual_geometry.py --n 5 --stats      # print per-text token counts
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.neighbors import NearestNeighbors
from transformers import AutoTokenizer, GPTNeoXForCausalLM

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT     = Path(__file__).parent
GEO_FILE = ROOT / "results" / "token_geography_step143000.json"
CKPT_DIR = ROOT / "checkpoints" / "pythia-70m"
LOG_FILES = [
    ROOT.parent.parent / "classify_compare_log.jsonl",
    ROOT.parent.parent / "classify_compare_flash_log.jsonl",
]
OUT_DIR  = ROOT / "subN_residual_geometry" / "results"

ZONE_COLS = ["Q1", "Q2", "Q3", "Q4", "middle", "interior"]


# ── Device ────────────────────────────────────────────────────────────────────

def pick_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


# ── Zone map ─────────────────────────────────────────────────────────────────

def build_zone_map(model, tokenizer):
    """Returns id_to_zone: dict[int → str] covering all 50304 Pythia token ids."""
    bos = tokenizer.bos_token_id or 0
    with torch.no_grad():
        lf = torch.log_softmax(
            model.cpu()(torch.tensor([[bos]])).logits[0, -1, :], dim=-1
        ).numpy()
    fr = stats.rankdata(-lf)

    with open(GEO_FILE) as f:
        records = json.load(f)

    sw = [r for r in records if r['zone'] == 'switchboard']
    sw_sorted = sorted(sw, key=lambda r: fr[r['id']])
    n = len(sw_sorted); q = n // 4
    quartile = {
        r['id']: ('Q1' if i < q else 'Q2' if i < 2*q else 'Q3' if i < 3*q else 'Q4')
        for i, r in enumerate(sw_sorted)
    }

    id_to_zone = {}
    for r in records:
        z = quartile.get(r['id'], r['zone']) if r['zone'] == 'switchboard' else r['zone']
        id_to_zone[r['id']] = z

    q_counts = {q: sum(1 for v in quartile.values() if v == q) for q in ['Q1','Q2','Q3','Q4']}
    print(f"  Zone map: switchboard n={len(sw)} | " +
          " ".join(f"{q}={q_counts[q]}" for q in ['Q1','Q2','Q3','Q4']), flush=True)
    return id_to_zone


# ── TwoNN intrinsic dimension ─────────────────────────────────────────────────

def twonn_lid(X: np.ndarray) -> float:
    """TwoNN estimator (Facco 2017). Returns LID of point cloud X (n, d)."""
    n = len(X)
    if n < 10:
        return float('nan')
    k = min(3, n - 1)
    nn = NearestNeighbors(n_neighbors=k, algorithm='auto', n_jobs=-1).fit(X)
    dists, _ = nn.kneighbors(X)
    r1, r2 = dists[:, 1], dists[:, 2]
    mu = r2 / (r1 + 1e-12)
    mu = mu[mu > 1.0]
    if len(mu) < 5:
        return float('nan')
    return float(len(mu) / np.sum(np.log(mu)))


# ── Forward pass + collection ─────────────────────────────────────────────────

def collect_from_text(model, tokenizer, text: str, id_to_zone: dict,
                      target_layers: list[int], device: torch.device,
                      min_pool: int = 2) -> dict[tuple, list]:
    """
    Run one forward pass on `text`. Return dict mapping (zone, layer) → list of
    residual stream vectors (numpy arrays, shape d_model).
    """
    ids = tokenizer(text, return_tensors='pt',
                    max_length=1024, truncation=True).input_ids
    ids = ids.to(device)

    with torch.no_grad():
        out = model(ids, output_hidden_states=True)

    # hidden_states: tuple of (1, seq_len, d_model) per layer (incl. embedding layer 0)
    # Move all to CPU immediately to free device memory
    hidden = [h[0].float().cpu().numpy() for h in out.hidden_states]
    token_ids = ids[0].cpu().tolist()

    vectors = defaultdict(list)
    for pos, tok_id in enumerate(token_ids):
        zone = id_to_zone.get(tok_id)
        if zone is None or zone not in ZONE_COLS:
            continue
        for L in target_layers:
            if L < len(hidden):
                vectors[(zone, L)].append(hidden[L][pos])

    return vectors


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',     default=None,
                        help='xpu / cuda / cpu (default: auto-detect)')
    parser.add_argument('--n',          type=int, default=None,
                        help='Max completions to process (default: all ~84)')
    parser.add_argument('--checkpoint', default='step143000')
    parser.add_argument('--layers',     nargs='+', type=int, default=None,
                        help='Layers to analyse (default: 0 1 2 3 4 5 6 = all for 70M)')
    parser.add_argument('--no-save',    action='store_true')
    parser.add_argument('--stats',      action='store_true',
                        help='Print per-text zone token counts')
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    print(f"Device: {device}", flush=True)

    # Load model
    ckpt_path = CKPT_DIR / args.checkpoint
    print(f"Loading Pythia-70M from {ckpt_path}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    model = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt_path),
        torch_dtype=torch.float16 if str(device) != 'cpu' else torch.float32,
        output_hidden_states=False,   # we set it per-call
    )
    model.eval()

    # Build zone map on CPU before moving model to device
    print("Building zone map...", flush=True)
    id_to_zone = build_zone_map(model, tokenizer)

    model = model.to(device)
    print(f"  Model on {device}", flush=True)

    # Determine layers to analyse
    n_layers = model.config.num_hidden_layers   # 6 for pythia-70m
    target_layers = args.layers if args.layers else list(range(n_layers + 1))
    print(f"  Layers: {target_layers}  (0=embedding, {n_layers}=final)", flush=True)

    # Collect texts
    texts = []
    for log_path in LOG_FILES:
        if not log_path.exists():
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

    # Collect residual stream vectors
    pool: dict[tuple, list] = defaultdict(list)
    t0 = time.perf_counter()

    for i, text in enumerate(texts):
        vecs = collect_from_text(model, tokenizer, text, id_to_zone,
                                 target_layers, device)
        if args.stats:
            zone_counts = defaultdict(int)
            for (zone, L), vs in vecs.items():
                if L == target_layers[0]:
                    zone_counts[zone] += len(vs)
            print(f"  [{i+1:3d}] " +
                  " ".join(f"{z}={zone_counts[z]}" for z in ZONE_COLS), flush=True)

        for key, vs in vecs.items():
            pool[key].extend(vs)

        if (i + 1) % 10 == 0 or (i + 1) == len(texts):
            elapsed = time.perf_counter() - t0
            print(f"  {i+1}/{len(texts)}  ({elapsed:.1f}s)", flush=True)

    # Report pool sizes at a representative layer
    mid_layer = target_layers[len(target_layers) // 2]
    print(f"\nPool sizes at layer {mid_layer}:")
    for z in ZONE_COLS:
        n = len(pool[(z, mid_layer)])
        print(f"  {z:10s}: {n}")

    # Compute TwoNN LID per zone per layer
    print(f"\nComputing TwoNN LID per (zone, layer)...", flush=True)
    results = {}
    for L in target_layers:
        results[L] = {}
        for z in ZONE_COLS:
            vecs = pool[(z, L)]
            if len(vecs) < 10:
                results[L][z] = float('nan')
                continue
            X = np.stack(vecs)
            results[L][z] = twonn_lid(X)

    # Print table
    print(f"\nTwoNN LID by zone × layer:")
    hdr = f"{'layer':>8s}" + "".join(f"{z:>12s}" for z in ZONE_COLS)
    print(hdr)
    for L in target_layers:
        label = f"L{L}{'(emb)' if L==0 else '(fin)' if L==n_layers else ''}"
        row = f"{label:>8s}"
        for z in ZONE_COLS:
            v = results[L].get(z, float('nan'))
            row += f"{v:>12.1f}" if not (v != v) else f"{'nan':>12s}"
        print(row)

    # Summary: Q3 vs Q1 at final layer
    final = n_layers
    q3_final = results[final].get('Q3', float('nan'))
    q1_final = results[final].get('Q1', float('nan'))
    int_final = results[final].get('interior', float('nan'))
    print(f"\nFinal layer (L{final}):")
    print(f"  Q3 LID = {q3_final:.1f}")
    print(f"  Q1 LID = {q1_final:.1f}")
    print(f"  interior LID = {int_final:.1f}")
    if not any(v != v for v in [q3_final, q1_final]):
        ratio = q3_final / q1_final if q1_final > 0 else float('nan')
        verdict = "CONFIRMED" if q3_final > q1_final else "FALSIFIED"
        print(f"  Q3/Q1 ratio = {ratio:.2f}  →  prediction {verdict}")

    if not args.no_save:
        out = {
            'device': str(device),
            'checkpoint': args.checkpoint,
            'n_texts': len(texts),
            'target_layers': target_layers,
            'pool_sizes': {z: len(pool[(z, mid_layer)]) for z in ZONE_COLS},
            'results': {str(L): {z: results[L].get(z) for z in ZONE_COLS}
                        for L in target_layers},
            'prediction': 'Q3_LID > Q1_LID at final layer',
        }
        label = f"n{args.n or 'all'}_{device}"
        out_path = OUT_DIR / f"residual_geometry_{label}.json"
        with open(out_path, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved → {out_path}", flush=True)


if __name__ == '__main__':
    main()
