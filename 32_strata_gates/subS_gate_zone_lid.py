#!/usr/bin/env python3
"""
subS_gate_zone_lid.py
Gate × zone × residual-stream LID on Pythia-70M.

Sub-R found (Pythia-160M, whitened): middle > interior > Q1/SW at all layers.
Middle-zone tokens (5-25% cross_dist) carry the highest residual-stream LID
throughout inference — they are the dynamically active stratum-boundary zone.

Sub-S asks: do gate events (H-peaks in Pythia-70M's own surprisal trace) concentrate
the LID elevation in the middle zone? If gates are stratum-transition events, then:
  gate × middle   should show higher LID than non-gate × middle
  gate × interior should NOT show the same elevation (interior gates are
                  within-stratum surprisals, not boundary crossings)
  gate × SW       might show a small bump (the joker is being invoked)

This is the first experiment combining dynamic gate detection with zone-resolved
residual-stream geometry on the same model and corpus.

Pre-registered predictions:
  PS1 (primary): LID(gate, middle) > LID(non-gate, middle) at L6 (final layer)
                 The gate × zone interaction is strongest in the middle zone.
                 Falsification: ratio ≤ 1.0 for middle zone at L6.

  PS2: The LID elevation at gate positions is zone-selective: the gate/non-gate
       ratio is larger in middle than in interior.
       Falsification: ratio_interior ≥ ratio_middle at L6.

  PS3: Absolute LID ordering at gate positions mirrors Sub-R:
       LID(gate, middle) > LID(gate, interior) > LID(gate, SW) at L6.
       Falsification: interior ≥ middle, or SW ≥ interior.

Gate detection: find_peaks on Pythia-70M teacher-forcing surprisal (same as
Sub-M run 2 and Sub-B), height ≥ 0.5 nats, prominence ≥ 0.3.

Whitening: per-layer z-score using the FULL layer distribution (all positions,
all zones, gate and non-gate pooled). Same method as Sub-R. Preserves relative
geometry within each layer.

Usage (from 32_strata_gates/ directory):
    python subS_gate_zone_lid.py
    python subS_gate_zone_lid.py --device cuda
    python subS_gate_zone_lid.py --n 5 --no-save   # quick test
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from scipy.signal import find_peaks
from sklearn.neighbors import NearestNeighbors
from transformers import AutoTokenizer, GPTNeoXForCausalLM

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT      = Path(__file__).parent
GEO_FILE  = ROOT / "results" / "token_geography_step143000.json"
CKPT_DIR  = ROOT / "checkpoints" / "pythia-70m" / "step143000"
OUT_DIR   = ROOT / "subS_gate_zone_lid" / "results"
LOG_FILES = [
    ROOT.parent.parent / "classify_compare_log.jsonl",
    ROOT.parent.parent / "classify_compare_flash_log.jsonl",
]

# Zone labels — SW = Q1+Q2+Q3+Q4 (aggregated for pool size); keep splits for reporting
ZONE_COLS   = ["Q1", "Q2", "Q3", "Q4", "middle", "interior"]
ZONE_AGG    = {"Q1": "SW", "Q2": "SW", "Q3": "SW", "Q4": "SW",
               "middle": "middle", "interior": "interior"}
AGG_ZONES   = ["SW", "middle", "interior"]

# Gate detection (same as Sub-M run 2 / Sub-A chess)
THETA_GATE  = 0.5      # minimum peak height (nats)
THETA_PROM  = 0.3      # minimum peak prominence
THETA_LOW   = 0.15     # post-peak H < this → T2 (resolved)
THETA_HIGH  = 0.40     # post-peak H > this → T1 (approach)
POST_WIN    = (5, 15)  # post-peak window for T1/T2 classification
MIN_POST    = 5

N_MAX_VEC   = 3000     # max vectors per (zone, gate_status, layer) for TwoNN
TWONN_K     = 4


# ── Device ────────────────────────────────────────────────────────────────────

def pick_device(requested):
    if requested:
        return torch.device(requested)
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


# ── Zone map (70M, same as Sub-N) ────────────────────────────────────────────

def build_zone_map(model, tokenizer):
    """Load Sub-I geography → Q1/Q2/Q3/Q4 by frequency within switchboard."""
    bos = tokenizer.bos_token_id or 0
    with torch.no_grad():
        lp = F.log_softmax(
            model.cpu()(torch.tensor([[bos]])).logits[0, -1, :], dim=-1
        ).numpy()
    fr = stats.rankdata(-lp)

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
    print(f"  Zone map: SW={sum(q_counts.values())} "
          f"(Q1={q_counts['Q1']} Q2={q_counts['Q2']} "
          f"Q3={q_counts['Q3']} Q4={q_counts['Q4']}) | "
          f"middle={sum(1 for r in records if r['zone']=='middle')} | "
          f"interior={sum(1 for r in records if r['zone']=='interior')}", flush=True)
    return id_to_zone


# ── Gate detection ────────────────────────────────────────────────────────────

def detect_gates(H):
    """Returns dict: pos → gate_type ('T1', 'T2', 'unclassified')."""
    peaks, _ = find_peaks(H, height=THETA_GATE, prominence=THETA_PROM)
    result = {}
    a, b = POST_WIN
    for pos in peaks:
        lo, hi = pos + a, pos + b
        if hi >= len(H) or (hi - lo) < MIN_POST:
            gate_type = 'unclassified'
        else:
            post_mean = float(np.mean(H[lo:hi]))
            if post_mean < THETA_LOW:
                gate_type = 'T2'
            elif post_mean > THETA_HIGH:
                gate_type = 'T1'
            else:
                gate_type = 'unclassified'
        result[int(pos)] = gate_type
    return result


# ── TwoNN ─────────────────────────────────────────────────────────────────────

def twonn_lid(X: np.ndarray) -> float:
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
    return float(valid.sum() / np.sum(np.log(r2[valid] / r1[valid])))


# ── Forward pass ──────────────────────────────────────────────────────────────

@torch.no_grad()
def process_text(model, tokenizer, text, id_to_zone, target_layers, device):
    """
    Returns dict: (agg_zone, gate_status, layer) → list of residual vectors.
    gate_status: 'gate' or 'nongate'
    """
    ids = tokenizer(text, return_tensors='pt',
                    max_length=1024, truncation=True).input_ids.to(device)
    out = model(ids, output_hidden_states=True)

    # Teacher-forcing surprisal H[t] = -log P(token_{t+1} | tokens_0..t)
    logits = out.logits[0].float()    # (T, V)
    lp     = F.log_softmax(logits, dim=-1)
    token_ids = ids[0].cpu().tolist()
    T = len(token_ids)
    H = np.zeros(T)
    for t in range(T - 1):
        H[t] = float(-lp[t, token_ids[t + 1]])

    gate_map = detect_gates(H)   # pos → gate_type
    hidden   = [h[0].float().cpu().numpy() for h in out.hidden_states]

    vectors = defaultdict(list)
    for pos in range(T):
        tok_id = token_ids[pos]
        fine_zone = id_to_zone.get(tok_id)
        if fine_zone is None:
            continue
        agg = ZONE_AGG.get(fine_zone, fine_zone)
        status = 'gate' if pos in gate_map else 'nongate'
        for L in target_layers:
            if L < len(hidden):
                vectors[(agg, status, L)].append(hidden[L][pos])

    return vectors, gate_map, H


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',  default=None)
    parser.add_argument('--n',       type=int, default=None)
    parser.add_argument('--no-save', action='store_true')
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    print(f"Device: {device}", flush=True)

    # Load model on CPU first (for zone map)
    print(f"Loading Pythia-70M from {CKPT_DIR}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR))
    model = GPTNeoXForCausalLM.from_pretrained(
        str(CKPT_DIR), torch_dtype=torch.float32, output_hidden_states=False
    ).eval()

    print("Building zone map...", flush=True)
    id_to_zone = build_zone_map(model, tokenizer)

    if str(device) != 'cpu':
        dtype = torch.float16 if 'cuda' in str(device) else torch.float32
        model = GPTNeoXForCausalLM.from_pretrained(
            str(CKPT_DIR), torch_dtype=dtype, output_hidden_states=False
        ).eval().to(device)
        print(f"  Model reloaded in {dtype} on {device}", flush=True)

    n_layers     = model.config.num_hidden_layers  # 6 for pythia-70m
    target_layers = list(range(n_layers + 1))      # 0..6

    # Load texts
    texts = []
    for log_path in LOG_FILES:
        if not log_path.exists():
            print(f"  WARNING: {log_path} not found", flush=True)
            continue
        with open(log_path) as f:
            for line in f:
                e = json.loads(line)
                r = e['responses'].get('gpt-4o')
                if r:
                    texts.append(e['prompt'] + r['text'])
    if args.n:
        texts = texts[:args.n]
    print(f"\nProcessing {len(texts)} texts...", flush=True)

    # Collect
    pool        = defaultdict(list)
    gate_counts = defaultdict(int)
    t0 = time.perf_counter()

    for i, text in enumerate(texts):
        vecs, gate_map, H = process_text(model, tokenizer, text,
                                         id_to_zone, target_layers, device)
        for key, vs in vecs.items():
            pool[key].extend(vs)
        for pos, gtype in gate_map.items():
            gate_counts[gtype] += 1

        if (i + 1) % 10 == 0 or (i + 1) == len(texts):
            print(f"  {i+1}/{len(texts)}  ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"\nGate event summary: {dict(gate_counts)}")

    # Pool sizes at mid-layer
    mid = target_layers[len(target_layers) // 2]
    print(f"\nPool sizes at layer {mid}:")
    header = f"  {'zone':10s}  {'gate':>6s}  {'nongate':>8s}"
    print(header)
    for z in AGG_ZONES:
        ng = len(pool[(z, 'gate',    mid)])
        nn = len(pool[(z, 'nongate', mid)])
        print(f"  {z:10s}  {ng:6d}  {nn:8d}")

    # Per-layer whitening + TwoNN
    print(f"\nComputing whitened TwoNN LID per (zone, gate_status, layer)...", flush=True)
    rng = np.random.default_rng(42)
    results = {}

    for L in target_layers:
        results[L] = {}
        # Fit whitening on ALL vectors at this layer (gate + nongate, all zones)
        all_vecs = []
        for z in AGG_ZONES:
            all_vecs.extend(pool[(z, 'gate',    L)])
            all_vecs.extend(pool[(z, 'nongate', L)])
        if len(all_vecs) < 100:
            for z in AGG_ZONES:
                results[L][z] = {'gate': float('nan'), 'nongate': float('nan'), 'ratio': float('nan')}
            continue

        arr = np.stack(all_vecs)
        mu  = arr.mean(axis=0, keepdims=True)
        sd  = np.maximum(arr.std(axis=0, keepdims=True), 1e-8)

        for z in AGG_ZONES:
            row = {}
            for status in ('gate', 'nongate'):
                vecs = pool[(z, status, L)]
                if len(vecs) < 10:
                    row[status] = float('nan')
                    continue
                X = (np.stack(vecs) - mu) / sd
                if len(X) > N_MAX_VEC:
                    idx = rng.choice(len(X), N_MAX_VEC, replace=False)
                    X = X[idx]
                row[status] = twonn_lid(X)
            g, ng = row.get('gate', float('nan')), row.get('nongate', float('nan'))
            row['ratio'] = g / ng if (g == g and ng == ng and ng > 0) else float('nan')
            results[L][z] = row

    # Print table: LID(gate) / LID(nongate) / ratio per zone per layer
    print(f"\nWhitened TwoNN LID (gate | nongate | ratio) by zone × layer:")
    for z in AGG_ZONES:
        print(f"\n  Zone: {z}")
        print(f"  {'layer':>8s}  {'LID_gate':>10s}  {'LID_nongate':>12s}  {'ratio':>7s}")
        for L in target_layers:
            row = results[L].get(z, {})
            g  = row.get('gate',    float('nan'))
            ng = row.get('nongate', float('nan'))
            r  = row.get('ratio',   float('nan'))
            label = f"L{L}{'(emb)' if L==0 else '(fin)' if L==n_layers else ''}"
            gf  = f"{g:.2f}"  if g  == g  else "nan"
            ngf = f"{ng:.2f}" if ng == ng else "nan"
            rf  = f"{r:.3f}"  if r  == r  else "nan"
            print(f"  {label:>8s}  {gf:>10s}  {ngf:>12s}  {rf:>7s}")

    # Prediction verdicts
    final = n_layers
    print(f"\nPrediction verdicts (final layer L{final}):")

    r_mid = results[final].get('middle', {}).get('ratio', float('nan'))
    r_int = results[final].get('interior', {}).get('ratio', float('nan'))
    r_sw  = results[final].get('SW',       {}).get('ratio', float('nan'))

    lid_gate_mid = results[final].get('middle',   {}).get('gate', float('nan'))
    lid_gate_int = results[final].get('interior', {}).get('gate', float('nan'))
    lid_gate_sw  = results[final].get('SW',       {}).get('gate', float('nan'))

    if r_mid == r_mid:
        v1 = 'CONFIRMED' if r_mid > 1.0 else 'NOT CONFIRMED'
        print(f"  PS1 (gate/nongate > 1.0 in middle zone): {v1}  ratio={r_mid:.3f}")

    if r_mid == r_mid and r_int == r_int:
        v2 = 'CONFIRMED' if r_mid > r_int else 'NOT CONFIRMED'
        print(f"  PS2 (ratio_middle > ratio_interior):      {v2}  "
              f"middle={r_mid:.3f}  interior={r_int:.3f}")

    if lid_gate_mid == lid_gate_mid and lid_gate_int == lid_gate_int and lid_gate_sw == lid_gate_sw:
        v3 = 'CONFIRMED' if lid_gate_mid > lid_gate_int > lid_gate_sw else 'NOT CONFIRMED'
        print(f"  PS3 (gate LID: middle > int > SW):        {v3}  "
              f"middle={lid_gate_mid:.2f}  int={lid_gate_int:.2f}  SW={lid_gate_sw:.2f}")

    if not args.no_save:
        out = {
            'model': 'pythia-70m', 'checkpoint': 'step143000',
            'device': str(device), 'n_texts': len(texts),
            'n_layers': n_layers,
            'whitening': 'per-layer z-score on full-layer distribution',
            'gate_counts': dict(gate_counts),
            'pool_sizes': {
                f"{z}_{s}": len(pool[(z, s, mid)])
                for z in AGG_ZONES for s in ('gate', 'nongate')
            },
            'results': {str(L): {
                z: results[L].get(z, {}) for z in AGG_ZONES
            } for L in target_layers},
        }
        label = f"n{args.n or 'all'}_{str(device).replace(':','')}"
        out_path = OUT_DIR / f"subS_{label}.json"
        with open(out_path, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved → {out_path}", flush=True)


if __name__ == '__main__':
    main()
