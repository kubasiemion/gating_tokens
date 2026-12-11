#!/usr/bin/env python3
"""
subT_checkpoint_lid_sweep.py
Gate × zone × residual-stream LID across training checkpoints (Pythia-70M).

Core question: does the gate/non-gate LID compression signature emerge during training?

At step0 (random init), gate and non-gate tokens should have equal LID in the
residual stream — no fold, no compression signal. If the fold hypothesis is right,
by step4000 (crease geometry established) the gate tokens should show lower LID than
non-gate tokens in the SW zone — the forward-pass signature of the fold being used.

Primary observable: gate/non-gate LID ratio at L6, per zone, per checkpoint.
Expected under fold hypothesis:
  step0     — ratio ≈ 1.0 (no fold, no signal)
  step4000  — ratio < 1.0 (fold established, gate crossings compressed)
  step143000 — ratio < 1.0 (confirmed by Sub-S: SW=0.810, mid=0.810, int=0.764)

Secondary: does the SW gate-concentration effect (42.5% vs 23% in Sub-S) also emerge
during training, or is it there from the start?

Fixed zone map: Sub-I token_geography_step143000.json — same token populations at
every checkpoint, so we're asking "do tokens that end up as boundary/interior tokens
show different compression signatures at different training stages?"

Whitening: per-layer z-score on full-layer distribution (gate + non-gate, all zones),
computed fresh for each checkpoint. Preserves relative geometry within each layer.

Usage (from 32_strata_gates/ directory):
    python subT_checkpoint_lid_sweep.py
    python subT_checkpoint_lid_sweep.py --device cuda
    python subT_checkpoint_lid_sweep.py --checkpoints step0 step4000 step143000
    python subT_checkpoint_lid_sweep.py --n 5 --no-save   # quick test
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
from transformers import GPTNeoXForCausalLM

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT      = Path(__file__).parent
GEO_FILE  = ROOT / "results" / "token_geography_step143000.json"
CKPT_BASE = ROOT / "checkpoints" / "pythia-70m"
OUT_DIR   = ROOT / "subT_checkpoint_lid_sweep" / "results"
LOG_FILES = [
    ROOT.parent.parent / "classify_compare_log.jsonl",
    ROOT.parent.parent / "classify_compare_flash_log.jsonl",
]

DEFAULT_STEPS = ["step0", "step64", "step1000", "step4000", "step143000"]

AGG_ZONES  = ["SW", "middle", "interior"]
ZONE_AGG   = {"Q1": "SW", "Q2": "SW", "Q3": "SW", "Q4": "SW",
               "middle": "middle", "interior": "interior"}

# Gate detection — same as Sub-S / Sub-M
THETA_GATE = 0.5
THETA_PROM = 0.3
THETA_LOW  = 0.15
THETA_HIGH = 0.40
POST_WIN   = (5, 15)
MIN_POST   = 5

N_MAX_VEC  = 3000
TWONN_K    = 4


# ── Device ────────────────────────────────────────────────────────────────────

def pick_device(requested):
    if requested:
        return torch.device(requested)
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


# ── Zone map (fixed from Sub-I step143000) ────────────────────────────────────

def load_zone_map(model_cpu, tokenizer):
    """Load Sub-I geography → Q1/Q2/Q3/Q4 by frequency, aggregate to SW/middle/interior."""
    bos = tokenizer.bos_token_id or 0
    with torch.no_grad():
        lp = F.log_softmax(
            model_cpu(torch.tensor([[bos]])).logits[0, -1, :], dim=-1
        ).numpy()
    freq_rank = stats.rankdata(-lp)

    with open(GEO_FILE) as f:
        records = json.load(f)

    sw = [r for r in records if r['zone'] == 'switchboard']
    sw_sorted = sorted(sw, key=lambda r: freq_rank[r['id']])
    n = len(sw_sorted)
    q = n // 4
    quartile = {
        r['id']: ('Q1' if i < q else 'Q2' if i < 2*q else 'Q3' if i < 3*q else 'Q4')
        for i, r in enumerate(sw_sorted)
    }

    id_to_zone = {}
    for r in records:
        z = quartile.get(r['id'], r['zone']) if r['zone'] == 'switchboard' else r['zone']
        id_to_zone[r['id']] = z

    counts = {z: sum(1 for v in id_to_zone.values() if v == z)
              for z in ['Q1','Q2','Q3','Q4','middle','interior']}
    sw_n = sum(counts[q] for q in ['Q1','Q2','Q3','Q4'])
    print(f"  Zone map: SW={sw_n} middle={counts['middle']} interior={counts['interior']}",
          flush=True)
    return id_to_zone


# ── Gate detection ─────────────────────────────────────────────────────────────

def detect_gates(H):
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
    ids = tokenizer(text, return_tensors='pt',
                    max_length=1024, truncation=True).input_ids.to(device)
    out = model(ids, output_hidden_states=True)

    logits    = out.logits[0].float()
    lp        = F.log_softmax(logits, dim=-1)
    token_ids = ids[0].cpu().tolist()
    T         = len(token_ids)
    H         = np.zeros(T)
    for t in range(T - 1):
        H[t] = float(-lp[t, token_ids[t + 1]])

    gate_map = detect_gates(H)
    hidden   = [h[0].float().cpu().numpy() for h in out.hidden_states]

    vectors = defaultdict(list)
    for pos in range(T):
        tok_id = token_ids[pos]
        fine   = id_to_zone.get(tok_id)
        if fine is None:
            continue
        agg    = ZONE_AGG.get(fine, fine)
        status = 'gate' if pos in gate_map else 'nongate'
        for L in target_layers:
            if L < len(hidden):
                vectors[(agg, status, L)].append(hidden[L][pos])

    return vectors, gate_map


# ── Single checkpoint analysis ────────────────────────────────────────────────

def analyse_checkpoint(ckpt_path, tokenizer, id_to_zone, texts, device, step_name):
    print(f"\n{'='*60}", flush=True)
    print(f"Checkpoint: {step_name}  ({ckpt_path})", flush=True)

    dtype = torch.float16 if 'cuda' in str(device) else torch.float32
    model = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt_path), torch_dtype=dtype, output_hidden_states=False
    ).eval().to(device)

    n_layers      = model.config.num_hidden_layers   # 6 for pythia-70m
    target_layers = list(range(n_layers + 1))        # 0..6

    pool        = defaultdict(list)
    gate_counts = defaultdict(int)
    t0          = time.perf_counter()

    for i, text in enumerate(texts):
        vecs, gate_map = process_text(model, tokenizer, text, id_to_zone,
                                      target_layers, device)
        for key, vs in vecs.items():
            pool[key].extend(vs)
        for gtype in gate_map.values():
            gate_counts[gtype] += 1
        if (i + 1) % 20 == 0 or (i + 1) == len(texts):
            print(f"  {i+1}/{len(texts)}  ({time.perf_counter()-t0:.1f}s)", flush=True)

    del model
    if 'cuda' in str(device):
        torch.cuda.empty_cache()

    # Gate fraction per zone at mid-layer
    mid = target_layers[len(target_layers) // 2]
    print(f"\n  Gate events: {dict(gate_counts)}")
    print(f"  Pool sizes at L{mid}: " +
          " | ".join(f"{z} g={len(pool[(z,'gate',mid)])} ng={len(pool[(z,'nongate',mid)])}"
                     for z in AGG_ZONES), flush=True)

    # Per-layer whitening + TwoNN
    rng     = np.random.default_rng(42)
    results = {}
    for L in target_layers:
        results[L] = {}
        all_vecs = []
        for z in AGG_ZONES:
            all_vecs.extend(pool[(z, 'gate',    L)])
            all_vecs.extend(pool[(z, 'nongate', L)])
        if len(all_vecs) < 100:
            for z in AGG_ZONES:
                results[L][z] = {'gate': float('nan'), 'nongate': float('nan'),
                                 'ratio': float('nan')}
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
                    X   = X[idx]
                row[status] = twonn_lid(X)
            g  = row.get('gate',    float('nan'))
            ng = row.get('nongate', float('nan'))
            row['ratio'] = g / ng if (g == g and ng == ng and ng > 0) else float('nan')
            results[L][z] = row

    # Print L6 summary
    final = n_layers
    print(f"\n  L{final} ratios (gate/nongate):  " +
          "  ".join(f"{z}={results[final][z].get('ratio', float('nan')):.3f}"
                    for z in AGG_ZONES), flush=True)

    # Gate concentration: SW gate fraction vs others
    sw_g  = len(pool[('SW',       'gate',    mid)])
    sw_ng = len(pool[('SW',       'nongate', mid)])
    mid_g = len(pool[('middle',   'gate',    mid)])
    mid_ng= len(pool[('middle',   'nongate', mid)])
    int_g = len(pool[('interior', 'gate',    mid)])
    int_ng= len(pool[('interior', 'nongate', mid)])
    sw_frac  = sw_g  / max(1, sw_g  + sw_ng)
    mid_frac = mid_g / max(1, mid_g + mid_ng)
    int_frac = int_g / max(1, int_g + int_ng)
    print(f"  Gate fraction:  SW={sw_frac:.3f}  middle={mid_frac:.3f}  "
          f"interior={int_frac:.3f}", flush=True)

    return {
        'step': step_name,
        'n_texts': len(texts),
        'n_layers': n_layers,
        'gate_counts': dict(gate_counts),
        'gate_frac': {'SW': sw_frac, 'middle': mid_frac, 'interior': int_frac},
        'pool_sizes': {f"{z}_{s}": len(pool[(z, s, mid)])
                       for z in AGG_ZONES for s in ('gate', 'nongate')},
        'results': {str(L): {z: results[L].get(z, {}) for z in AGG_ZONES}
                    for L in target_layers},
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',      default=None)
    parser.add_argument('--checkpoints', nargs='+', default=DEFAULT_STEPS,
                        help='Step names to run, e.g. step0 step4000 step143000')
    parser.add_argument('--n',           type=int, default=None,
                        help='Max texts to process (default: all ~84)')
    parser.add_argument('--no-save',     action='store_true')
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    print(f"Device: {device}", flush=True)

    # Verify checkpoints exist
    ckpts = []
    for step in args.checkpoints:
        p = CKPT_BASE / step
        if not (p / 'model.safetensors').exists():
            print(f"  SKIP {step}: no model.safetensors at {p}")
            continue
        ckpts.append((step, p))
    if not ckpts:
        print("No checkpoints found. Download with download_pythia.py.")
        return
    print(f"Checkpoints to run: {[s for s, _ in ckpts]}", flush=True)

    # Load tokenizer from any available checkpoint
    from transformers import AutoTokenizer
    tok_path = ckpts[0][1]
    tokenizer = AutoTokenizer.from_pretrained(str(tok_path))

    # Load texts
    texts = []
    for log_path in LOG_FILES:
        if not log_path.exists():
            print(f"  WARNING: {log_path} not found")
            continue
        with open(log_path) as f:
            for line in f:
                e = json.loads(line)
                r = e['responses'].get('gpt-4o')
                if r:
                    texts.append(e['prompt'] + r['text'])
    if args.n:
        texts = texts[:args.n]
    print(f"Texts: {len(texts)}", flush=True)

    # Build zone map using step143000 model on CPU (for BOS forward pass)
    print("\nBuilding zone map from step143000...", flush=True)
    step143_path = CKPT_BASE / "step143000"
    if not (step143_path / 'model.safetensors').exists():
        print("ERROR: step143000 weights needed for zone map BOS pass")
        return
    zone_model = GPTNeoXForCausalLM.from_pretrained(
        str(step143_path), torch_dtype=torch.float32, output_hidden_states=False
    ).eval()
    id_to_zone = load_zone_map(zone_model, tokenizer)
    del zone_model

    # Run each checkpoint
    all_results = {}
    for step_name, ckpt_path in ckpts:
        res = analyse_checkpoint(ckpt_path, tokenizer, id_to_zone,
                                 texts, device, step_name)
        all_results[step_name] = res

        if not args.no_save:
            out = OUT_DIR / f"subT_{step_name}.json"
            with open(out, 'w') as f:
                json.dump(res, f, indent=2)
            print(f"  Saved → {out}", flush=True)

    # Summary table
    n_layers = next(iter(all_results.values()))['n_layers']
    final    = str(n_layers)

    print(f"\n{'='*70}")
    print(f"Summary — gate/non-gate LID ratio at L{n_layers} (primary: SW)")
    print(f"  {'step':12s}  {'SW_ratio':>10s}  {'mid_ratio':>10s}  "
          f"{'int_ratio':>10s}  {'SW_gatefrac':>12s}")
    print(f"  {'-'*12}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*12}")
    for step_name, res in all_results.items():
        r = res['results'].get(final, {})
        sw  = r.get('SW',       {}).get('ratio', float('nan'))
        mid = r.get('middle',   {}).get('ratio', float('nan'))
        int_= r.get('interior', {}).get('ratio', float('nan'))
        gf  = res['gate_frac'].get('SW', float('nan'))
        print(f"  {step_name:12s}  {sw:>10.3f}  {mid:>10.3f}  {int_:>10.3f}  {gf:>12.3f}")

    print(f"\nFold hypothesis: ratio should drop from ~1.0 (step0) to <1.0 (step4000+)")
    print(f"SW gate concentration should also emerge (step0 ≈ other zones, step4000+ elevated)")

    if not args.no_save:
        combined = OUT_DIR / "subT_all_checkpoints.json"
        with open(combined, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\nCombined → {combined}")


if __name__ == '__main__':
    main()
