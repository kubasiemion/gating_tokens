#!/usr/bin/env python3
"""
subO_ollivier_ricci.py — Ollivier-Ricci curvature of the residual stream by zone and layer.

Question: Is the residual stream more negatively curved at switchboard positions than at
interior positions, and does this curvature structure persist through the forward pass?

Pre-registered predictions:
  1. κ(interior) > 0      — locally sphere-like within strata (neighbours point together)
  2. κ(Q1) < κ(interior)  — switchboard more negatively curved (neighbours diverge)
  3. κ(Q2) < κ(Q1)        — consistent with Q2 having higher LID in Sub-N
  4. Curvature is not purely a static embedding property: the κ ordering holds at
     late layers (L4, L6), not just at L0

Falsification: κ(Q1) ≥ κ(interior) at the final layer.

Method: Ollivier-Ricci curvature (Ollivier 2009) on the kNN graph of the residual stream
point cloud at each layer. For edge (u,v):
  κ(u,v) = 1 − W₁(μᵤ, μᵥ) / d(u,v)
where μᵤ = lazy random walk distribution centred on u (α on self, (1-α)/k on neighbours),
W₁ = Wasserstein-1 distance, d(u,v) = Euclidean distance.

W₁ computed via linear programme (scipy HiGHS). Support size ≤ 2 + 2k points.
Uses POT library if installed (faster), scipy LP otherwise.

Usage:
  python subO_ollivier_ricci.py                         # full run (84 texts)
  python subO_ollivier_ricci.py --n 5 --no-save         # 5-text test
  python subO_ollivier_ricci.py --layers 0 6            # embedding and final only
  python subO_ollivier_ricci.py --device xpu            # Arc 140T
  python subO_ollivier_ricci.py --max-sample 400 --k 8  # higher precision
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from scipy.optimize import linprog
from sklearn.neighbors import NearestNeighbors
from transformers import AutoTokenizer, GPTNeoXForCausalLM

try:
    import ot as _ot
    _HAS_OT = True
except ImportError:
    _HAS_OT = False

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT     = Path(__file__).parent
GEO_FILE = ROOT / "results" / "token_geography_step143000.json"
CKPT_DIR = ROOT / "checkpoints" / "pythia-70m"
LOG_FILES = [
    ROOT.parent.parent / "classify_compare_log.jsonl",
    ROOT.parent.parent / "classify_compare_flash_log.jsonl",
]
OUT_DIR  = ROOT / "subO_ollivier_ricci" / "results"

ZONE_COLS    = ["Q1", "Q2", "Q3", "Q4", "middle", "interior"]
REPORT_ZONES = ["Q1", "Q2", "middle", "interior"]  # Q3/Q4 too rare in this corpus


# ── Device ────────────────────────────────────────────────────────────────────

def pick_device(requested):
    if requested:
        return torch.device(requested)
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


# ── Zone map ─────────────────────────────────────────────────────────────────

def build_zone_map(model, tokenizer):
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
    print(f"  Zone map: {len(sw)} switchboard | " +
          " ".join(f"{z}={sum(1 for v in quartile.values() if v==z)}"
                   for z in ['Q1','Q2','Q3','Q4']), flush=True)
    return id_to_zone


# ── Vector collection ─────────────────────────────────────────────────────────

def collect_from_text(model, tokenizer, text, id_to_zone, target_layers, device):
    ids = tokenizer(text, return_tensors='pt',
                    max_length=1024, truncation=True).input_ids.to(device)
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
    hidden     = [h[0].float().cpu().numpy() for h in out.hidden_states]
    token_ids  = ids[0].cpu().tolist()
    vectors    = defaultdict(list)
    for pos, tok_id in enumerate(token_ids):
        zone = id_to_zone.get(tok_id)
        if zone is None or zone not in ZONE_COLS:
            continue
        for L in target_layers:
            if L < len(hidden):
                vectors[(zone, L)].append(hidden[L][pos])
    return vectors


# ── Wasserstein-1 ─────────────────────────────────────────────────────────────

def _w1_pot(a, b, C):
    return float(_ot.emd2(a.astype(np.float64), b.astype(np.float64),
                           C.astype(np.float64)))

def _w1_lp(a, b, C):
    m, n = len(a), len(b)
    c_flat  = C.flatten()
    A_rows  = np.zeros((m, m * n))
    for i in range(m):
        A_rows[i, i*n:(i+1)*n] = 1.0
    A_cols  = np.zeros((n, m * n))
    for j in range(n):
        A_cols[j, j::n] = 1.0
    A_eq    = np.vstack([A_rows, A_cols])
    b_eq    = np.concatenate([a, b])
    res     = linprog(c_flat, A_eq=A_eq, b_eq=b_eq,
                      bounds=[(0, None)] * (m * n), method='highs')
    return float(res.fun)

def wasserstein1(a, b, C):
    """W₁(a, b) with ground metric C. Both a, b are probability vectors."""
    if _HAS_OT:
        return _w1_pot(a, b, C)
    return _w1_lp(a, b, C)


# ── Ollivier-Ricci ────────────────────────────────────────────────────────────

def ollivier_ricci(X: np.ndarray, k: int = 6, alpha: float = 0.5) -> np.ndarray:
    """
    Ollivier-Ricci curvature for every directed edge in the kNN graph of X.

    X      : (n, d) float32 array
    k      : neighbours per node
    alpha  : idle mass on self  (lazy random walk; 0 = pure neighbour walk)

    Returns array of κ values, one per edge.
    """
    n = len(X)
    if n < k + 2:
        return np.array([float('nan')])

    nn                = NearestNeighbors(n_neighbors=k + 1, algorithm='auto').fit(X)
    dists_all, idx_all = nn.kneighbors(X)
    # dists_all[:, 0] == 0 (self), idx_all[:, 0] == self index

    kappas = []
    for u in range(n):
        N_u   = idx_all[u, 1:k+1]          # k neighbours of u

        for j in range(1, k + 1):
            v   = idx_all[u, j]
            duv = dists_all[u, j]
            if duv < 1e-10:
                continue

            N_v     = idx_all[v, 1:k+1]    # k neighbours of v

            # Union of support (all points involved)
            support = list({u, v} | set(N_u.tolist()) | set(N_v.tolist()))
            s_map   = {s: i for i, s in enumerate(support)}
            S_pts   = X[support]

            # Ground metric: Euclidean on the support
            C = np.linalg.norm(S_pts[:, None, :] - S_pts[None, :, :], axis=2)

            # Lazy random walk distributions
            m_s   = len(support)
            mu_u  = np.zeros(m_s)
            mu_u[s_map[u]] = alpha
            for nu in N_u:
                mu_u[s_map[nu]] += (1.0 - alpha) / k

            mu_v  = np.zeros(m_s)
            mu_v[s_map[v]] = alpha
            for nv in N_v:
                mu_v[s_map[nv]] += (1.0 - alpha) / k

            W1 = wasserstein1(mu_u, mu_v, C)
            kappas.append(1.0 - W1 / duv)

    return np.array(kappas)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',     default=None)
    parser.add_argument('--n',          type=int,   default=None,
                        help='Max texts (default: all ~84)')
    parser.add_argument('--checkpoint', default='step143000')
    parser.add_argument('--layers',     nargs='+',  type=int,
                        default=[0, 2, 4, 6],
                        help='Layers to analyse (default: 0 2 4 6)')
    parser.add_argument('--k',          type=int,   default=6,
                        help='kNN neighbours for curvature (default: 6)')
    parser.add_argument('--alpha',      type=float, default=0.5,
                        help='Lazy-walk self-mass (default: 0.5)')
    parser.add_argument('--max-sample', type=int,   default=200,
                        help='Max vectors per (zone, layer) for curvature (default: 200)')
    parser.add_argument('--seed',       type=int,   default=42)
    parser.add_argument('--no-save',    action='store_true')
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng    = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    backend = 'POT' if _HAS_OT else 'scipy-LP'
    print(f"Device: {device}  |  W₁ backend: {backend}", flush=True)

    # ── Load model ──
    ckpt_path = CKPT_DIR / args.checkpoint
    print(f"Loading Pythia-70M from {ckpt_path}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    model     = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt_path),
        torch_dtype=torch.float16 if str(device) != 'cpu' else torch.float32,
    )
    model.eval()

    print("Building zone map...", flush=True)
    id_to_zone = build_zone_map(model, tokenizer)
    model      = model.to(device)

    n_layers      = model.config.num_hidden_layers
    target_layers = [L for L in args.layers if L <= n_layers]
    print(f"  Layers: {target_layers}  (k={args.k}, α={args.alpha})", flush=True)

    # ── Collect texts ──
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
    print(f"\nCollecting residual stream from {len(texts)} texts...", flush=True)

    # ── Forward passes ──
    pool = defaultdict(list)
    t0   = time.perf_counter()
    for i, text in enumerate(texts):
        vecs = collect_from_text(model, tokenizer, text, id_to_zone,
                                 target_layers, device)
        for key, vs in vecs.items():
            pool[key].extend(vs)
        if (i + 1) % 20 == 0 or (i + 1) == len(texts):
            print(f"  {i+1}/{len(texts)}  ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Pool size report
    mid_L = target_layers[len(target_layers) // 2]
    print(f"\nPool sizes at L{mid_L}:")
    for z in REPORT_ZONES:
        print(f"  {z:10s}: {len(pool[(z, mid_L)])}")

    # ── Curvature computation ──
    print(f"\nComputing Ollivier-Ricci κ (max_sample={args.max_sample} per group)...",
          flush=True)
    results = {}
    for L in target_layers:
        results[L] = {}
        for z in REPORT_ZONES:
            vecs = pool[(z, L)]
            n_raw = len(vecs)
            if n_raw < args.k + 2:
                results[L][z] = dict(n_pts=n_raw, n_edges=0,
                                     mean=float('nan'), median=float('nan'),
                                     std=float('nan'), p25=float('nan'), p75=float('nan'))
                print(f"  L{L} {z:10s}: n={n_raw} (too few)", flush=True)
                continue

            # Subsample
            n_pts = min(n_raw, args.max_sample)
            sel   = rng.choice(n_raw, n_pts, replace=False)
            X     = np.stack([vecs[i] for i in sel]).astype(np.float32)

            t_start = time.perf_counter()
            kappas  = ollivier_ricci(X, k=args.k, alpha=args.alpha)
            kappas  = kappas[np.isfinite(kappas)]
            elapsed = time.perf_counter() - t_start

            res = dict(
                n_pts   = n_pts,
                n_edges = len(kappas),
                mean    = float(np.mean(kappas)),
                median  = float(np.median(kappas)),
                std     = float(np.std(kappas)),
                p25     = float(np.percentile(kappas, 25)),
                p75     = float(np.percentile(kappas, 75)),
            )
            results[L][z] = res
            print(f"  L{L} {z:10s}: n_edges={len(kappas):5d}  "
                  f"κ_mean={res['mean']:+.3f}  κ_med={res['median']:+.3f}  "
                  f"[{res['p25']:+.2f}, {res['p75']:+.2f}]  ({elapsed:.1f}s)",
                  flush=True)

    # ── Print summary table ──
    print(f"\nOllivier-Ricci mean κ by zone × layer:")
    hdr = f"{'layer':>8}" + "".join(f"{z:>12}" for z in REPORT_ZONES)
    print(hdr)
    for L in target_layers:
        label = f"L{L}{'(emb)' if L==0 else '(fin)' if L==n_layers else ''}"
        row   = f"{label:>8}"
        for z in REPORT_ZONES:
            v = results[L][z].get('mean', float('nan'))
            row += f"{v:>+12.3f}" if v == v else f"{'—':>12}"
        print(row)

    # ── Verdict ──
    final_L  = target_layers[-1]
    kq1      = results[final_L].get('Q1',      {}).get('mean', float('nan'))
    kq2      = results[final_L].get('Q2',      {}).get('mean', float('nan'))
    k_int    = results[final_L].get('interior',{}).get('mean', float('nan'))
    k_mid    = results[final_L].get('middle',  {}).get('mean', float('nan'))

    print(f"\nFinal layer L{final_L}:")
    for z, v in [('Q1', kq1), ('Q2', kq2), ('middle', k_mid), ('interior', k_int)]:
        print(f"  κ({z:10s}) = {v:+.3f}" if v == v else f"  κ({z:10s}) = —")

    if all(v == v for v in [kq1, k_int]):
        v1 = "CONFIRMED" if kq1  < k_int else "FALSIFIED"
        print(f"\n  Prediction 2 (κ Q1 < κ interior): {v1}")
    if all(v == v for v in [kq2, kq1]):
        v3 = "CONFIRMED" if kq2  < kq1  else "FALSIFIED"
        print(f"  Prediction 3 (κ Q2 < κ Q1):       {v3}")
    if all(v == v for v in [k_int]):
        v0 = "CONFIRMED" if k_int > 0   else "FALSIFIED"
        print(f"  Prediction 1 (κ interior > 0):     {v0}")

    # ── Save ──
    if not args.no_save:
        out = {
            'device': str(device), 'w1_backend': backend,
            'checkpoint': args.checkpoint, 'n_texts': len(texts),
            'k': args.k, 'alpha': args.alpha, 'max_sample': args.max_sample,
            'target_layers': target_layers, 'results': results,
        }
        label    = f"n{args.n or 'all'}_k{args.k}_s{args.max_sample}_{device}"
        out_path = OUT_DIR / f"ollivier_ricci_{label}.json"
        with open(out_path, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved → {out_path}", flush=True)


if __name__ == '__main__':
    main()
