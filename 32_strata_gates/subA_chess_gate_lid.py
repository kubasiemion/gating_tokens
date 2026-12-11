#!/usr/bin/env python3
"""
subA_chess_gate_lid.py
Gate-stratum anatomy: are residual-stream LIDs higher at gate tokens than non-gate tokens?

Hypothesis: gate events are stratum transitions — the model spans multiple constraint
subspaces simultaneously, so local intrinsic dimension is elevated at gate positions.

Method:
  - Load chess model checkpoint(s) from runs/r01_gpt7m_moves/checkpoints/
  - Run N_GAMES games through the model; extract H traces + residual streams
  - Detect gate peaks in H (same find_peaks approach as Sub-M/Sub-Q)
  - For each layer: collect residual vectors at gate positions and non-gate positions
  - TwoNN LID on each group (normalized — direction only, strips depth confound)
  - Report LID(gate) vs LID(non-gate) per layer × checkpoint

LOG_VOCAB for chess = log(1458) ≈ 7.29, NOT the default 11.5. Gate thresholds
(THETA_GATE, THETA_LOW, THETA_HIGH) are in absolute entropy nats — no rescaling needed.

Usage (from 32_strata_gates/ directory):
    python subA_chess_gate_lid.py
    python subA_chess_gate_lid.py --chess-dir /home/kuba/claude/chess
    python subA_chess_gate_lid.py --n-games 300 --checkpoints best epoch_020
"""

import argparse, json, sys, os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import find_peaks
from sklearn.neighbors import NearestNeighbors

# ── Defaults ──────────────────────────────────────────────────────────────────

CHESS_DIR    = Path("/home/kuba/claude/chess")
RUN_DIR      = "runs/r01_gpt7m_moves"
CKPT_NAMES   = ["epoch_005.pt", "epoch_010.pt", "epoch_015.pt",
                 "epoch_020.pt", "best.pt"]

N_GAMES      = 200          # games to run forward passes on (test split)
N_MAX_VEC    = 2000         # max vectors per (group, layer) for TwoNN
TWONN_K      = 3            # NearestNeighbors k for TwoNN

# Gate detection — same family as Sub-M; chess vocab is smaller so H ceiling ~7.3
THETA_GATE   = 0.5          # minimum peak height (nats)
THETA_PROM   = 0.3          # minimum peak prominence
THETA_LOW    = 0.15         # post-peak mean H < this → T2 (resolved)
THETA_HIGH   = 0.40         # post-peak mean H > this → T1 (approach)
POST_WIN     = (5, 15)      # post-peak window for T1/T2 classification
MIN_POST     = 5            # require at least this many tokens after peak


# ── TwoNN ─────────────────────────────────────────────────────────────────────

def twonn_lid(X: np.ndarray, k: int = TWONN_K) -> float:
    """TwoNN intrinsic dimension estimate. Normalises each row first."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    Xn = X / norms
    if len(Xn) < k + 2:
        return float('nan')
    nn = NearestNeighbors(n_neighbors=k + 1, metric='euclidean', algorithm='auto')
    nn.fit(Xn)
    dists, _ = nn.kneighbors(Xn)
    r1 = dists[:, 1]
    r2 = dists[:, 2]
    valid = (r1 > 1e-10) & (r2 > r1)
    if valid.sum() < 5:
        return float('nan')
    mu = r2[valid] / r1[valid]
    return float(len(mu) / np.sum(np.log(mu)))


# ── Gate detection ────────────────────────────────────────────────────────────

def detect_gates(H: np.ndarray):
    """Returns list of (pos, gate_type) for all H peaks above threshold."""
    peaks, _ = find_peaks(H, height=THETA_GATE, prominence=THETA_PROM)
    events = []
    a, b = POST_WIN
    for pos in peaks:
        lo, hi = pos + a, pos + b
        if hi >= len(H):
            gate_type = 'unclassified'
        else:
            post_mean = float(np.mean(H[lo:hi]))
            if post_mean < THETA_LOW:
                gate_type = 'T2'
            elif post_mean > THETA_HIGH:
                gate_type = 'T1'
            else:
                gate_type = 'unclassified'
        events.append((int(pos), gate_type))
    return events


# ── Forward pass ──────────────────────────────────────────────────────────────

@torch.no_grad()
def run_games(model, game_ids: list, device: torch.device):
    """
    Returns list of dicts:
      {tokens, H, residuals}
      H: (T,) surprisal at each position
      residuals: list of (T, d_model) arrays, one per layer (incl. embed layer)
    """
    model.eval()
    results = []
    for ids in game_ids:
        t = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)  # (1, T)
        logits, internals = model(t)  # logits: (1, T, V)
        lp = F.log_softmax(logits[0], dim=-1)  # (T, V)
        # H[t] = surprisal of the token that actually appeared at t+1
        # (teacher forcing: token t predicts token t+1)
        T = len(ids)
        H = np.zeros(T, dtype=float)
        for t_pos in range(T - 1):
            true_tok = ids[t_pos + 1]
            H[t_pos] = float(-lp[t_pos, true_tok])
        # last position: can't predict, leave H=0
        residuals = [r[0].cpu().float().numpy() for r in internals['residuals']]
        results.append({'tokens': ids, 'H': H, 'residuals': residuals})
    return results


# ── Analysis ──────────────────────────────────────────────────────────────────

def analyse_checkpoint(ckpt_path: Path, chess_dir: Path, device: torch.device,
                       game_ids: list):
    """Load checkpoint, collect gate/non-gate residuals, run TwoNN per layer."""
    sys.path.insert(0, str(chess_dir))
    from model.arch import GPT, GPTConfig

    ckpt = torch.load(str(ckpt_path), map_location=device)
    cfg  = GPTConfig()
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    epoch = ckpt.get('epoch', '?')
    print(f"  Loaded epoch={epoch}  val_ppl={np.exp(ckpt.get('val_loss', 0)):.1f}",
          flush=True)

    traces = run_games(model, game_ids, device)
    n_layers = len(traces[0]['residuals'])  # 7: embed + 6 blocks

    # Collect gate and non-gate residual vectors per layer
    gate_vecs   = [[] for _ in range(n_layers)]
    nongate_vecs = [[] for _ in range(n_layers)]
    gate_H       = []
    nongate_H    = []
    n_gates = n_nongates = 0

    for trace in traces:
        H    = trace['H']
        res  = trace['residuals']   # list of (T, 256)
        T    = len(H)
        gate_positions = set(pos for pos, _ in detect_gates(H))

        for pos in range(T):
            if pos in gate_positions:
                for layer in range(n_layers):
                    gate_vecs[layer].append(res[layer][pos])
                gate_H.append(H[pos])
                n_gates += 1
            else:
                for layer in range(n_layers):
                    nongate_vecs[layer].append(res[layer][pos])
                nongate_H.append(H[pos])
                n_nongates += 1

    gate_frac = n_gates / max(1, n_gates + n_nongates)
    print(f"  Gates: {n_gates}  non-gates: {n_nongates}  "
          f"gate_frac={gate_frac:.3f}", flush=True)

    # TwoNN per layer
    results_by_layer = {}
    for layer in range(n_layers):
        G = np.array(gate_vecs[layer])
        N = np.array(nongate_vecs[layer])

        # Subsample non-gate to N_MAX_VEC (preserve gate pool size, up to cap)
        rng = np.random.default_rng(42)
        if len(G) > N_MAX_VEC:
            idx = rng.choice(len(G), N_MAX_VEC, replace=False)
            G = G[idx]
        if len(N) > N_MAX_VEC:
            idx = rng.choice(len(N), N_MAX_VEC, replace=False)
            N = N[idx]

        lid_gate    = twonn_lid(G)
        lid_nongate = twonn_lid(N)
        ratio = lid_gate / lid_nongate if (lid_nongate and lid_nongate == lid_nongate) else float('nan')

        lname = 'embed' if layer == 0 else f'L{layer}'
        print(f"    {lname:6s}  LID_gate={lid_gate:6.2f}  "
              f"LID_nong={lid_nongate:6.2f}  ratio={ratio:.3f}", flush=True)
        results_by_layer[lname] = {
            'lid_gate': lid_gate, 'lid_nongate': lid_nongate, 'ratio': ratio,
            'n_gate': len(G), 'n_nongate': len(N),
        }

    # T1/T2 breakdown at final layer
    t1_vecs = []; t2_vecs = []
    for trace in traces:
        H   = trace['H']
        res = trace['residuals']
        for pos, gtype in detect_gates(H):
            v = res[-1][pos]
            if gtype == 'T1':
                t1_vecs.append(v)
            elif gtype == 'T2':
                t2_vecs.append(v)

    lid_t1 = twonn_lid(np.array(t1_vecs)) if len(t1_vecs) >= 10 else float('nan')
    lid_t2 = twonn_lid(np.array(t2_vecs)) if len(t2_vecs) >= 10 else float('nan')
    print(f"    T1 n={len(t1_vecs)}  LID={lid_t1:.2f}  "
          f"T2 n={len(t2_vecs)}  LID={lid_t2:.2f}  "
          f"(final layer)", flush=True)

    return {
        'epoch': epoch,
        'n_games': len(game_ids),
        'n_gates': n_gates,
        'n_nongates': n_nongates,
        'gate_frac': gate_frac,
        'gate_H_mean': float(np.mean(gate_H)) if gate_H else float('nan'),
        'nongate_H_mean': float(np.mean(nongate_H)) if nongate_H else float('nan'),
        'layers': results_by_layer,
        'T1_lid_final': lid_t1,
        'T2_lid_final': lid_t2,
        'n_T1': len(t1_vecs),
        'n_T2': len(t2_vecs),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global THETA_GATE, THETA_PROM  # may be overridden by --theta-gate / --theta-prom

    parser = argparse.ArgumentParser()
    parser.add_argument('--chess-dir',   default=str(CHESS_DIR))
    parser.add_argument('--run-dir',     default=RUN_DIR)
    parser.add_argument('--n-games',     type=int, default=N_GAMES)
    parser.add_argument('--checkpoints', nargs='+', default=None,
                        help='Checkpoint filenames (default: all five epochs + best)')
    parser.add_argument('--theta-gate',  type=float, default=THETA_GATE,
                        help=f'Gate peak height threshold in nats (default: {THETA_GATE})')
    parser.add_argument('--theta-prom',  type=float, default=THETA_PROM,
                        help=f'Gate peak prominence threshold (default: {THETA_PROM})')
    parser.add_argument('--tag',         default='',
                        help='Tag appended to output filenames (e.g. tg10 for theta-gate=1.0)')
    parser.add_argument('--no-save',     action='store_true')
    args = parser.parse_args()

    THETA_GATE = args.theta_gate
    THETA_PROM = args.theta_prom

    chess_dir = Path(args.chess_dir)
    run_dir   = chess_dir / args.run_dir
    ckpt_dir  = run_dir / "checkpoints"

    if not ckpt_dir.exists():
        print(f"ERROR: checkpoints not found at {ckpt_dir}")
        print("Train first: cd /home/kuba/claude/chess && "
              "python model/train.py runs/r01_gpt7m_moves/")
        sys.exit(1)

    ckpt_names = args.checkpoints or CKPT_NAMES
    ckpts = [(ckpt_dir / n) for n in ckpt_names if (ckpt_dir / n).exists()]
    if not ckpts:
        print(f"No checkpoints found: {ckpt_names}")
        sys.exit(1)
    print(f"Found {len(ckpts)} checkpoints: {[c.name for c in ckpts]}", flush=True)

    # Device
    device = torch.device(
        'cuda' if torch.cuda.is_available() else
        'xpu'  if hasattr(torch, 'xpu') and torch.xpu.is_available() else
        'cpu'
    )
    print(f"Device: {device}", flush=True)

    # Load game corpus (validation split)
    sys.path.insert(0, str(chess_dir))
    from data.tokenize import Vocab
    from model.dataset import load_corpus

    vocab = Vocab()
    print(f"Loading corpus (n_games={args.n_games})...", flush=True)
    all_games = load_corpus(vocab, mode='moves', max_games=args.n_games + 500)
    rng = np.random.default_rng(99)
    rng.shuffle(all_games)
    game_ids = all_games[:args.n_games]
    print(f"  Using {len(game_ids)} games, "
          f"avg len={np.mean([len(g) for g in game_ids]):.1f} tokens", flush=True)

    # Analyse each checkpoint
    all_results = {}
    out_dir = Path(__file__).parent / "subA_chess_gate_lid" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    for ckpt_path in ckpts:
        print(f"\n=== {ckpt_path.name} ===", flush=True)
        res = analyse_checkpoint(ckpt_path, chess_dir, device, game_ids)
        all_results[ckpt_path.stem] = res

        if not args.no_save:
            tag  = f"_{args.tag}" if args.tag else ""
            out = out_dir / f"subA_{ckpt_path.stem}{tag}.json"
            with open(out, 'w') as f:
                json.dump(res, f, indent=2)
            print(f"  Saved → {out}", flush=True)

    # Summary table
    print("\n\nSummary: LID(gate) / LID(non-gate) at final layer")
    print(f"  {'checkpoint':20s}  {'epoch':>5}  {'gate_frac':>9}  "
          f"{'LID_g':>7}  {'LID_ng':>7}  {'ratio':>7}  verdict")
    for name, res in all_results.items():
        final = res['layers'].get('L6', {})
        lg   = final.get('lid_gate', float('nan'))
        lng  = final.get('lid_nongate', float('nan'))
        r    = final.get('ratio', float('nan'))
        v    = 'CONFIRMED' if r > 1.0 else 'NOT CONFIRMED'
        print(f"  {name:20s}  {res['epoch']:>5}  {res['gate_frac']:>9.3f}  "
              f"{lg:>7.2f}  {lng:>7.2f}  {r:>7.3f}  {v}")

    # Save combined
    if not args.no_save:
        tag      = f"_{args.tag}" if args.tag else ""
        combined = out_dir / f"subA_all_checkpoints{tag}.json"
        with open(combined, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\nCombined → {combined}")

    # Final verdict
    final_res = list(all_results.values())[-1] if all_results else {}
    last_layer = final_res.get('layers', {}).get('L6', {})
    ratio = last_layer.get('ratio', float('nan'))
    print(f"\nPrimary prediction (LID_gate > LID_nongate at L6): "
          f"{'CONFIRMED' if ratio > 1.0 else 'NOT CONFIRMED'}  "
          f"(ratio={ratio:.3f})")


if __name__ == '__main__':
    main()
