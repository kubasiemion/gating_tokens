#!/usr/bin/env python3
"""
attn_distance.py — Sub-41e: mean attention distance on gate tokens across checkpoints.

Follows from sub-41d (attention entropy): L4 sharpens attention on seqB 9× more than
topology in the step1000→step4000 window. Entropy cannot distinguish whether this
sharpening is local (geometric cache — fold makes context nearby) or long-range
(induction-style — head aims at a precise distant position).

Primary metric: normalised mean attention distance = Σ_s attn[h,t,s]·(t−s) / t.
Decreasing distance = more local. Increasing = more long-range.

Pre-registered predictions (see README):
  D1: 70M seqB L4 — mean Δ rel_dist gate < 0 (more local step1000→step4000)
  D2: 70M topology L4 — |Δ rel_dist| smaller than seqB (content control)
  D3: 14M seqB L4 — no comparable decrease (capacity control)
  D4: content-specificity ratio > 1.5 for 70M, < 1.3 for 14M
  D5: L4 shows largest |Δ rel_dist| among layers, 70M seqB
  D6: step2000→step4000 contribution > step1000→step2000 for 70M seqB L4
  D7: Δ rel_dist gate more negative than tick, 70M seqB L4

Usage (from 41_percolation/):
    python3 sub41e_attention_distance/attn_distance.py --device cuda
    python3 sub41e_attention_distance/attn_distance.py --device cuda --sizes 70m
    python3 sub41e_attention_distance/attn_distance.py --device cuda --sizes 70m --steps step1000 step2000 step4000
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

# ── Paths ─────────────────────────────────────────────────────────────────────

HERE    = Path(__file__).parent
EXP_DIR = HERE.parent.parent
OUT_DIR = HERE / "results"

sys.path.insert(0, str(EXP_DIR / "31_tooling_overhaul"))
sys.path.insert(0, str(EXP_DIR / "36_carry_tree"))

from lib32 import detect_gates, THETA_GATE, THETA_PROM
from carry_tree import count_text

CKPT_BASE = EXP_DIR / "32_strata_gates" / "checkpoints"

MODEL_SIZES = {
    "14m": "pythia-14m",
    "70m": "pythia-70m",
}

# Five checkpoints: random init, just-after semantic percolation,
# crease-onset, crease-complete, fully trained.
CHECKPOINTS = ["step0", "step1000", "step2000", "step4000", "step143000"]

# ── Texts ─────────────────────────────────────────────────────────────────────

TEXTS = {
    "seqB": count_text(900, 1020),
    "topology": (
        "The shape of a ball differs from the shape of a donut in the following aspects:\n"
        "1. Topology: A ball has no holes, while a donut has one hole passing through its center.\n"
        "2. Euler characteristic: The Euler characteristic of a sphere is 2, "
        "while that of a torus is 0.\n"
        "3. Genus: A sphere has genus 0, meaning it has no handles, "
        "while a torus has genus 1.\n"
        "4. Connectivity: The surface of a ball is simply connected, "
        "while the surface of a torus is not.\n"
        "5. Homotopy: The fundamental group of a sphere is trivial, "
        "while that of a torus is not."
    ),
}

# Minimum position for distance computation — positions t < MIN_T have
# trivially short maximum distance and high variance in rel_dist.
MIN_T = 10


# ── Forward pass ──────────────────────────────────────────────────────────────

@torch.no_grad()
def teacher_forced_attn(text: str, model, tokenizer, device):
    """
    Teacher-force text, return H trace and attention weights.
    Returns:
        H     : np.ndarray [T]
        attns : tuple of np.ndarray [n_heads, T, T] float32, one per layer
        ids   : list[int]
    """
    ids = tokenizer(text)["input_ids"]
    id_tensor = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)

    outputs = model(id_tensor, output_attentions=True)
    logits = outputs.logits[0].float()
    lp = F.log_softmax(logits, dim=-1)

    T = len(ids)
    H = np.zeros(T, dtype=np.float64)
    for t in range(T - 1):
        H[t] = float(-lp[t, ids[t + 1]])

    attns = tuple(a[0].cpu().to(torch.float32).numpy() for a in outputs.attentions)
    return H, attns, ids


# ── Distance computation ───────────────────────────────────────────────────────

def attn_distance(attns: tuple) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-head, per-position mean attention distance and normalised distance.

    dist[l, h, t]     = Σ_s attn[l,h,t,s] · (t − s)     (raw, in tokens)
    rel_dist[l, h, t] = dist[l, h, t] / max(t, 1)        (normalised ∈ [0,1])

    attns: tuple of [n_heads, T, T] float32 arrays (post-softmax, causal).
    Returns: (dist, rel_dist) both np.ndarray [n_layers, n_heads, T]
    """
    n_layers = len(attns)
    n_heads, T, _ = attns[0].shape

    # Causal distance matrix: D[t, s] = t − s for s ≤ t, 0 for s > t.
    t_idx = np.arange(T, dtype=np.float64)[:, np.newaxis]
    s_idx = np.arange(T, dtype=np.float64)[np.newaxis, :]
    D = np.maximum(0.0, t_idx - s_idx)   # [T, T]

    dist     = np.zeros((n_layers, n_heads, T), dtype=np.float64)
    rel_dist = np.zeros((n_layers, n_heads, T), dtype=np.float64)

    for l, a in enumerate(attns):
        # a: [n_heads, T, T]
        d = np.einsum('hts,ts->ht', a.astype(np.float64), D)  # [n_heads, T]
        dist[l] = d
        denom = np.maximum(t_idx.squeeze(), 1.0)               # [T]
        rel_dist[l] = d / denom[np.newaxis, :]                 # broadcast over heads

    return dist, rel_dist


# ── Gate / tick split ─────────────────────────────────────────────────────────

def gate_tick_masks(H: np.ndarray, min_t: int = MIN_T):
    """
    Returns (gate_mask, tick_mask) boolean arrays of length T.
    Positions t < min_t are excluded from both masks (high rel_dist variance).
    """
    gates = detect_gates(H, theta_gate=THETA_GATE, theta_prom=THETA_PROM)
    gate_pos = {g.t for g in gates}
    T = len(H)
    gate_mask = np.array([t in gate_pos and t >= min_t for t in range(T)], dtype=bool)
    tick_mask = np.array([t not in gate_pos and t >= min_t for t in range(T)], dtype=bool)
    return gate_mask, tick_mask


# ── Aggregation ───────────────────────────────────────────────────────────────

def aggregate(rel_dist: np.ndarray,
              gate_mask: np.ndarray,
              tick_mask: np.ndarray) -> dict:
    """Mean rel_dist per head for gate and tick positions."""
    out = {}
    for label, mask in [("gate", gate_mask), ("tick", tick_mask)]:
        out[label] = (rel_dist[:, :, mask].mean(axis=2)
                      if mask.sum() > 0
                      else np.full(rel_dist.shape[:2], np.nan))
    out["n_gate"]   = int(gate_mask.sum())
    out["n_tick"]   = int(tick_mask.sum())
    out["n_tokens"] = len(gate_mask)
    return out


# ── Display ───────────────────────────────────────────────────────────────────

def heatmap(mat: np.ndarray, title: str, fmt: str = "{:+6.3f}"):
    n_layers, n_heads = mat.shape
    print(f"\n    {title}")
    header = "      " + "".join(f"  h{h:<4}" for h in range(n_heads))
    print(header)
    for l in range(n_layers):
        row = f"    L{l}" + "".join(
            ("  " + fmt.format(mat[l, h])) if np.isfinite(mat[l, h]) else "     — "
            for h in range(n_heads)
        )
        print(row)


def verdict(cond, label, detail=""):
    status = "CONFIRMED    " if cond else "NOT CONFIRMED"
    suffix = f"  ({detail})" if detail else ""
    print(f"  {status}  {label}{suffix}")
    return cond


# ── Per-checkpoint run ─────────────────────────────────────────────────────────

def run_checkpoint(ckpt_path: Path, size: str, text_name: str,
                   text: str, device: torch.device) -> dict:
    step = ckpt_path.name
    print(f"    {step} ...", end=" ", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt_path), torch_dtype=dtype,
        attn_implementation="eager",
    ).eval().to(device)

    H, attns, ids = teacher_forced_attn(text, model, tokenizer, device)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    _, rel_dist = attn_distance(attns)             # [n_layers, n_heads, T]
    gate_mask, tick_mask = gate_tick_masks(H)
    agg = aggregate(rel_dist, gate_mask, tick_mask)

    n_layers, n_heads = rel_dist.shape[:2]
    print(f"T={len(H)}  gates={agg['n_gate']}  ticks={agg['n_tick']}  "
          f"layers={n_layers}  heads={n_heads}", flush=True)

    return {
        "step":           step,
        "size":           size,
        "text":           text_name,
        "n_tokens":       agg["n_tokens"],
        "n_gate":         agg["n_gate"],
        "n_tick":         agg["n_tick"],
        "n_layers":       n_layers,
        "n_heads":        n_heads,
        "gate_rel_dist":  agg["gate"].tolist(),    # [n_layers, n_heads]
        "tick_rel_dist":  agg["tick"].tolist(),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--sizes", nargs="+", default=list(MODEL_SIZES),
                        choices=list(MODEL_SIZES))
    parser.add_argument("--steps", nargs="+", default=CHECKPOINTS)
    parser.add_argument("--texts", nargs="+", default=list(TEXTS),
                        choices=list(TEXTS))
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}  sizes={args.sizes}  texts={args.texts}  "
          f"steps={args.steps}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results: dict = {}   # (size, text_name, step) → record

    for size in args.sizes:
        ckpt_root = CKPT_BASE / MODEL_SIZES[size]
        print(f"\n{'='*60}", flush=True)
        print(f"Model: {MODEL_SIZES[size]}", flush=True)

        for text_name in args.texts:
            print(f"\n  Text: {text_name}", flush=True)
            for step in args.steps:
                ckpt_path = ckpt_root / step
                if not ckpt_path.exists():
                    print(f"    {step} not on disk — skip", flush=True)
                    continue
                rec = run_checkpoint(ckpt_path, size, text_name,
                                     TEXTS[text_name], device)
                results[(size, text_name, step)] = rec

    if not results:
        print("No results — check checkpoint paths.")
        return

    # ── Rel-dist trajectory ────────────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("GATE-TOKEN NORMALISED ATTENTION DISTANCE — per-layer mean across heads")

    for size in args.sizes:
        for text_name in args.texts:
            avail = [s for s in args.steps if (size, text_name, s) in results]
            if not avail:
                continue
            n_layers = results[(size, text_name, avail[0])]["n_layers"]
            print(f"\n  {size} / {text_name}")
            header = f"  {'step':>12}" + "".join(f"    L{l}" for l in range(n_layers))
            print(header)
            for step in avail:
                r = results[(size, text_name, step)]
                g = np.array(r["gate_rel_dist"])
                layer_means = np.nanmean(g, axis=1)
                row = f"  {step:>12}" + "".join(f"  {layer_means[l]:.3f}"
                                                  for l in range(n_layers))
                print(row + f"   (n_gate={r['n_gate']})")

    # ── Delta matrices ─────────────────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("DELTA rel_dist — gate tokens (step4000 − step1000)")
    print("Negative = more local. Fossilization signature if negative on seqB L4, flat on topology/14M.")

    delta_records: dict = {}

    for size in args.sizes:
        for text_name in args.texts:
            r1 = results.get((size, text_name, "step1000"))
            r4 = results.get((size, text_name, "step4000"))
            if r1 is None or r4 is None:
                print(f"\n  {size}/{text_name}: missing step1000 or step4000 — skip")
                continue

            g1 = np.array(r1["gate_rel_dist"])
            g4 = np.array(r4["gate_rel_dist"])
            t1 = np.array(r1["tick_rel_dist"])
            t4 = np.array(r4["tick_rel_dist"])

            dg = g4 - g1
            dt = t4 - t1

            n_layers, n_heads = dg.shape
            print(f"\n  {size} / {text_name}")
            heatmap(dg, "Δ gate rel_dist (step4000 − step1000)")
            heatmap(dt, "Δ tick rel_dist (step4000 − step1000)")

            mean_dg = float(np.nanmean(dg))
            mean_dt = float(np.nanmean(dt))
            std_dg  = float(np.nanstd(dg))
            l4_mean_dg = float(np.nanmean(dg[-2]))  # L4 = penultimate layer

            print(f"\n    overall:  mean Δ gate={mean_dg:+.4f}  mean Δ tick={mean_dt:+.4f}")
            print(f"    L4:       mean Δ gate={l4_mean_dg:+.4f}")

            delta_records[(size, text_name)] = {
                "delta_gate":      dg.tolist(),
                "delta_tick":      dt.tolist(),
                "mean_delta_gate": mean_dg,
                "mean_delta_tick": mean_dt,
                "std_delta_gate":  std_dg,
                "l4_mean_delta_gate": l4_mean_dg,
            }

    # ── Step2000 timing decomposition ─────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("TIMING — Δ rel_dist decomposed into step1000→2000 and step2000→4000 (L4 gate, 70M)")

    for size in args.sizes:
        for text_name in args.texts:
            r1 = results.get((size, text_name, "step1000"))
            r2 = results.get((size, text_name, "step2000"))
            r4 = results.get((size, text_name, "step4000"))
            if None in (r1, r2, r4):
                continue
            g1 = np.array(r1["gate_rel_dist"])
            g2 = np.array(r2["gate_rel_dist"])
            g4 = np.array(r4["gate_rel_dist"])

            l4_1to2 = float(np.nanmean(g2[-2] - g1[-2]))
            l4_2to4 = float(np.nanmean(g4[-2] - g2[-2]))
            l4_1to4 = float(np.nanmean(g4[-2] - g1[-2]))

            print(f"\n  {size} / {text_name}  L4 gate:")
            print(f"    step1000→2000: {l4_1to2:+.4f}")
            print(f"    step2000→4000: {l4_2to4:+.4f}")
            print(f"    step1000→4000: {l4_1to4:+.4f}  (= sum above)")

            if (size, text_name) in delta_records:
                delta_records[(size, text_name)]["l4_timing"] = {
                    "step1000_to_2000": l4_1to2,
                    "step2000_to_4000": l4_2to4,
                    "step1000_to_4000": l4_1to4,
                }

    # ── Layer ranking (D5) ────────────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("LAYER RANKING — |Δ gate rel_dist| step1000→step4000 (mean across heads)")

    for size in args.sizes:
        for text_name in args.texts:
            if (size, text_name) not in delta_records:
                continue
            dg = np.array(delta_records[(size, text_name)]["delta_gate"])
            layer_means = np.nanmean(dg, axis=1)
            ranked = sorted(enumerate(layer_means), key=lambda x: x[1])
            print(f"\n  {size} / {text_name}  (most negative first):")
            for l, v in ranked:
                print(f"    L{l}: {v:+.4f}")

    # ── Prediction verdicts ────────────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("PREDICTION VERDICTS")

    d70B = delta_records.get(("70m", "seqB"))
    d70T = delta_records.get(("70m", "topology"))
    d14B = delta_records.get(("14m", "seqB"))
    d14T = delta_records.get(("14m", "topology"))

    print()

    # D1: 70M seqB L4 — mean Δ rel_dist < 0
    c1 = bool(d70B and d70B["l4_mean_delta_gate"] < 0)
    verdict(c1, "D1  70M seqB L4: mean Δ rel_dist gate < 0 (more local)",
            detail=f"L4 Δ={d70B['l4_mean_delta_gate']:+.4f}" if d70B else "no data")

    # D2: topology |Δ| < seqB |Δ| at L4
    if d70B and d70T:
        c2 = abs(d70T["l4_mean_delta_gate"]) < abs(d70B["l4_mean_delta_gate"])
        verdict(c2, "D2  70M topology L4: |Δ rel_dist| < seqB (content control)",
                detail=f"topology={d70T['l4_mean_delta_gate']:+.4f}  "
                       f"seqB={d70B['l4_mean_delta_gate']:+.4f}")
    else:
        print("  —  D2 skipped (missing data)")

    # D3: 14M seqB — no comparable L4 decrease
    if d14B and d70B:
        c3 = (d14B["l4_mean_delta_gate"] >= 0 or
              d14B["l4_mean_delta_gate"] > 0.25 * d70B["l4_mean_delta_gate"])
        verdict(c3, "D3  14M seqB L4: no comparable decrease (capacity control)",
                detail=f"14M={d14B['l4_mean_delta_gate']:+.4f}  "
                       f"70M={d70B['l4_mean_delta_gate']:+.4f}")
    else:
        print("  —  D3 skipped (missing data)")

    # D4: content-specificity ratio
    for size, dB, dT in [("70m", d70B, d70T), ("14m", d14B, d14T)]:
        if dB and dT and abs(dT["l4_mean_delta_gate"]) > 1e-6:
            ratio = abs(dB["l4_mean_delta_gate"]) / abs(dT["l4_mean_delta_gate"])
            threshold = 1.5 if size == "70m" else 1.3
            cond = (ratio > threshold) if size == "70m" else (ratio < threshold)
            verdict(cond, f"D4  {size} content-specificity ratio {'>' if size == '70m' else '<'} {threshold}",
                    detail=f"ratio={ratio:.2f}")

    # D5: L4 is the most negative layer for 70M seqB
    if d70B:
        dg = np.array(d70B["delta_gate"])
        layer_means = np.nanmean(dg, axis=1)
        most_neg_layer = int(np.nanargmin(layer_means))
        n_layers = len(layer_means)
        c5 = (most_neg_layer == n_layers - 2)   # penultimate = L4 for 6-layer model
        verdict(c5, f"D5  70M seqB: L4 (L{n_layers-2}) is most-negative layer",
                detail=f"most negative = L{most_neg_layer}  "
                       + "  ".join(f"L{l}:{layer_means[l]:+.3f}" for l in range(n_layers)))

    # D6: timing — step2000→4000 contribution > step1000→2000 for 70M seqB L4
    if d70B and "l4_timing" in d70B:
        t = d70B["l4_timing"]
        c6 = abs(t["step2000_to_4000"]) > abs(t["step1000_to_2000"])
        verdict(c6, "D6  70M seqB L4: bulk of shift in step2000→4000 (crease-aligned)",
                detail=f"1k→2k={t['step1000_to_2000']:+.4f}  "
                       f"2k→4k={t['step2000_to_4000']:+.4f}")
    else:
        print("  —  D6 skipped (step2000 not run or missing)")

    # D7: gate-specific, 70M seqB L4
    if d70B:
        l4_dg = d70B["l4_mean_delta_gate"]
        l4_dt = float(np.nanmean(np.array(d70B["delta_tick"])[-2]))
        c7 = l4_dg < l4_dt
        verdict(c7, "D7  70M seqB L4: Δ rel_dist gate more negative than tick",
                detail=f"gate={l4_dg:+.4f}  tick={l4_dt:+.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────

    if not args.no_save:
        def _s(obj):
            if isinstance(obj, dict):   return {str(k): _s(v) for k, v in obj.items()}
            if isinstance(obj, list):   return [_s(v) for v in obj]
            if isinstance(obj, (np.integer,)):  return int(obj)
            if isinstance(obj, (np.floating,)): return float(obj)
            if isinstance(obj, np.ndarray):     return obj.tolist()
            return obj

        payload = {
            "results": {f"{sz}/{tn}/{st}": v for (sz, tn, st), v in results.items()},
            "deltas":  {f"{sz}/{tn}": v for (sz, tn), v in delta_records.items()},
            "meta": {
                "sizes": args.sizes, "steps": args.steps, "texts": args.texts,
                "THETA_GATE": float(THETA_GATE), "THETA_PROM": float(THETA_PROM),
                "MIN_T": MIN_T,
            },
        }
        out_path = OUT_DIR / "attn_distance.json"
        with open(out_path, "w") as f:
            json.dump(_s(payload), f, indent=2)
        print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
