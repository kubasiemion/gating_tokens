#!/usr/bin/env python3
"""
attn_fossilize.py — Sub-41d: per-head attention entropy across the fossilization window.

Pre-registered predictions (see README):
  C1: 70M, seqB — mean Δ gate-entropy < 0 between step1000 and step4000
  C2: 70M, topology — same window, |Δ gate| smaller than seqB (content control)
  C3: 14M, seqB — no comparable sharpening (capacity control — never geometrically percolates)
  C4: 70M, seqB — Δ is localised (std > 0.5 * |mean|, not uniform across heads)
  C5: 70M, seqB — Δ gate more negative than Δ tick (gate-specific, not general sharpening)

Usage (from 41_percolation/):
    python3 sub41d_attention_fossilization/attn_fossilize.py --device cuda
    python3 sub41d_attention_fossilization/attn_fossilize.py --device cuda --sizes 70m
    python3 sub41d_attention_fossilization/attn_fossilize.py --device cuda --steps step1000 step4000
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
EXP_DIR = HERE.parent.parent          # experiments/
OUT_DIR = HERE / "results"

sys.path.insert(0, str(EXP_DIR / "31_tooling_overhaul"))
sys.path.insert(0, str(EXP_DIR / "36_carry_tree"))

from lib32 import detect_gates, THETA_GATE, THETA_PROM
from carry_tree import count_text

CKPT_BASE = EXP_DIR / "32_strata_gates" / "checkpoints"

MODEL_SIZES = {
    "14m":  "pythia-14m",
    "70m":  "pythia-70m",
}

# Four checkpoints bracket the two percolation stages:
#   step0      — random init baseline
#   step1000   — just after semantic percolation (induction circuits form)
#   step4000   — just after geometric percolation (L0 crease completes)
#   step143000 — fully trained
CHECKPOINTS = ["step0", "step1000", "step4000", "step143000"]

# ── Texts ─────────────────────────────────────────────────────────────────────

# seqB: counting 900→1020, contains depth-3 carry at 999→1000.
# Geometrically percolates at step2000→4000 for 70M; never for 14M (Exp 41b).
SEQB_TEXT = count_text(900, 1020)

# topology: free-form reasoning, no periodic template.
# Never percolates at any size (Exp 41c F1). Control for "general training improvement."
TOPOLOGY_TEXT = (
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
)

TEXTS = {
    "seqB":     SEQB_TEXT,
    "topology": TOPOLOGY_TEXT,
}


# ── Forward pass ──────────────────────────────────────────────────────────────

@torch.no_grad()
def teacher_forced_attn(text: str, model, tokenizer, device):
    """
    Teacher-force text through model with output_attentions=True.

    Returns:
        H     : np.ndarray [T]   — per-position surprisal H[t] = -log P(token_{t+1} | 0..t)
        attns : tuple of np.ndarray [n_heads, T, T], one per layer, float32 on CPU
        ids   : list[int]
        tokens: list[str]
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

    # Move to CPU float32 immediately to free GPU memory.
    # Each element: [batch=1, n_heads, T, T] → squeeze batch → [n_heads, T, T]
    attns = tuple(a[0].cpu().to(torch.float32).numpy() for a in outputs.attentions)

    tokens = tokenizer.convert_ids_to_tokens(ids)
    return H, attns, ids, tokens


# ── Entropy ───────────────────────────────────────────────────────────────────

def attn_entropy(attns: tuple) -> np.ndarray:
    """
    Per-head, per-position attention entropy from a causal attention stack.

    attns: tuple of [n_heads, T, T] float32 arrays (post-softmax, causal).
           Future positions already have weight ≈ 0 from softmax(-inf).

    Returns: np.ndarray [n_layers, n_heads, T]
    """
    n_layers = len(attns)
    n_heads, T, _ = attns[0].shape
    ent = np.zeros((n_layers, n_heads, T), dtype=np.float64)

    for l, a in enumerate(attns):
        # 0 * log(0) = 0 by convention; use safe log to avoid nan.
        # np.where evaluates both branches, so guard the log argument explicitly
        # to avoid -inf at the zero-attention (future) positions.
        with np.errstate(divide='ignore', invalid='ignore'):
            safe_log = np.where(a > 0.0, np.log(np.maximum(a, 1e-300)), 0.0)
        ent[l] = -(a * safe_log).sum(axis=-1)   # [n_heads, T]

    return ent


# ── Gate / tick split ─────────────────────────────────────────────────────────

def gate_tick_masks(H: np.ndarray):
    """
    Returns boolean arrays (gate_mask, tick_mask) of length T.
    Gate = detected peak in H (detect_gates defaults). Tick = everything else.
    """
    gates = detect_gates(H, theta_gate=THETA_GATE, theta_prom=THETA_PROM)
    gate_pos = {g.t for g in gates}
    T = len(H)
    gate_mask = np.array([t in gate_pos for t in range(T)], dtype=bool)
    return gate_mask, ~gate_mask


# ── Aggregation ───────────────────────────────────────────────────────────────

def aggregate(ent: np.ndarray, gate_mask: np.ndarray, tick_mask: np.ndarray) -> dict:
    """
    Mean per-head attention entropy for gate and tick positions.
    ent: [n_layers, n_heads, T]
    Returns dict with 'gate' and 'tick' arrays of shape [n_layers, n_heads].
    """
    out = {}
    for label, mask in [("gate", gate_mask), ("tick", tick_mask)]:
        if mask.sum() == 0:
            out[label] = np.full(ent.shape[:2], np.nan)
        else:
            out[label] = ent[:, :, mask].mean(axis=2)
    out["n_gate"]   = int(gate_mask.sum())
    out["n_tick"]   = int(tick_mask.sum())
    out["n_tokens"] = len(gate_mask)
    return out


# ── Display ───────────────────────────────────────────────────────────────────

def heatmap(mat: np.ndarray, title: str, fmt: str = "{:+5.2f}"):
    """Print [n_layers, n_heads] matrix as ASCII table."""
    n_layers, n_heads = mat.shape
    print(f"\n    {title}")
    header = "      " + "".join(f"  h{h:<3}" for h in range(n_heads))
    print(header)
    for l in range(n_layers):
        row = f"    L{l}" + "".join(
            ("  " + fmt.format(mat[l, h])) if np.isfinite(mat[l, h]) else "    — "
            for h in range(n_heads)
        )
        print(row)


def verdict(cond, label, detail=""):
    status = "CONFIRMED    " if cond else "NOT CONFIRMED"
    suffix = f"  ({detail})" if detail else ""
    print(f"  {status}  {label}{suffix}")
    return cond


# ── Per-checkpoint run ────────────────────────────────────────────────────────

def run_checkpoint(ckpt_path: Path, size: str, text_name: str,
                   text: str, device: torch.device) -> dict:
    step = ckpt_path.name
    print(f"    {step} ...", end=" ", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt_path), torch_dtype=dtype,
        attn_implementation="eager",   # SDPA doesn't return attention weights
    ).eval().to(device)

    H, attns, ids, tokens = teacher_forced_attn(text, model, tokenizer, device)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ent = attn_entropy(attns)                    # [n_layers, n_heads, T]
    gate_mask, tick_mask = gate_tick_masks(H)
    agg = aggregate(ent, gate_mask, tick_mask)

    n_layers, n_heads = ent.shape[:2]
    print(f"T={len(H)}  gates={agg['n_gate']}  layers={n_layers}  heads={n_heads}",
          flush=True)

    return {
        "step":        step,
        "size":        size,
        "text":        text_name,
        "n_tokens":    agg["n_tokens"],
        "n_gate":      agg["n_gate"],
        "n_tick":      agg["n_tick"],
        "n_layers":    n_layers,
        "n_heads":     n_heads,
        "gate_entropy": agg["gate"].tolist(),    # [n_layers, n_heads]
        "tick_entropy": agg["tick"].tolist(),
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

    # Keyed by (size, text_name, step)
    results: dict = {}

    for size in args.sizes:
        model_name = MODEL_SIZES[size]
        ckpt_root  = CKPT_BASE / model_name
        print(f"\n{'='*60}", flush=True)
        print(f"Model: {model_name}  ({ckpt_root})", flush=True)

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

    # ── Gate entropy trajectory ────────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("GATE-TOKEN ATTENTION ENTROPY — per-layer mean across heads")
    print("(per-head detail in delta heatmaps below)")

    for size in args.sizes:
        for text_name in args.texts:
            available = [s for s in args.steps if (size, text_name, s) in results]
            if not available:
                continue
            n_layers = results[(size, text_name, available[0])]["n_layers"]
            print(f"\n  {size} / {text_name}")
            header = f"  {'step':>12}" + "".join(f"  L{l}" for l in range(n_layers))
            print(header)
            for step in available:
                r = results[(size, text_name, step)]
                gate_ent = np.array(r["gate_entropy"])        # [n_layers, n_heads]
                layer_means = gate_ent.mean(axis=1)
                row = f"  {step:>12}" + "".join(f"  {layer_means[l]:.2f}"
                                                 for l in range(n_layers))
                n_gate = r["n_gate"]
                print(row + f"   (n_gate={n_gate})")

    # ── Delta matrices (step1000 → step4000) ──────────────────────────────────

    print(f"\n\n{'='*80}")
    print("DELTA — gate entropy (step4000 − step1000)")
    print("Negative = sharpened. Fossilization signature if negative on seqB, flat on topology.")

    delta_records: dict = {}

    for size in args.sizes:
        for text_name in args.texts:
            r1 = results.get((size, text_name, "step1000"))
            r4 = results.get((size, text_name, "step4000"))
            if r1 is None or r4 is None:
                print(f"\n  {size}/{text_name}: missing step1000 or step4000 — skip")
                continue

            g1 = np.array(r1["gate_entropy"])    # [n_layers, n_heads]
            g4 = np.array(r4["gate_entropy"])
            t1 = np.array(r1["tick_entropy"])
            t4 = np.array(r4["tick_entropy"])

            dg = g4 - g1                         # Δ gate
            dt = t4 - t1                         # Δ tick

            n_layers, n_heads = dg.shape
            layer_labels = [f"L{l}" for l in range(n_layers)]

            print(f"\n  {size} / {text_name}  "
                  f"(n_gate step1000={r1['n_gate']}, step4000={r4['n_gate']})")
            heatmap(dg, "Δ gate entropy (step4000 − step1000)")
            heatmap(dt, "Δ tick entropy (step4000 − step1000)")

            mean_dg = float(np.nanmean(dg))
            mean_dt = float(np.nanmean(dt))
            std_dg  = float(np.nanstd(dg))
            n_neg   = int((dg < 0).sum())
            n_total = dg.size

            print(f"\n    summary:  mean Δ gate={mean_dg:+.3f}  std={std_dg:.3f}  "
                  f"mean Δ tick={mean_dt:+.3f}  heads Δ<0: {n_neg}/{n_total}")

            # Which heads are most negative (fossilization drivers)?
            flat_idx  = np.argsort(dg.ravel())[:min(3, n_total)]
            top_heads = [(int(i // n_heads), int(i % n_heads), float(dg.ravel()[i]))
                         for i in flat_idx]
            print(f"    top-3 sharpened heads (layer, head, Δ): "
                  + "  ".join(f"L{l}H{h}:{d:+.2f}" for l, h, d in top_heads))

            delta_records[(size, text_name)] = {
                "delta_gate":     dg.tolist(),
                "delta_tick":     dt.tolist(),
                "mean_delta_gate": mean_dg,
                "mean_delta_tick": mean_dt,
                "std_delta_gate":  std_dg,
                "n_negative_heads": n_neg,
                "n_total_heads":    n_total,
                "frac_negative":    n_neg / n_total,
                "top_sharpened":    top_heads,
            }

    # ── Full trajectory (step0 and step143000 for context) ────────────────────

    print(f"\n\n{'='*80}")
    print("TRAJECTORY — mean gate entropy across all steps  (70M seqB vs topology)")

    for size in ["70m"]:
        for text_name in args.texts:
            avail = [s for s in args.steps if (size, text_name, s) in results]
            if not avail:
                continue
            print(f"\n  {size} / {text_name}")
            for step in avail:
                r = results[(size, text_name, step)]
                overall_mean = np.array(r["gate_entropy"]).mean()
                overall_tick = np.array(r["tick_entropy"]).mean()
                print(f"    {step:>12}  gate_mean={overall_mean:.3f}  "
                      f"tick_mean={overall_tick:.3f}  "
                      f"gate−tick={overall_mean - overall_tick:+.3f}")

    # ── Prediction verdicts ────────────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("PREDICTION VERDICTS")

    d70B  = delta_records.get(("70m", "seqB"))
    d70T  = delta_records.get(("70m", "topology"))
    d14B  = delta_records.get(("14m", "seqB"))

    print()

    # C1: 70M seqB — net sharpening
    c1 = bool(d70B and d70B["mean_delta_gate"] < 0)
    verdict(c1, "C1  70M seqB: mean Δ gate < 0 (net sharpening step1000→step4000)",
            detail=f"Δ={d70B['mean_delta_gate']:+.3f}" if d70B else "no data")

    # C2: content control — topology sharpens less than seqB
    if d70B and d70T:
        c2 = abs(d70T["mean_delta_gate"]) < abs(d70B["mean_delta_gate"])
        verdict(c2, "C2  70M topology: |Δ gate| < |70M seqB Δ gate| (content control)",
                detail=f"topology={d70T['mean_delta_gate']:+.3f}  "
                       f"seqB={d70B['mean_delta_gate']:+.3f}")
    else:
        print("  —  C2 skipped (missing data)")

    # C3: capacity control — 14M seqB shows no comparable sharpening
    if d14B and d70B:
        # "No comparable" = 14M Δ is either positive, or less than 25% as negative as 70M
        c3 = (d14B["mean_delta_gate"] >= 0 or
              d14B["mean_delta_gate"] > 0.25 * d70B["mean_delta_gate"])
        verdict(c3, "C3  14M seqB: no comparable sharpening (capacity control)",
                detail=f"14M={d14B['mean_delta_gate']:+.3f}  "
                       f"70M={d70B['mean_delta_gate']:+.3f}")
    else:
        print("  —  C3 skipped (missing data)")

    # C4: localised — std > 0.5 * |mean| across heads (not uniform)
    if d70B:
        std  = d70B["std_delta_gate"]
        mean_abs = abs(d70B["mean_delta_gate"])
        c4 = (std > 0.5 * mean_abs) if mean_abs > 1e-6 else False
        verdict(c4, "C4  70M seqB: Δ localised (std > 0.5 × |mean|)",
                detail=f"std={std:.3f}  0.5×|mean|={0.5*mean_abs:.3f}")

    # C5: gate-specific — Δ gate more negative than Δ tick
    if d70B:
        c5 = d70B["mean_delta_gate"] < d70B["mean_delta_tick"]
        verdict(c5, "C5  70M seqB: Δ gate more negative than Δ tick (gate-specific sharpening)",
                detail=f"Δ gate={d70B['mean_delta_gate']:+.3f}  "
                       f"Δ tick={d70B['mean_delta_tick']:+.3f}")

    # ── Save ──────────────────────────────────────────────────────────────────

    if not args.no_save:
        def _serial(obj):
            if isinstance(obj, dict):
                return {str(k): _serial(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_serial(v) for v in obj]
            if isinstance(obj, (np.integer,)):  return int(obj)
            if isinstance(obj, (np.floating,)): return float(obj)
            if isinstance(obj, np.ndarray):     return obj.tolist()
            return obj

        payload = {
            "results": {
                f"{sz}/{tn}/{st}": v
                for (sz, tn, st), v in results.items()
            },
            "deltas": {
                f"{sz}/{tn}": v
                for (sz, tn), v in delta_records.items()
            },
            "meta": {
                "sizes":      args.sizes,
                "steps":      args.steps,
                "texts":      args.texts,
                "THETA_GATE": float(THETA_GATE),
                "THETA_PROM": float(THETA_PROM),
            },
        }
        out_path = OUT_DIR / "attn_fossilize.json"
        with open(out_path, "w") as f:
            json.dump(_serial(payload), f, indent=2)
        print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
