#!/usr/bin/env python3
"""
weight_spectra_160m.py — Q/K/V/Vout effective rank for Pythia-160M.

Replicates the 70M weight spectra analysis on the 12-layer 160M model.
Tests P160_1 through P160_5 (see README.md).
Prints comparison table against 70M results.
"""
import json, os, sys
import numpy as np
from pathlib import Path
from transformers import GPTNeoXForCausalLM
import torch

CKPT_DIR  = Path(__file__).parent / "checkpoints" / "pythia-160m"
RESULTS   = Path(__file__).parent / "results"
REF_70M   = Path(__file__).parent.parent / "results" / "weight_spectra_qkv.json"
N_LAYERS  = 12
STEPS     = ["step0", "step4000", "step32000", "step64000", "step143000"]


def effective_rank(W):
    s = np.linalg.svd(W, compute_uv=False)
    s = s[s > 1e-10]
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p + 1e-12))))


def main():
    RESULTS.mkdir(exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 4)

    results = []
    print(f"{'step':>10}  {'L':>2}  {'Q':>6}  {'K':>6}  {'V':>6}  {'Vout':>6}  {'K-Q':>6}")
    print("-" * 58)

    for step in STEPS:
        path = CKPT_DIR / step
        if not path.exists():
            print(f"[{step}] missing — run download_160m.py first")
            continue
        model = GPTNeoXForCausalLM.from_pretrained(str(path), torch_dtype=torch.float32)
        sd = model.state_dict()
        rec = {"step": step}
        d = model.config.hidden_size  # 768

        for L in range(N_LAYERS):
            qkv  = sd[f"gpt_neox.layers.{L}.attention.query_key_value.weight"].numpy()
            q    = qkv[:d, :]
            k    = qkv[d:2*d, :]
            v    = qkv[2*d:, :]
            vout = sd[f"gpt_neox.layers.{L}.attention.dense.weight"].numpy()

            er_q, er_k, er_v, er_vo = (effective_rank(m) for m in [q, k, v, vout])
            print(f"{step:>10}  {L:>2}  {er_q:>6.1f}  {er_k:>6.1f}  {er_v:>6.1f}  {er_vo:>6.1f}  {er_k-er_q:>+6.1f}")
            rec.update({f"L{L}_Q": round(er_q,2), f"L{L}_K": round(er_k,2),
                        f"L{L}_V": round(er_v,2), f"L{L}_Vout": round(er_vo,2)})
        results.append(rec)
        del model
        print()

    out = RESULTS / "weight_spectra_160m.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved → {out.name}")

    # ── Verdict table ──────────────────────────────────────────────────────────
    if not results:
        return

    step0  = next(r for r in results if r["step"] == "step0")
    final  = next(r for r in results if r["step"] == "step143000")

    print()
    print("=== P160_1: back-half collapse (L6-L11) vs front-half (L0-L5) ===")
    back_q  = [final[f"L{L}_Q"] / step0[f"L{L}_Q"] for L in range(6, N_LAYERS)]
    front_q = [final[f"L{L}_Q"] / step0[f"L{L}_Q"] for L in range(6)]
    print(f"  front L0-L5  mean retention: {np.mean(front_q):.1%}")
    print(f"  back  L6-L11 mean retention: {np.mean(back_q):.1%}")
    p1 = np.mean(back_q) < 0.50 and np.mean(front_q) > 0.65
    print(f"  P160_1: {'CONFIRMED' if p1 else 'FALSIFIED'}")

    print()
    print("=== P160_3: Vout never collapses ===")
    vout_ret = [final[f"L{L}_Vout"] / step0[f"L{L}_Vout"] for L in range(N_LAYERS)]
    print(f"  min Vout retention: {min(vout_ret):.1%}  (threshold: 85%)")
    print(f"  P160_3: {'CONFIRMED' if min(vout_ret) > 0.85 else 'FALSIFIED'}")

    print()
    print("=== P160_5: deepest collapse in back half but not final layer ===")
    q_ret = [(L, final[f"L{L}_Q"] / step0[f"L{L}_Q"]) for L in range(N_LAYERS)]
    deepest = min(q_ret, key=lambda x: x[1])
    print(f"  Deepest Q collapse: L{deepest[0]}  retention={deepest[1]:.1%}")
    p5 = 6 <= deepest[0] <= N_LAYERS - 2
    print(f"  P160_5: {'CONFIRMED' if p5 else 'FALSIFIED'}  (predicted L6–L10)")

    print()
    print("=== P160_2: Q-first / K-first handshake near midpoint ===")
    print("  K−Q at step143000 (negative = Q collapsed more, positive = K collapsed more):")
    for L in range(N_LAYERS):
        kq = final[f"L{L}_K"] - final[f"L{L}_Q"]
        bar = "█" * int(abs(kq) / 5)
        sign = "K>Q" if kq > 0 else "Q>K"
        print(f"  L{L:>2}  {kq:>+7.1f}  {sign}  {bar}")


if __name__ == "__main__":
    main()
