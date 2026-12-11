#!/usr/bin/env python3
"""
attn_h5_map.py — Sub-41f: identify what L4h5 attends to in Pythia-70M.

Background: sub41e found that 70M L4h5 has Δ entropy = −3.03 (most sharpened
head in sub41d) and Δ rel_dist = +0.456 (most long-range L4 head on seqB).
Sharp + distant = attending to specific far positions. Three hypotheses:
  H-BOS:       always attends to start token (peak_pos ≈ 0 for all t)
  H-induction: attends to previous structurally analogous position (peak_pos ~ t - offset)
  H-positional: attends to a fixed structural landmark (e.g. the carry token)

Pre-registered predictions (see README):
  F1: seqB step4000 h5 gates: r(t, peak_pos) > 0.5 AND mean offset > 50 (H-induction)
  F2: (falsification) if mean_peak_pos < 30 AND r < 0.2 → H-BOS confirmed
  F3: h5 seqB step4000 shows stronger pattern (higher r, larger offset) than step1000
  F4: h1 seqB step4000 gates: mean offset < 20 (local head control)
  F5: h5 topology step4000 gates: mean top1_weight lower than seqB (no induction target)

Usage (from 41_percolation/):
    python3 sub41f_h5_attention_map/attn_h5_map.py --device cuda
    python3 sub41f_h5_attention_map/attn_h5_map.py --device cuda --steps step1000 step4000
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

# ── Config ─────────────────────────────────────────────────────────────────────

# Only 70M: h5 anomaly is 70M-specific.
MODEL_DIR    = CKPT_BASE / "pythia-70m"
LAYER_TARGET = 4   # L4 (penultimate in 6-layer 70M, established fossilization layer)

# h5 is the primary target; h1, h7 are local-head controls.
HEADS = {"h5": 5, "h1": 1, "h7": 7}

CHECKPOINTS = ["step1000", "step4000"]

# Minimum token position included in gate analysis.
MIN_T = 20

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


# ── Forward pass ──────────────────────────────────────────────────────────────

@torch.no_grad()
def teacher_forced_attn(text: str, model, tokenizer, device):
    ids = tokenizer(text)["input_ids"]
    id_tensor = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)

    outputs = model(id_tensor, output_attentions=True)
    logits = outputs.logits[0].float()
    lp = F.log_softmax(logits, dim=-1)

    T = len(ids)
    H = np.zeros(T, dtype=np.float64)
    for t in range(T - 1):
        H[t] = float(-lp[t, ids[t + 1]])

    # Keep only L4 to avoid holding all layers in memory during analysis.
    l4_attn = outputs.attentions[LAYER_TARGET][0].cpu().to(torch.float32).numpy()
    # l4_attn: [n_heads, T, T]

    del outputs
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return H, l4_attn, ids


# ── Per-gate-token peak analysis ──────────────────────────────────────────────

def analyse_gate_tokens(H: np.ndarray, l4_attn: np.ndarray, head_idx: int) -> list[dict]:
    """
    For each gate token at position t ≥ MIN_T, record:
      t            : gate token position
      peak_pos     : argmax of attention weight over s ∈ [0, t)
      top1_weight  : attention weight at peak_pos
      top3_weight  : sum of top-3 attention weights
      offset       : t - peak_pos  (how far back the peak is)
    """
    gates = detect_gates(H, theta_gate=THETA_GATE, theta_prom=THETA_PROM)
    gate_positions = sorted(g.t for g in gates if g.t >= MIN_T)

    records = []
    for t in gate_positions:
        attn_vec = l4_attn[head_idx, t, :t].astype(np.float64)   # causal slice [0..t)
        if len(attn_vec) == 0:
            continue

        order     = np.argsort(attn_vec)[::-1]
        peak_pos  = int(order[0])
        top1_w    = float(attn_vec[peak_pos])
        top3_w    = float(attn_vec[order[:3]].sum())
        offset    = t - peak_pos

        records.append({
            "t":           t,
            "peak_pos":    peak_pos,
            "top1_weight": top1_w,
            "top3_weight": top3_w,
            "offset":      offset,
        })
    return records


def aggregate_records(records: list[dict]) -> dict:
    if not records:
        return {"n_gates": 0}

    t_arr        = np.array([r["t"]           for r in records], dtype=np.float64)
    peak_arr     = np.array([r["peak_pos"]    for r in records], dtype=np.float64)
    top1_arr     = np.array([r["top1_weight"] for r in records], dtype=np.float64)
    top3_arr     = np.array([r["top3_weight"] for r in records], dtype=np.float64)
    offset_arr   = np.array([r["offset"]      for r in records], dtype=np.float64)

    if len(t_arr) > 1:
        corr_matrix = np.corrcoef(t_arr, peak_arr)
        corr        = float(corr_matrix[0, 1])
    else:
        corr = float("nan")

    bos_frac = float((peak_arr < 30).mean())   # fraction of gate tokens peaking near BOS

    return {
        "n_gates":         len(records),
        "mean_peak_pos":   float(np.mean(peak_arr)),
        "mean_top1_weight":float(np.mean(top1_arr)),
        "mean_top3_weight":float(np.mean(top3_arr)),
        "mean_offset":     float(np.mean(offset_arr)),
        "median_offset":   float(np.median(offset_arr)),
        "corr_t_peakpos":  corr,
        "bos_frac":        bos_frac,
    }


# ── Printing helpers ──────────────────────────────────────────────────────────

def verdict(cond, label, detail=""):
    status = "CONFIRMED    " if cond else "NOT CONFIRMED"
    suffix = f"  ({detail})" if detail else ""
    print(f"  {status}  {label}{suffix}")
    return cond


def print_agg(label: str, agg: dict):
    if agg.get("n_gates", 0) == 0:
        print(f"    {label}: no gate tokens")
        return
    print(
        f"    {label}: n={agg['n_gates']:4d}  "
        f"mean_peak={agg['mean_peak_pos']:6.1f}  "
        f"mean_offset={agg['mean_offset']:6.1f}  "
        f"median_offset={agg['median_offset']:6.1f}  "
        f"r(t,peak)={agg['corr_t_peakpos']:+.3f}  "
        f"top1={agg['mean_top1_weight']:.3f}  "
        f"top3={agg['mean_top3_weight']:.3f}  "
        f"bos_frac={agg['bos_frac']:.2f}"
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--steps", nargs="+", default=CHECKPOINTS)
    parser.add_argument("--texts", nargs="+", default=list(TEXTS),
                        choices=list(TEXTS))
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}  texts={args.texts}  steps={args.steps}  "
          f"layer=L{LAYER_TARGET}  heads={list(HEADS)}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # results[(step, text, head_name)] = {"records": [...], "agg": {...}}
    results: dict = {}

    for step in args.steps:
        ckpt_path = MODEL_DIR / step
        if not ckpt_path.exists():
            print(f"\n  {step}: checkpoint not on disk — skip", flush=True)
            continue

        print(f"\n{'='*60}", flush=True)
        print(f"Checkpoint: {step}", flush=True)

        tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt_path), torch_dtype=dtype,
            attn_implementation="eager",
        ).eval().to(device)

        for text_name in args.texts:
            print(f"\n  Text: {text_name}", flush=True)
            H, l4_attn, ids = teacher_forced_attn(
                TEXTS[text_name], model, tokenizer, device
            )
            T = len(ids)
            gates = detect_gates(H, theta_gate=THETA_GATE, theta_prom=THETA_PROM)
            n_gate = sum(1 for g in gates if g.t >= MIN_T)
            print(f"    T={T}  n_gate (≥MIN_T)={n_gate}", flush=True)

            for head_name, head_idx in HEADS.items():
                records = analyse_gate_tokens(H, l4_attn, head_idx)
                agg     = aggregate_records(records)
                results[(step, text_name, head_name)] = {
                    "records": records,
                    "agg":     agg,
                }
                print_agg(f"    L{LAYER_TARGET}{head_name}", agg)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not results:
        print("No results.")
        return

    # ── Summary table ─────────────────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("SUMMARY — scatter statistics per (step, text, head)")
    print()
    header = f"  {'step':>10}  {'text':>8}  {'head':>4}  {'n':>5}  "
    header += f"{'mean_peak':>10}  {'mean_off':>9}  {'r(t,pk)':>8}  "
    header += f"{'top1':>5}  {'bos_frac':>9}"
    print(header)
    for (step, text_name, head_name), v in results.items():
        a = v["agg"]
        if a.get("n_gates", 0) == 0:
            continue
        print(
            f"  {step:>10}  {text_name:>8}  {head_name:>4}  {a['n_gates']:>5}  "
            f"{a['mean_peak_pos']:>10.1f}  {a['mean_offset']:>9.1f}  "
            f"{a['corr_t_peakpos']:>8.3f}  "
            f"{a['mean_top1_weight']:>5.3f}  {a['bos_frac']:>9.2f}"
        )

    # ── Scatter printout for primary case ─────────────────────────────────────
    # Print (t, peak_pos, offset) for h5 seqB step4000 to allow manual inspection.

    primary = results.get(("step4000", "seqB", "h5"))
    if primary and primary["records"]:
        print(f"\n\n{'='*80}")
        print("SCATTER — h5, seqB, step4000  (t, peak_pos, offset)")
        print(f"  {'t':>6}  {'peak_pos':>8}  {'offset':>7}  {'top1':>5}  {'top3':>5}")
        for r in primary["records"][:60]:   # first 60 gate tokens
            print(f"  {r['t']:>6}  {r['peak_pos']:>8}  {r['offset']:>7}  "
                  f"{r['top1_weight']:>5.3f}  {r['top3_weight']:>5.3f}")
        if len(primary["records"]) > 60:
            print(f"  ... ({len(primary['records']) - 60} more rows in JSON)")

    # ── Prediction verdicts ────────────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("PREDICTION VERDICTS")
    print()

    def get_agg(step, text, head):
        v = results.get((step, text, head))
        return v["agg"] if v else None

    h5_s4 = get_agg("step4000", "seqB",      "h5")
    h5_s1 = get_agg("step1000", "seqB",      "h5")
    h1_s4 = get_agg("step4000", "seqB",      "h1")
    h7_s4 = get_agg("step4000", "seqB",      "h7")
    h5_t4 = get_agg("step4000", "topology",  "h5")

    # F1: induction hypothesis — r > 0.5 AND mean offset > 50
    if h5_s4 and h5_s4["n_gates"] > 0:
        c1 = h5_s4["corr_t_peakpos"] > 0.5 and h5_s4["mean_offset"] > 50
        verdict(c1, "F1  h5 seqB step4000: r(t,peak) > 0.5 AND mean_offset > 50 (H-induction)",
                detail=f"r={h5_s4['corr_t_peakpos']:+.3f}  mean_offset={h5_s4['mean_offset']:.1f}")
    else:
        print("  —  F1 skipped (no data)")

    # F2: BOS falsification — mean_peak_pos < 30 AND r < 0.2
    if h5_s4 and h5_s4["n_gates"] > 0:
        c2 = h5_s4["mean_peak_pos"] < 30 and h5_s4["corr_t_peakpos"] < 0.2
        verdict(c2, "F2  h5 seqB step4000: mean_peak_pos < 30 AND r < 0.2 (H-BOS)",
                detail=f"mean_peak={h5_s4['mean_peak_pos']:.1f}  r={h5_s4['corr_t_peakpos']:+.3f}")
    else:
        print("  —  F2 skipped (no data)")

    # F3: emergence — step4000 shows larger mean_offset and/or r than step1000
    if h5_s4 and h5_s1 and h5_s4["n_gates"] > 0 and h5_s1["n_gates"] > 0:
        c3 = (h5_s4["corr_t_peakpos"] > h5_s1["corr_t_peakpos"] or
              h5_s4["mean_offset"]     > h5_s1["mean_offset"])
        verdict(c3, "F3  h5 seqB: step4000 pattern stronger than step1000 (emergence)",
                detail=(f"step1000 r={h5_s1['corr_t_peakpos']:+.3f} off={h5_s1['mean_offset']:.1f}  "
                        f"step4000 r={h5_s4['corr_t_peakpos']:+.3f} off={h5_s4['mean_offset']:.1f}"))
    else:
        print("  —  F3 skipped (missing step1000 or step4000 data)")

    # F4: local head control — h1 step4000 seqB mean offset < 20
    for ctrl_name, ctrl_agg in [("h1", h1_s4), ("h7", h7_s4)]:
        if ctrl_agg and ctrl_agg["n_gates"] > 0:
            c4 = ctrl_agg["mean_offset"] < 20
            verdict(c4, f"F4  {ctrl_name} seqB step4000: mean_offset < 20 (local-head control)",
                    detail=f"mean_offset={ctrl_agg['mean_offset']:.1f}")

    # F5: topology control — h5 topology top1_weight lower than seqB
    if h5_s4 and h5_t4 and h5_s4["n_gates"] > 0 and h5_t4["n_gates"] > 0:
        c5 = h5_t4["mean_top1_weight"] < h5_s4["mean_top1_weight"]
        verdict(c5, "F5  h5 topology step4000: mean_top1_weight lower than seqB (control)",
                detail=(f"topology={h5_t4['mean_top1_weight']:.3f}  "
                        f"seqB={h5_s4['mean_top1_weight']:.3f}"))
    else:
        print("  —  F5 skipped (missing topology data)")

    # ── Save ──────────────────────────────────────────────────────────────────

    if not args.no_save:
        payload = {
            "results": {
                f"{step}/{text}/{head}": {
                    "agg": v["agg"],
                    "records": v["records"],
                }
                for (step, text, head), v in results.items()
            },
            "meta": {
                "model":      "pythia-70m",
                "layer":      LAYER_TARGET,
                "heads":      HEADS,
                "steps":      args.steps,
                "texts":      args.texts,
                "MIN_T":      MIN_T,
                "THETA_GATE": float(THETA_GATE),
                "THETA_PROM": float(THETA_PROM),
            },
        }
        out_path = OUT_DIR / "attn_h5_map.json"
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
