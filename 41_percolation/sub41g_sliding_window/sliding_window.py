#!/usr/bin/env python3
"""
sliding_window.py — Sub-41g: test whether k≈15 tokens of context suffice
for counting continuation after fossilization.

Pre-registered predictions (see README):
  G1: step4000, N=950: H(k=20) < H(full) + 0.5 nats
  G2: step1000, N=950: H(k=20) > H(full) + 1.0 nat
  G3: step4000, H(N=999, k=20) > H(N=950, k=20)  (carry harder at short context)
  G4: step4000, H(N=999, full) ≈ H(N=950, full)  (carry easy at full context)
  G5: convergence window k* for N=950 smaller than for N=999 at step4000
  G6: H(N=1000, k=20, step4000) ≈ H(N=950, k=20, step4000)  (post-carry recovery)

Usage (from 41_percolation/):
    python3 sub41g_sliding_window/sliding_window.py --device cuda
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

sys.path.insert(0, str(EXP_DIR / "36_carry_tree"))
from carry_tree import count_text

CKPT_BASE = EXP_DIR / "32_strata_gates" / "checkpoints" / "pythia-70m"

# ── Config ─────────────────────────────────────────────────────────────────────

CHECKPOINTS = ["step1000", "step4000", "step143000"]

# N values to probe: mid-sequence non-carry, pre-carry approach, structural carry,
# and post-carry.
PROBE_NS = [950, 997, 998, 999, 1000]

# Context sizes in tokens (k=0 means "full context from start").
WINDOW_TOKENS = [4, 8, 12, 16, 20, 30, 50]   # "full" is added programmatically

# seqB = counting from 900 to 1020.
TEXT = count_text(900, 1020)

# Convergence threshold: H(truncated) is "converged" if within this many nats of H(full).
CONVERGE_THRESH = 0.5


# ── Probe detection ───────────────────────────────────────────────────────────

def find_probe_positions(full_ids: list[int], tokenizer) -> dict[int, int]:
    """
    Find the token position of '.' in 'State is N.' for each probe N.
    Returns {N: token_position_of_period}.
    """
    positions = {}
    for n in PROBE_NS:
        search_str = f"\nState is {n}."
        search_ids = tokenizer(search_str, add_special_tokens=False)["input_ids"]
        period_id = search_ids[-1]   # should be "." (id 15)
        # Find subsequence in full_ids
        found = False
        for i in range(len(full_ids) - len(search_ids) + 1):
            if full_ids[i : i + len(search_ids)] == search_ids:
                positions[n] = i + len(search_ids) - 1   # position of "."
                found = True
                break
        if not found:
            print(f"  WARNING: could not find period for N={n}")
    return positions


# ── Single-probe forward pass ─────────────────────────────────────────────────

@torch.no_grad()
def h_with_context(model, full_ids: list[int], probe_t: int,
                   context_start: int, device: torch.device) -> float:
    """
    Compute H = -log P(full_ids[probe_t+1] | full_ids[context_start:probe_t+1]).
    """
    ids_slice = full_ids[context_start : probe_t + 1]
    target_in_slice = probe_t - context_start   # index of probe token within slice

    id_tensor = torch.tensor(ids_slice, dtype=torch.long).unsqueeze(0).to(device)
    logits = model(id_tensor).logits[0].float()         # [len_slice, vocab]
    lp = F.log_softmax(logits, dim=-1)

    next_id = full_ids[probe_t + 1]
    return float(-lp[target_in_slice, next_id])


# ── Printing helpers ──────────────────────────────────────────────────────────

def verdict(cond, label, detail=""):
    status = "CONFIRMED    " if cond else "NOT CONFIRMED"
    suffix = f"  ({detail})" if detail else ""
    print(f"  {status}  {label}{suffix}")
    return cond


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--steps", nargs="+", default=CHECKPOINTS)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}  steps={args.steps}  probe_Ns={PROBE_NS}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Tokenize once — all Pythia checkpoints share the tokenizer.
    ckpt0 = CKPT_BASE / args.steps[0]
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt0))
    full_ids = tokenizer(TEXT)["input_ids"]

    probe_positions = find_probe_positions(full_ids, tokenizer)
    print(f"\nProbe positions:", flush=True)
    for n, t in sorted(probe_positions.items()):
        nxt = tokenizer.decode([full_ids[t + 1]])
        print(f"  N={n}: pos={t}  next_tok={repr(nxt)}", flush=True)

    # results[(step, N, k)] = H value.  k="full" for full context.
    results: dict = {}

    for step in args.steps:
        ckpt_path = CKPT_BASE / step
        if not ckpt_path.exists():
            print(f"\n  {step}: not on disk — skip", flush=True)
            continue

        print(f"\n{'='*60}", flush=True)
        print(f"Checkpoint: {step}", flush=True)

        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt_path), torch_dtype=dtype,
        ).eval().to(device)

        for n, probe_t in sorted(probe_positions.items()):
            print(f"\n  N={n}  (probe_t={probe_t})", flush=True)

            # Full context.
            h_full = h_with_context(model, full_ids, probe_t, 0, device)
            results[(step, n, "full")] = h_full
            print(f"    full: H={h_full:.4f}", flush=True)

            # Truncated windows.
            for k in WINDOW_TOKENS:
                if k > probe_t:
                    continue   # window would extend before sequence start
                context_start = probe_t - k
                h = h_with_context(model, full_ids, probe_t, context_start, device)
                results[(step, n, k)] = h
                delta = h - h_full
                print(f"    k={k:3d}: H={h:.4f}  Δ={delta:+.4f}", flush=True)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ── Summary table ─────────────────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("H AT PROBE POSITIONS — per (step, N, window_k)")
    print()

    col_keys = WINDOW_TOKENS + ["full"]
    header = f"  {'step':>12}  {'N':>5}" + "".join(f"  k={k:>3}" for k in WINDOW_TOKENS) + "   full"
    print(header)

    for step in args.steps:
        for n in PROBE_NS:
            if (step, n, "full") not in results:
                continue
            row = f"  {step:>12}  {n:>5}"
            for k in WINDOW_TOKENS:
                val = results.get((step, n, k))
                row += f"  {val:>5.2f}" if val is not None else "    — "
            row += f"  {results[(step, n, 'full')]:>5.2f}"
            print(row)
        print()

    # ── Delta from full: how much does truncation cost? ────────────────────────

    print(f"\n{'='*80}")
    print("DELTA from full context (H_trunc - H_full)")
    print()

    print(header.replace("k=", "Δk"))
    for step in args.steps:
        for n in PROBE_NS:
            h_full = results.get((step, n, "full"))
            if h_full is None:
                continue
            row = f"  {step:>12}  {n:>5}"
            for k in WINDOW_TOKENS:
                val = results.get((step, n, k))
                row += f"  {val - h_full:>+5.2f}" if val is not None else "    — "
            row += "   0.00"
            print(row)
        print()

    # ── Convergence k* ────────────────────────────────────────────────────────

    print(f"\n{'='*80}")
    print(f"CONVERGENCE k* = smallest k with H(k) < H(full) + {CONVERGE_THRESH}")
    print()

    for step in args.steps:
        for n in PROBE_NS:
            h_full = results.get((step, n, "full"))
            if h_full is None:
                continue
            threshold = h_full + CONVERGE_THRESH
            k_star = None
            for k in WINDOW_TOKENS:
                val = results.get((step, n, k))
                if val is not None and val < threshold:
                    k_star = k
                    break
            star_str = str(k_star) if k_star is not None else f">{WINDOW_TOKENS[-1]}"
            print(f"  {step:>12}  N={n}: k*={star_str:>4}  (H_full={h_full:.3f}  thresh={threshold:.3f})")
        print()

    # ── Prediction verdicts ────────────────────────────────────────────────────

    print(f"\n{'='*80}")
    print("PREDICTION VERDICTS")
    print()

    h = results   # shorthand

    # G1: step4000, N=950, k=20 within 0.5 nats of full
    h1k20 = h.get(("step4000", 950, 20))
    h1full = h.get(("step4000", 950, "full"))
    if h1k20 is not None and h1full is not None:
        c1 = h1k20 < h1full + CONVERGE_THRESH
        verdict(c1, "G1  step4000, N=950: H(k=20) < H(full) + 0.5 nats (window sufficient)",
                detail=f"H(k=20)={h1k20:.3f}  H(full)={h1full:.3f}  Δ={h1k20-h1full:+.3f}")
    else:
        print("  —  G1 skipped (missing data)")

    # G2: step1000, N=950, k=20 more than 1.0 nat above full
    h2k20 = h.get(("step1000", 950, 20))
    h2full = h.get(("step1000", 950, "full"))
    if h2k20 is not None and h2full is not None:
        c2 = h2k20 > h2full + 1.0
        verdict(c2, "G2  step1000, N=950: H(k=20) > H(full) + 1.0 nat (window insufficient pre-fossilization)",
                detail=f"H(k=20)={h2k20:.3f}  H(full)={h2full:.3f}  Δ={h2k20-h2full:+.3f}")
    else:
        print("  —  G2 skipped (missing data)")

    # G3: step4000, H(N=999, k=20) > H(N=950, k=20)
    h3_carry = h.get(("step4000", 999, 20))
    h3_flat  = h.get(("step4000", 950, 20))
    if h3_carry is not None and h3_flat is not None:
        c3 = h3_carry > h3_flat
        verdict(c3, "G3  step4000: H(N=999, k=20) > H(N=950, k=20)  (carry harder at short context)",
                detail=f"carry={h3_carry:.3f}  flat={h3_flat:.3f}")
    else:
        print("  —  G3 skipped (missing data)")

    # G4: step4000, H(N=999, full) ≈ H(N=950, full)  — within 1.0 nat
    h4_carry = h.get(("step4000", 999, "full"))
    h4_flat  = h.get(("step4000", 950, "full"))
    if h4_carry is not None and h4_flat is not None:
        c4 = abs(h4_carry - h4_flat) < 1.0
        verdict(c4, "G4  step4000: |H(N=999, full) - H(N=950, full)| < 1.0 nat  (carry easy at full context)",
                detail=f"carry={h4_carry:.3f}  flat={h4_flat:.3f}  |Δ|={abs(h4_carry-h4_flat):.3f}")
    else:
        print("  —  G4 skipped (missing data)")

    # G5: convergence k* for N=950 < k* for N=999 at step4000
    def get_kstar(step, n):
        h_full_val = h.get((step, n, "full"))
        if h_full_val is None:
            return None
        for k in WINDOW_TOKENS:
            val = h.get((step, n, k))
            if val is not None and val < h_full_val + CONVERGE_THRESH:
                return k
        return float("inf")

    ks_flat  = get_kstar("step4000", 950)
    ks_carry = get_kstar("step4000", 999)
    if ks_flat is not None and ks_carry is not None:
        c5 = ks_flat < ks_carry
        verdict(c5, "G5  step4000: convergence k* for N=950 < k* for N=999",
                detail=f"flat k*={ks_flat}  carry k*={ks_carry}")
    else:
        print("  —  G5 skipped (missing data)")

    # G6: step4000, H(N=1000, k=20) ≈ H(N=950, k=20)  — within 1.0 nat
    h6_post  = h.get(("step4000", 1000, 20))
    h6_flat  = h.get(("step4000", 950,  20))
    if h6_post is not None and h6_flat is not None:
        c6 = abs(h6_post - h6_flat) < 1.0
        verdict(c6, "G6  step4000: |H(N=1000, k=20) - H(N=950, k=20)| < 1.0  (post-carry recovery)",
                detail=f"post-carry={h6_post:.3f}  flat={h6_flat:.3f}  |Δ|={abs(h6_post-h6_flat):.3f}")
    else:
        print("  —  G6 skipped (missing data)")

    # ── Save ──────────────────────────────────────────────────────────────────

    if not args.no_save:
        payload = {
            "results": {
                f"{step}/{n}/{k}": v
                for (step, n, k), v in results.items()
            },
            "probe_positions": {str(n): t for n, t in probe_positions.items()},
            "meta": {
                "model":         "pythia-70m",
                "probe_ns":      PROBE_NS,
                "window_tokens": WINDOW_TOKENS,
                "steps":         args.steps,
                "converge_thresh": CONVERGE_THRESH,
                "text":          "seqB = count_text(900, 1020)",
            },
        }
        out_path = OUT_DIR / "sliding_window.json"
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
