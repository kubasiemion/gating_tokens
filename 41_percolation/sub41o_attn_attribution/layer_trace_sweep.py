#!/usr/bin/env python3
"""
layer_trace_sweep.py — Sub-41o v2, Part B: checkpoint sweep, all-layer trace.

For each training checkpoint, for each letter, run the short-context query and
record the logit-lens trace at every layer. Primary question: at which training
step and at which layer does letter-orth information first crystallise?

Context: "A is for ant, B is for bear, C is for cat, D is for dog,\n{L} is for"
pred_pos: last token position ("for")

Per checkpoint × letter, records:
  trace[i] = {top1, H, orth}   for i = 0 (embedding) to n_layers (after last layer)
  prod_L    = layer convention: first hidden-state with orth is hs[prod_L+1],
              so prod_L = hs_idx − 1.  −1 = embedding already orth; None = no orth.
  tier      = 1/2/3 at the final hidden state

Usage:
    python3 sub41o_attn_attribution/layer_trace_sweep.py --device cuda
    python3 sub41o_attn_attribution/layer_trace_sweep.py --device cuda --sizes 160m 410m
    python3 sub41o_attn_attribution/layer_trace_sweep.py --device cuda --steps step143000 step100000
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

HERE      = Path(__file__).parent
OUT_DIR   = HERE / "results"
CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

MODEL_SIZES = {"160m": "pythia-160m", "410m": "pythia-410m"}
SIZE_ORDER  = ["160m", "410m"]

ALL_STEPS = [
    "step0", "step1", "step2", "step4", "step8", "step16", "step32", "step64",
    "step128", "step256", "step512", "step1000", "step2000", "step3000",
    "step4000", "step5000", "step6000", "step7000", "step8000", "step9000",
    "step16000", "step32000", "step64000", "step100000", "step143000",
]

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
WARMUP  = "A is for ant, B is for bear, C is for cat, D is for dog,"


def build_short_query(letter: str) -> str:
    return f"{WARMUP}\n{letter} is for"


def ll_full(h: torch.Tensor, ln_w, ln_b, Wu, k=5):
    """Logit-lens decode: return top1 token str, H, orth, plus top-k for tier."""
    h_norm = F.layer_norm(h.float(), (h.shape[-1],), ln_w, ln_b)
    logits = h_norm @ Wu
    lp     = F.log_softmax(logits, dim=-1)
    top_lp, top_ids = torch.topk(lp, k=k)
    return top_ids.cpu(), top_lp.float().cpu()


def is_orth(tok_str: str, letter: str) -> bool:
    s = tok_str.lstrip()
    return bool(s) and s[0].lower() == letter.lower()


@torch.no_grad()
def trace_letter(letter, model, tokenizer, device, ln_w, ln_b, Wu):
    text = build_short_query(letter)
    ids  = tokenizer(text)["input_ids"]
    id_t = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)

    out = model(id_t, output_hidden_states=True)
    hs  = [s[0].float().cpu() for s in out.hidden_states]   # len = n_layers + 1

    pred_pos = len(ids) - 1

    trace = []
    for idx, h in enumerate(hs):
        top_ids, top_lp = ll_full(h[pred_pos], ln_w, ln_b, Wu, k=5)
        top1_str = tokenizer.decode([int(top_ids[0])]).lstrip()
        H_top1   = float(-top_lp[0])
        orth     = is_orth(top1_str, letter)
        trace.append({"idx": idx, "top1": top1_str, "H": round(H_top1, 3), "orth": orth})

    # producing layer
    first_orth_idx = next((t["idx"] for t in trace if t["orth"]), None)
    prod_L = (first_orth_idx - 1) if first_orth_idx is not None else None

    # tier: use actual model output logits (not logit lens) to match sub-41m measurement
    actual_lp = F.log_softmax(out.logits[0][pred_pos].float().cpu(), dim=-1)
    top_lp_act, top_ids_act = torch.topk(actual_lp, k=5)
    top5_strs = [tokenizer.decode([int(i)]).lstrip() for i in top_ids_act]
    final_top1_act = top5_strs[0]
    final_H_act    = float(-top_lp_act[0])
    final_orth_act = is_orth(final_top1_act, letter)
    top5_orth      = any(is_orth(s, letter) for s in top5_strs)
    if final_orth_act and final_H_act < 2.0:
        tier = 1
    elif final_orth_act or top5_orth:
        tier = 2
    else:
        tier = 3

    return dict(
        letter     = letter,
        prod_L     = prod_L,
        tier       = tier,
        final_H    = round(final_H_act, 3),
        final_orth = final_orth_act,
        final_top1 = final_top1_act,
        trace      = trace,
    )


# ── printing ──────────────────────────────────────────────────────────────────

def step_num(s: str) -> int:
    return int(s.replace("step", ""))


def print_prod_layer_table(records, size, steps_run):
    """Table: rows = checkpoints, cols = letters, cells = producing layer."""
    idx = {(r["step"], r["letter"]): r for r in records if r["size"] == size}
    if not idx:
        return

    col_w = 4
    header = f"{'step':>10}  " + "".join(f"{L:>{col_w}}" for L in LETTERS)
    print(f"\n{'='*100}")
    print(f"  Producing layer (first hidden-state with orth − 1) — {size} short context")
    print(f"  Legend: number = layer, 'e' = embedding already orth, '-' = no orth at any layer")
    print(header)
    print("  " + "-" * (10 + col_w * 26))

    for step in steps_run:
        row = f"{step:>10}  "
        for L in LETTERS:
            r = idx.get((step, L))
            if r is None:
                cell = "-"
            elif r["prod_L"] is None:
                cell = "-"
            elif r["prod_L"] == -1:
                cell = "e"
            else:
                cell = str(r["prod_L"])
            row += f"{cell:>{col_w}}"
        print(row)


def print_tier_table(records, size, steps_run):
    """Table: rows = checkpoints, cols = letters, cells = tier (1/2/3)."""
    idx = {(r["step"], r["letter"]): r for r in records if r["size"] == size}
    if not idx:
        return

    col_w = 3
    header = f"{'step':>10}  " + "".join(f"{L:>{col_w}}" for L in LETTERS)
    print(f"\n{'='*100}")
    print(f"  Tier at final layer — {size} short context")
    print(f"  1=★ confident orth  2=~ weak orth  3=✗ no orth")
    print(header)
    print("  " + "-" * (10 + col_w * 26))

    tier_sym = {1: "★", 2: "~", 3: "✗", None: "-"}
    for step in steps_run:
        row = f"{step:>10}  "
        for L in LETTERS:
            r = idx.get((step, L))
            cell = tier_sym.get(r["tier"] if r else None, "-")
            row += f"{cell:>{col_w}}"
        print(row)


def print_t1_emergence(records, size, steps_run):
    """For each letter, print the first step at which T1 is reached."""
    idx = {(r["step"], r["letter"]): r for r in records if r["size"] == size}
    first_t1: dict[str, str | None] = {L: None for L in LETTERS}
    for step in steps_run:
        for L in LETTERS:
            r = idx.get((step, L))
            if r and r["tier"] == 1 and first_t1[L] is None:
                first_t1[L] = step

    print(f"\n{'='*100}")
    print(f"  First checkpoint at T1 — {size}")
    print(f"  {'L':>2}  {'first T1':>12}  {'top1 at final':>16}  {'prod_L at final':>16}")
    print("  " + "-" * 60)
    for L in LETTERS:
        s = first_t1[L]
        r_final = idx.get(("step143000", L)) or idx.get((steps_run[-1], L))
        top1f  = r_final["final_top1"] if r_final else "-"
        plf    = str(r_final["prod_L"]) if r_final and r_final["prod_L"] is not None else "-"
        sym    = "★" if s else " "
        step_s = s if s else "never"
        print(f"  {L:>2}  {step_s:>12}  {top1f:>16}  {plf:>16}  {sym}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--sizes", nargs="+", default=["410m"], choices=list(MODEL_SIZES))
    parser.add_argument("--steps", nargs="+", default=ALL_STEPS)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}  sizes={args.sizes}", flush=True)
    print(f"Steps ({len(args.steps)}): {args.steps}", flush=True)

    all_records = []
    steps_run_by_size: dict[str, list[str]] = {s: [] for s in args.sizes}

    for size in args.sizes:
        model_name = MODEL_SIZES[size]
        for step in args.steps:
            ckpt = CKPT_BASE / model_name / step
            if not ckpt.exists():
                print(f"  {size} {step} — not on disk, skip", flush=True)
                continue

            print(f"\n{'='*60}\n{model_name}  {step}", flush=True)
            try:
                tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
                model     = GPTNeoXForCausalLM.from_pretrained(
                    str(ckpt), torch_dtype=torch.float16).eval().to(device)
            except Exception as e:
                print(f"  SKIP (load error): {e}", flush=True)
                continue

            ln_w = model.gpt_neox.final_layer_norm.weight.float().detach().cpu()
            ln_b = model.gpt_neox.final_layer_norm.bias.float().detach().cpu()
            Wu   = model.embed_out.weight.float().detach().cpu().T

            step_records = []
            for L in LETTERS:
                r = trace_letter(L, model, tokenizer, device, ln_w, ln_b, Wu)
                r["size"] = size
                r["step"] = step
                step_records.append(r)

            t_counts = {1: 0, 2: 0, 3: 0}
            for r in step_records:
                t_counts[r["tier"]] += 1
            t1_letters = [r["letter"] for r in step_records if r["tier"] == 1]
            print(f"  T1={t_counts[1]}  T2={t_counts[2]}  T3={t_counts[3]}  "
                  f"T1 letters: {' '.join(t1_letters) or 'none'}", flush=True)

            all_records.extend(step_records)
            steps_run_by_size[size].append(step)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    for size in args.sizes:
        sr = steps_run_by_size[size]
        if not sr:
            continue
        print_prod_layer_table(all_records, size, sr)
        print_tier_table(all_records, size, sr)
        print_t1_emergence(all_records, size, sr)

    if not args.no_save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        def _s(o):
            if isinstance(o, dict):       return {str(k): _s(v) for k, v in o.items()}
            if isinstance(o, list):       return [_s(v) for v in o]
            if isinstance(o, np.integer): return int(o)
            if isinstance(o, np.floating): return float(o)
            if isinstance(o, np.ndarray): return o.tolist()
            return o

        fname = f"layer_trace_{'_'.join(args.sizes)}.json"
        p = OUT_DIR / fname
        with open(p, "w") as f:
            json.dump(_s(all_records), f, indent=2)
        print(f"\nSaved → {p}", flush=True)


if __name__ == "__main__":
    main()
