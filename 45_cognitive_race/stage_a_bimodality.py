#!/usr/bin/env python3
"""
stage_a_bimodality.py — Exp 45: Starting-value variance sweep

Test whether the dec_mid circuit shows bimodal-like variance across starting
values at the regression step (step32000 at 160m).

10 structurally-identical dec_mid prompts (N → N-3, no boundary crossings),
plus inc_baseline and dec_to_zero controls, across 3 checkpoints.
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")
STEPS = ["step16000", "step32000", "step143000"]

# 10 mid-range starting values: N → N-3, no decade crossings in any step
DEC_MID_STARTS = [23, 27, 34, 38, 44, 47, 53, 67, 74, 84]

FIXED_PROMPTS = [
    ("nl_inc_baseline",
     "State is 4. Incrementing to 5. State is 5. Incrementing to 6. State is 6. Incrementing to",
     " 7"),
    ("nl_dec_to_zero",
     "State is 3. Decrementing to 2. State is 2. Decrementing to 1. State is 1. Decrementing to",
     " 0"),
]


def make_dec_mid(N):
    prefix = (f"State is {N}. Decrementing to {N-1}. "
              f"State is {N-1}. Decrementing to {N-2}. "
              f"State is {N-2}. Decrementing to")
    return f"dec_mid_{N}", prefix, f" {N-3}"


@torch.no_grad()
def probe_checkpoint(ckpt_path, prompts):
    tok   = AutoTokenizer.from_pretrained(str(ckpt_path))
    model = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt_path), torch_dtype=torch.float32,
    ).eval().to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device

    results = {}
    for pname, prefix, expected in prompts:
        ids_p = tok(prefix)["input_ids"]
        ids_f = tok(prefix + expected)["input_ids"]
        if len(ids_f) <= len(ids_p):
            results[pname] = None
            continue
        target_id = ids_f[len(ids_p)]
        pred_pos  = len(ids_p) - 1
        id_t      = torch.tensor(ids_p, dtype=torch.long).unsqueeze(0).to(device)
        logits    = model(id_t).logits[0, pred_pos].cpu()
        p         = float(F.log_softmax(logits, dim=-1)[target_id].exp())
        results[pname] = round(p, 4)

    del model
    torch.cuda.empty_cache()
    return results


def main():
    dec_mid_prompts = [make_dec_mid(N) for N in DEC_MID_STARTS]
    all_prompts     = FIXED_PROMPTS + dec_mid_prompts
    all_results     = {}

    col_w = 8
    header = (f"  {'step':<12}  {'inc':>{col_w}}  {'dec_zero':>{col_w}}  |  " +
              "  ".join(f"N={N}".rjust(col_w) for N in DEC_MID_STARTS) +
              f"  |  {'mean':>{col_w}}  {'std':>{col_w}}")
    print(header)
    print("  " + "-" * (len(header) - 2))

    for step in STEPS:
        ckpt = CKPT_BASE / "pythia-160m" / step
        if not ckpt.exists():
            print(f"  {step:<12}  (missing)")
            continue

        res = probe_checkpoint(ckpt, all_prompts)
        all_results[step] = res

        inc  = res.get("nl_inc_baseline") or float("nan")
        zero = res.get("nl_dec_to_zero")  or float("nan")
        vals = [res.get(f"dec_mid_{N}") or float("nan") for N in DEC_MID_STARTS]

        import statistics
        finite = [v for v in vals if v == v]  # filter nan
        mean = statistics.mean(finite) if finite else float("nan")
        std  = statistics.stdev(finite) if len(finite) > 1 else float("nan")

        row = (f"  {step:<12}  {inc:{col_w}.4f}  {zero:{col_w}.4f}  |  " +
               "  ".join(f"{v:{col_w}.4f}" for v in vals) +
               f"  |  {mean:{col_w}.4f}  {std:{col_w}.4f}")
        print(row)

    out_path = Path(__file__).parent / "results" / "stage_a.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
