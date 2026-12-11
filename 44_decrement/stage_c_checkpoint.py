#!/usr/bin/env python3
"""
stage_c_checkpoint.py — Exp 44: Checkpoint sweep for decrement formation

When does the decrement circuit form relative to the increment circuit?

Models: 160m (13 checkpoints), 410m (20 checkpoints). 1b skipped (only step143000).
Prompts: nl_inc_baseline, nl_dec_mid, nl_dec_to_zero
Metric: p_correct (float32 throughout for clean logits)
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

MODELS = {
    "160m": [
        "step0", "step64", "step128", "step256", "step512",
        "step1000", "step2000", "step4000", "step5000", "step8000",
        "step16000", "step32000", "step143000",
    ],
    "410m": [
        "step0", "step1", "step2", "step4", "step8", "step16", "step32",
        "step64", "step128", "step256", "step512",
        "step1000", "step2000", "step4000", "step8000",
        "step16000", "step32000", "step64000", "step100000", "step143000",
    ],
}

PROMPTS = [
    ("nl_inc_baseline",
     "State is 4. Incrementing to 5. State is 5. Incrementing to 6. State is 6. Incrementing to",
     " 7"),
    ("nl_dec_mid",
     "State is 27. Decrementing to 26. State is 26. Decrementing to 25. State is 25. Decrementing to",
     " 24"),
    ("nl_dec_to_zero",
     "State is 3. Decrementing to 2. State is 2. Decrementing to 1. State is 1. Decrementing to",
     " 0"),
]


@torch.no_grad()
def probe_checkpoint(ckpt_path):
    tok   = AutoTokenizer.from_pretrained(str(ckpt_path))
    model = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt_path), torch_dtype=torch.float32,
    ).eval().to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device

    results = {}
    for pname, prefix, expected in PROMPTS:
        ids_p     = tok(prefix)["input_ids"]
        ids_f     = tok(prefix + expected)["input_ids"]
        if len(ids_f) <= len(ids_p):
            results[pname] = None
            continue
        target_id = ids_f[len(ids_p)]
        pred_pos  = len(ids_p) - 1

        id_t    = torch.tensor(ids_p, dtype=torch.long).unsqueeze(0).to(device)
        logits  = model(id_t).logits[0, pred_pos].cpu()
        p       = float(F.log_softmax(logits, dim=-1)[target_id].exp())
        results[pname] = round(p, 4)

    del model
    torch.cuda.empty_cache()
    return results


def main():
    all_results = {}

    for model_tag, steps in MODELS.items():
        print(f"\n{'='*70}")
        print(f"  {model_tag}")
        print(f"{'='*70}")
        print(f"  {'step':<12}  {'nl_inc':>8}  {'nl_dec_mid':>12}  {'nl_dec_zero':>13}")
        print(f"  {'-'*50}")

        all_results[model_tag] = {}

        for step in steps:
            ckpt_path = CKPT_BASE / f"pythia-{model_tag}" / step
            if not ckpt_path.exists():
                print(f"  {step:<12}  (missing)")
                continue

            res = probe_checkpoint(ckpt_path)
            all_results[model_tag][step] = res

            inc  = res.get("nl_inc_baseline", float("nan"))
            dec  = res.get("nl_dec_mid",      float("nan"))
            zero = res.get("nl_dec_to_zero",  float("nan"))
            print(f"  {step:<12}  {inc:>8.4f}  {dec:>12.4f}  {zero:>13.4f}")

    out_path = Path(__file__).parent / "results" / "stage_c.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
