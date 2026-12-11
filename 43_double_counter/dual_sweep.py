#!/usr/bin/env python3
"""
dual_sweep.py — Exp 43: both counters incrementing

Tests whether models can track A independently of B when both are live.
Prompt levels:
  alt_A       — strictly alternating A,B,A,B,A; probe A after inc A
  alt_B       — strictly alternating A,B,A,B,B; probe B after inc B
  AA_B_A      — two A, one B, then A; probe A
  A_BB_B      — one A, two B, then B; probe B
  alt_carry_A — alternating, A goes 7→8→9→10; probe A at carry
  alt_carry_B — alternating, B goes 7→8→9→10; probe B at carry
  live_gap_B3 — A frozen at 2 while B increments 3 times, then inc A; probe A
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

MODELS = [
    ("70m",  "pythia-70m/step143000"),
    ("160m", "pythia-160m/step143000"),
    ("410m", "pythia-410m/step143000"),
    ("1b",   "pythia-1b/step143000"),
]

PROMPTS = [
    # (name, prefix, expected)

    # strictly alternating A,B,A,B,A — probe A
    ("alt_A",
     "A:1, B:1, inc A, A:2, B:1, inc B, A:2, B:2, inc A, A:3, B:2, inc B, A:3, B:3, inc A, A:",
     "4"),

    # strictly alternating A,B,A,B,B — probe B
    ("alt_B",
     "A:1, B:1, inc A, A:2, B:1, inc B, A:2, B:2, inc A, A:3, B:2, inc B, A:3, B:3, inc B, A:3, B:",
     "4"),

    # two A then one B, probe A (A incremented more recently than B)
    ("AA_B_A",
     "A:1, B:1, inc A, A:2, B:1, inc A, A:3, B:1, inc B, A:3, B:2, inc A, A:",
     "4"),

    # one A then two B, probe B (B incremented more recently than A)
    ("A_BB_B",
     "A:1, B:1, inc B, A:1, B:2, inc B, A:1, B:3, inc A, A:2, B:3, inc B, A:2, B:",
     "4"),

    # alternating, A at carry boundary (9→10), probe A
    ("alt_carry_A",
     "A:7, B:1, inc A, A:8, B:1, inc B, A:8, B:2, inc A, A:9, B:2, inc B, A:9, B:3, inc A, A:",
     "10"),

    # alternating, B at carry boundary (9→10), probe B
    ("alt_carry_B",
     "A:1, B:7, inc B, A:1, B:8, inc A, A:2, B:8, inc B, A:2, B:9, inc A, A:3, B:9, inc B, A:3, B:",
     "10"),

    # live gap: A frozen at 2 while B increments 3 times, then inc A
    # A:2 appears 4 times passively; last digit before inc A is B:4
    ("live_gap_B3",
     "A:1, B:1, inc A, A:2, B:1, inc B, A:2, B:2, inc B, A:2, B:3, inc B, A:2, B:4, inc A, A:",
     "3"),
]


def top5_str(logits, tok):
    probs = F.softmax(logits.float(), dim=-1)
    top = probs.topk(5)
    return "  ".join(
        f"{repr(tok.decode([i]))}:{p:.3f}"
        for p, i in zip(top.values.tolist(), top.indices.tolist())
    )


@torch.no_grad()
def run_model(model_tag, ckpt_rel):
    ckpt  = CKPT_BASE / ckpt_rel
    tok   = AutoTokenizer.from_pretrained(str(ckpt))
    model = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt), torch_dtype=torch.float16
    ).eval().to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device

    ln_w = model.gpt_neox.final_layer_norm.weight.float().cpu()
    ln_b = model.gpt_neox.final_layer_norm.bias.float().cpu()
    Wu   = model.embed_out.weight.float().cpu().T

    results = {}
    for name, prefix, expected in PROMPTS:
        prefix_ids = tok(prefix)["input_ids"]
        full_ids   = tok(prefix + expected)["input_ids"]
        target_id  = full_ids[len(prefix_ids)]
        pred_pos   = len(prefix_ids) - 1

        id_t = torch.tensor(prefix_ids, dtype=torch.long).unsqueeze(0).to(device)
        out  = model(id_t, output_hidden_states=True)

        logits_final = out.logits[0, pred_pos].float().cpu()
        p_correct    = float(F.log_softmax(logits_final, dim=-1)[target_id].exp())
        t5           = top5_str(logits_final, tok)

        prod_L = None
        for hs_idx, hs in enumerate(out.hidden_states):
            h      = hs[0, pred_pos].float().cpu()
            logits = F.layer_norm(h, (h.shape[-1],), ln_w, ln_b) @ Wu
            if int((logits > logits[target_id]).sum()) < 3:
                prod_L = hs_idx - 1
                break

        results[name] = {
            "p_correct": round(p_correct, 4),
            "prod_L":    prod_L,
            "n_tokens":  len(prefix_ids),
            "target":    tok.decode([target_id]),
            "top5":      t5,
        }

    del model
    return results


def main():
    all_results = {}

    for model_tag, ckpt_rel in MODELS:
        print(f"\n{'='*72}")
        print(f"  {model_tag}")
        print(f"{'='*72}")
        print(f"  {'prompt':<16}  {'p_correct':>10}  {'prod_L':>7}  top5")
        print(f"  {'-'*72}")

        res = run_model(model_tag, ckpt_rel)
        all_results[model_tag] = res

        for name, r in res.items():
            print(f"  {name:<16}  {r['p_correct']:>10.4f}  {str(r['prod_L']):>7}  {r['top5']}")

    out_path = Path(__file__).parent / "results" / "dual_sweep.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
