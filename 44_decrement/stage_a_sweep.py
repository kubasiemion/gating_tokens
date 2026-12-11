#!/usr/bin/env python3
"""
stage_a_sweep.py — Exp 44: Decrement, Stage A

Four model sizes × two formats (NL, colon) × prompt variants.
NL format: "State is N. Decrementing to N-1. ..." (from exp 33)
Colon format: "C:N, C:N-1, ..." (implicit decreasing sequence)

Prompt variants:
  nl_inc_baseline  — NL increment, for direct comparison
  nl_dec_mid       — mid-range, no boundary (27→26)
  nl_dec_cross20   — probe requires 20→19 (tens-digit borrow)
  nl_dec_cross10   — probe requires 10→9  (two-digit → one-digit)
  nl_dec_to_zero   — probe target is 0
  nl_dec_thru_zero — state is 0; target first token is ' -'
  colon_inc        — colon increment baseline
  colon_dec_mid    — colon mid-range decrement
  colon_dec_cross20 — colon 20→19
  colon_dec_to_zero — colon approach zero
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
    # ── NL increment baseline ────────────────────────────────────────────────
    ("nl_inc_baseline",
     "State is 4. Incrementing to 5. State is 5. Incrementing to 6. State is 6. Incrementing to",
     " 7"),

    # ── NL decrement ─────────────────────────────────────────────────────────
    # mid-range: no boundary crossing
    ("nl_dec_mid",
     "State is 27. Decrementing to 26. State is 26. Decrementing to 25. State is 25. Decrementing to",
     " 24"),

    # starting at decade border (sequence opens on 30): crosses 20→19
    ("nl_dec_cross20",
     "State is 21. Decrementing to 20. State is 20. Decrementing to 19. State is 19. Decrementing to",
     " 18"),

    # probe crosses 20→19 (probe IS the tens-digit borrow)
    ("nl_dec_probe20",
     "State is 22. Decrementing to 21. State is 21. Decrementing to 20. State is 20. Decrementing to",
     " 19"),

    # probe crosses 10→9 (two-digit → one-digit; hard borrow)
    ("nl_dec_probe10",
     "State is 12. Decrementing to 11. State is 11. Decrementing to 10. State is 10. Decrementing to",
     " 9"),

    # approach zero: target is 0
    ("nl_dec_to_zero",
     "State is 3. Decrementing to 2. State is 2. Decrementing to 1. State is 1. Decrementing to",
     " 0"),

    # through zero: state is 0, target first token is ' -'
    ("nl_dec_thru_zero",
     "State is 2. Decrementing to 1. State is 1. Decrementing to 0. State is 0. Decrementing to",
     " -"),

    # ── Colon / implicit format ───────────────────────────────────────────────
    ("colon_inc",
     "C:4, C:5, C:6, C:7, C:8, C:",
     "9"),

    ("colon_dec_mid",
     "C:27, C:26, C:25, C:24, C:23, C:",
     "22"),

    # probe crosses 20→19
    ("colon_dec_probe20",
     "C:22, C:21, C:20, C:19, C:18, C:",
     "17"),

    # probe crosses 10→9
    ("colon_dec_probe10",
     "C:12, C:11, C:10, C:9, C:8, C:",
     "7"),

    # approach zero
    ("colon_dec_to_zero",
     "C:4, C:3, C:2, C:1, C:",
     "0"),
]


def top5_str(logits, tok):
    probs = logits.softmax(dim=-1)
    top = probs.topk(5)
    return "  ".join(
        f"{repr(tok.decode([i]))}:{probs[i]:.3f}"
        for i in top.indices.tolist()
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
        ids_p = tok(prefix)["input_ids"]
        ids_f = tok(prefix + expected)["input_ids"]
        if len(ids_f) <= len(ids_p):
            results[name] = {"error": "tokenizer_merge", "top5": ""}
            continue
        target_id = ids_f[len(ids_p)]
        pred_pos  = len(ids_p) - 1

        id_t = torch.tensor(ids_p, dtype=torch.long).unsqueeze(0).to(device)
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
            "n_tokens":  len(ids_p),
            "target":    tok.decode([target_id]),
            "top5":      t5,
        }

    del model
    return results


def main():
    all_results = {}

    for model_tag, ckpt_rel in MODELS:
        print(f"\n{'='*75}")
        print(f"  {model_tag}")
        print(f"{'='*75}")
        print(f"  {'prompt':<25}  {'p_correct':>10}  {'prod_L':>7}  top5")
        print(f"  {'-'*75}")

        res = run_model(model_tag, ckpt_rel)
        all_results[model_tag] = res

        for name, r in res.items():
            if "error" in r:
                print(f"  {name:<25}  {'(tok merge)':>10}")
            else:
                print(f"  {name:<25}  {r['p_correct']:>10.4f}  {str(r['prod_L']):>7}  {r['top5']}")

    out_path = Path(__file__).parent / "results" / "stage_a.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
