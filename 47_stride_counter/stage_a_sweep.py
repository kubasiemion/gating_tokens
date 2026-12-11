#!/usr/bin/env python3
"""
stage_a_sweep.py — Exp 47: Stride-2 counting behavioral sweep

Does the model count by 2? Tests decimal and hex stride-2 in parallel,
with and without an explicit "+2: " hint prefix.

Key diagnostic: hint_hex_trap — "0x0f + 2 = 0x11" not "0x10".
The stride-1 carry circuit would output "10"; stride-2 requires "11".
This directly pits the two circuits against each other.

Prompts (cloze format — target is a single discriminating token):

  bare_dec_easy  : "2, 4, 6, 8, 10, "        → "12"   no hint
  hint_dec_easy  : "+2: 2, 4, 6, 8, 10, "    → "12"
  hint_dec_odd   : "+2: 5, 7, 9, 11, 13, "   → "15"   odd start
  hint_dec_tens  : "+2: 6, 8, 10, 12, 14, "  → "16"   crosses 10
  hint_dec_cross : "+2: 96, 98, 100, 102, 10" → "4"   crosses 100 (cloze)

  bare_hex_mid   : "0x02, 0x04, 0x06, 0x08, 0x0a, 0x0"  → "c"  no hint
  hint_hex_mid   : "+2: 0x02, 0x04, 0x06, 0x08, 0x0a, 0x0" → "c"
  hint_hex_carry : "+2: 0x08, 0x0a, 0x0c, 0x0e, 0x10, 0x"  → "12"  post-carry
  hint_hex_trap  : "+2: 0x0b, 0x0d, 0x0f, 0x"             → "11"  stride-1 reflex trap

Models: 70m, 160m, 410m, 1b (step143000).
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

MODELS = ["pythia-70m", "pythia-160m", "pythia-410m", "pythia-1b"]

PROMPTS = [
    # (name, prefix, target)
    # Decimal: prefix ends with comma, target starts with space (both are one BPE token)
    ("bare_dec_easy",  "2, 4, 6, 8, 10,",                        " 12"),
    ("hint_dec_easy",  "+2: 2, 4, 6, 8, 10,",                    " 12"),
    ("hint_dec_odd",   "+2: 5, 7, 9, 11, 13,",                   " 15"),
    ("hint_dec_tens",  "+2: 6, 8, 10, 12, 14,",                  " 16"),
    ("hint_dec_cross", "+2: 96, 98, 100, 102,",                   " 104"),
    # Hex: cloze-cut mid-token (no trailing space needed)
    ("bare_hex_mid",   "0x02, 0x04, 0x06, 0x08, 0x0a, 0x0",      "c"),
    ("hint_hex_mid",   "+2: 0x02, 0x04, 0x06, 0x08, 0x0a, 0x0",  "c"),
    ("hint_hex_carry", "+2: 0x08, 0x0a, 0x0c, 0x0e, 0x10, 0x",   "12"),
    ("hint_hex_trap",  "+2: 0x0b, 0x0d, 0x0f, 0x",               "11"),
]

# What the stride-1 circuit would predict (wrong answers we might see)
STRIDE1_WRONG = {
    "hint_hex_trap":  "10",   # stride-1: 0x0f → 0x10
    "hint_hex_carry": "14",   # stride-1: 0x10 → 0x11, not 0x12
}


@torch.no_grad()
def p_correct(model, id_t, target_id, pred_pos):
    logits = model(id_t).logits[0, pred_pos].float().cpu()
    return float(F.softmax(logits, dim=-1)[target_id])


@torch.no_grad()
def top_tokens(model, id_t, pred_pos, tok, n=3):
    logits = model(id_t).logits[0, pred_pos].float().cpu()
    probs  = F.softmax(logits, dim=-1)
    topk   = probs.topk(n)
    return [(tok.decode([i]), float(p)) for i, p in
            zip(topk.indices.tolist(), topk.values.tolist())]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_results = {}

    # Verify tokenizations once
    ref_tok = AutoTokenizer.from_pretrained(
        str(CKPT_BASE / "pythia-410m" / "step143000")
    )
    print("=== Token boundary checks ===")
    for name, prefix, target in PROMPTS:
        ids_p    = ref_tok(prefix)["input_ids"]
        ids_full = ref_tok(prefix + target)["input_ids"]
        tid      = ids_full[len(ids_p)]
        check    = ref_tok(target)["input_ids"]
        ok = "✓" if check == [tid] else "✗"
        print(f"  {ok}  {name:<22}  prefix_len={len(ids_p):2d}  "
              f"target={repr(target)} → tok={repr(ref_tok.decode([tid]))}")
        if check != [tid]:
            print(f"       WARNING: target tokenizes as {check}, "
                  f"got {tid} at boundary")

    print()

    for model_name in MODELS:
        ckpt = CKPT_BASE / model_name / "step143000"
        print(f"\n{'='*65}")
        print(f"  {model_name}")
        print(f"{'='*65}")

        tok   = AutoTokenizer.from_pretrained(str(ckpt))
        model = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt), torch_dtype=torch.float32,
        ).eval().to(device)

        all_results[model_name] = {}

        for name, prefix, target in PROMPTS:
            ids_p    = tok(prefix)["input_ids"]
            ids_full = tok(prefix + target)["input_ids"]
            target_id = ids_full[len(ids_p)]
            pred_pos  = len(ids_p) - 1
            id_t = torch.tensor(ids_p).unsqueeze(0).to(device)

            p    = p_correct(model, id_t, target_id, pred_pos)
            tops = top_tokens(model, id_t, pred_pos, tok)

            # p_wrong: probability the model gives the stride-1 wrong answer
            wrong_tok = STRIDE1_WRONG.get(name)
            if wrong_tok:
                wrong_ids = tok(prefix + wrong_tok)["input_ids"]
                wrong_id  = wrong_ids[len(ids_p)]
                p_wrong = float(
                    F.softmax(
                        model(id_t).logits[0, pred_pos].float().cpu(), dim=-1
                    )[wrong_id]
                )
            else:
                p_wrong = None

            all_results[model_name][name] = {
                "p_correct": round(p, 4),
                "p_stride1_wrong": round(p_wrong, 4) if p_wrong else None,
                "top3": [(t, round(pr, 4)) for t, pr in tops],
            }

            wrong_str = (f"  p_wrong={p_wrong:.3f}" if p_wrong is not None else "")
            flag = ""
            if p < 0.05:
                flag = " ✗"
            elif p > 0.7:
                flag = " ✓"
            print(f"  {name:<22}  p={p:.4f}{flag}{wrong_str}"
                  f"  top=({tops[0][0]!r},{tops[0][1]:.3f})"
                  f" ({tops[1][0]!r},{tops[1][1]:.3f})"
                  f" ({tops[2][0]!r},{tops[2][1]:.3f})")

        del model
        torch.cuda.empty_cache()

    out = Path(__file__).parent / "results" / "stage_a.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
