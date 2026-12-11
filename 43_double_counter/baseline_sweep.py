#!/usr/bin/env python3
"""
baseline_sweep.py — Exp 43: double-counter baseline (A-only)

A-only prompts: B is static noise at 1; only A increments.
Establishes whether models can count A in the presence of a second,
unchanging counter. Mirrors exp 42 counting_sweep.py structure.

Gap test design:
  A_gap_B0  — no B-increments before probe (= A_basic)
  A_gap_B1  — 1 B-increment; B_end=2, target=4  (B_end ≠ target)
  A_gap_B2  — 2 B-increments; B_end=3, target=4 (B_end ≠ target)
  A_gap_B3  — 3 B-increments; B_end=4, target=4 (CONFOUNDED: B_end = target)

Gap controls (disambiguate last-digit copy vs genuine increment):
  ctrl_overshoot  — 4 B-increments; B_end=5, target=4  (B_end = target+1)
  ctrl_undershoot — 3 B-increments; B_end=4, target=5  (B_end = target-1)
  ctrl_far_below  — 3 B-increments; B_end=4, target=8  (B_end << target)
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
    # A-only baseline: B static at 1
    ("A_basic",
     "A:1, B:1, inc A, A:2, B:1, inc A, A:3, B:1, inc A, A:",
     "4"),
    ("A_carry1",
     "A:6, B:1, inc A, A:7, B:1, inc A, A:8, B:1, inc A, A:9, B:1, inc A, A:",
     "10"),

    # Control: no B at all — is B:1 noise harmful?
    ("A_pure",
     "A:1, inc A, A:2, inc A, A:3, inc A, A:",
     "4"),
    ("A_pure_carry1",
     "A:6, inc A, A:7, inc A, A:8, inc A, A:9, inc A, A:",
     "10"),

    # ── Gap series ────────────────────────────────────────────────────────
    # B_end vs target: tells us if model is copying last digit or counting A

    # gap_B0 = A_basic (no B-increment gap)
    ("A_gap_B0",
     "A:1, B:1, inc A, A:2, B:1, inc A, A:3, B:1, inc A, A:",
     "4"),   # B_end=1, target=4

    # 1 B-increment: B_end=2, target=4
    ("A_gap_B1",
     "A:1, B:1, inc A, A:2, B:1, inc A, A:3, B:1, inc B, A:3, B:2, inc A, A:",
     "4"),

    # 2 B-increments: B_end=3, target=4
    ("A_gap_B2",
     "A:1, B:1, inc A, A:2, B:1, inc A, A:3, B:1, inc B, A:3, B:2, inc B, A:3, B:3, inc A, A:",
     "4"),

    # 3 B-increments: B_end=4, target=4  ← CONFOUNDED
    ("A_gap_B3",
     "A:1, B:1, inc A, A:2, B:1, inc A, A:3, B:1, inc B, A:3, B:2, inc B, A:3, B:3, inc B, A:3, B:4, inc A, A:",
     "4"),

    # ── Gap controls ─────────────────────────────────────────────────────
    # ctrl_overshoot: 4 B-increments, B_end=5, target=4  (B_end > target)
    # last-digit copy → "5";  correct → "4"
    ("ctrl_overshoot",
     "A:1, B:1, inc A, A:2, B:1, inc A, A:3, B:1, inc B, A:3, B:2, inc B, A:3, B:3, inc B, A:3, B:4, inc B, A:3, B:5, inc A, A:",
     "4"),

    # ctrl_undershoot: 3 B-increments, A=4→5, B_end=4  (B_end = target-1)
    # last-digit copy → "4";  correct → "5"
    ("ctrl_undershoot",
     "A:2, B:1, inc A, A:3, B:1, inc A, A:4, B:1, inc B, A:4, B:2, inc B, A:4, B:3, inc B, A:4, B:4, inc A, A:",
     "5"),

    # ctrl_far_below: 3 B-increments, A=7→8, B_end=4  (B_end << target)
    # last-digit copy → "4";  correct → "8"
    ("ctrl_far_below",
     "A:5, B:1, inc A, A:6, B:1, inc A, A:7, B:1, inc B, A:7, B:2, inc B, A:7, B:3, inc B, A:7, B:4, inc A, A:",
     "8"),
]


def top5_str(logits, tok):
    probs = F.softmax(logits.float(), dim=-1)
    top = probs.topk(5)
    parts = []
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        parts.append(f"{repr(tok.decode([i]))}:{p:.3f}")
    return "  ".join(parts)


@torch.no_grad()
def run_model(model_tag, ckpt_rel):
    ckpt = CKPT_BASE / ckpt_rel
    tok  = AutoTokenizer.from_pretrained(str(ckpt))
    model = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt), torch_dtype=torch.float16
    ).eval().to("cuda" if torch.cuda.is_available() else "cpu")

    device = next(model.parameters()).device
    n_layers = model.config.num_hidden_layers
    ln_w = model.gpt_neox.final_layer_norm.weight.float().cpu()
    ln_b = model.gpt_neox.final_layer_norm.bias.float().cpu()
    Wu   = model.embed_out.weight.float().cpu().T  # [H, vocab]

    results = {}

    for name, prefix, expected in PROMPTS:
        prefix_ids = tok(prefix)["input_ids"]
        full_ids   = tok(prefix + expected)["input_ids"]
        target_id  = full_ids[len(prefix_ids)]
        pred_pos   = len(prefix_ids) - 1

        id_t = torch.tensor(prefix_ids, dtype=torch.long).unsqueeze(0).to(device)
        out  = model(id_t, output_hidden_states=True)

        # p_correct and top5
        logits_final = out.logits[0, pred_pos].float().cpu()
        lp = F.log_softmax(logits_final, dim=-1)
        p_correct = float(lp[target_id].exp())
        t5 = top5_str(logits_final, tok)

        # prod_L: first hidden state where target enters top-3
        prod_L = None
        for hs_idx, hs in enumerate(out.hidden_states):
            h = hs[0, pred_pos].float().cpu()
            h_norm = F.layer_norm(h, (h.shape[-1],), ln_w, ln_b)
            logits = h_norm @ Wu
            rank = int((logits > logits[target_id]).sum())
            if rank < 3:
                prod_L = hs_idx - 1  # -1 because hs[0]=embed, hs[k+1]=after layer k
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
        print(f"\n{'='*70}")
        print(f"  {model_tag}  ({ckpt_rel})")
        print(f"{'='*70}")
        print(f"  {'prompt':<16}  {'p_correct':>10}  {'prod_L':>7}  {'n_tok':>6}  top5")
        print(f"  {'-'*70}")

        res = run_model(model_tag, ckpt_rel)
        all_results[model_tag] = res

        for name, r in res.items():
            print(f"  {name:<16}  {r['p_correct']:>10.4f}  {str(r['prod_L']):>7}  "
                  f"{r['n_tokens']:>6}  {r['top5']}")

    # save
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "baseline_sweep.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
