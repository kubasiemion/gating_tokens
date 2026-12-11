#!/usr/bin/env python3
"""
counting_sweep.py — Exp 42: Counting_Pythia

Does the model use the same counting circuit across prompt formats?
Does dual-task load (track pattern + count) degrade counting performance?

Prompt levels:
  L0  single entity:   "C:1, C:2, C:3, C:4, C:5, C:"  →  6
  L1  AB alternation:  "A:1, B:2, A:3, B:4, A:5, B:"  →  6
  L2  ABC rotation:    "A:1, B:2, C:3, A:4, B:5, C:"  →  6
  L3  ABCD rotation:   "A:1, B:2, C:3, D:4, A:5, B:6, C:7, D:"  →  8
  + carry-1 variants for L0 and L1

Per (prompt × model × step):
  p_correct  — P(expected token) at pred_pos
  H          — surprisal of top-1 token
  prod_L     — first hidden-state index where expected token enters top-3 (logit lens)
  top5       — list of (token_str, prob) for top-5

Usage:
  python counting_sweep.py                            # smoke: 410m step143000
  python counting_sweep.py --models 70m 160m 410m
  python counting_sweep.py --steps step4000 step8000 step32000 step143000
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

HERE      = Path(__file__).parent
OUT_DIR   = HERE / "results"
CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

MODEL_NAMES = {
    "70m":  "pythia-70m",
    "160m": "pythia-160m",
    "410m": "pythia-410m",
    "1b":   "pythia-1b",
}

# ---------------------------------------------------------------------------
# Prompt definitions  (prefix, expected_str)
# Expected token is determined by tokenizing prefix+expected and taking
# the first token after the prefix — verified at load time.
# ---------------------------------------------------------------------------
PROMPTS = [
    # L0 — single entity, pure count
    ("L0_basic",    "C:1, C:2, C:3, C:4, C:5, C:",           "6"),
    ("L0_long",     "C:1, C:2, C:3, C:4, C:5, C:6, C:7, C:", "8"),
    ("L0_carry1",   "C:6, C:7, C:8, C:9, C:",                "10"),
    ("L0_carry2",   "C:96, C:97, C:98, C:99, C:",            "100"),

    # L1 — AB alternation + count
    ("L1_basic",    "A:1, B:2, A:3, B:4, A:5, B:",           "6"),
    ("L1_long",     "A:1, B:2, A:3, B:4, A:5, B:6, A:7, B:", "8"),
    ("L1_carry1",   "A:6, B:7, A:8, B:9, A:",                "10"),

    # L2 — ABC rotation + count
    ("L2_basic",    "A:1, B:2, C:3, A:4, B:5, C:",           "6"),
    ("L2_long",     "A:1, B:2, C:3, A:4, B:5, C:6, A:7, B:8, C:", "9"),

    # L3 — ABCD rotation + count
    ("L3_basic",    "A:1, B:2, C:3, D:4, A:5, B:6, C:7, D:", "8"),
]


def resolve_target(prefix: str, expected_str: str, tokenizer) -> tuple[int, list[int]]:
    """Return (target_token_id, prefix_ids). Warns if tokenization is non-compositional."""
    prefix_ids = tokenizer(prefix)["input_ids"]
    full_ids   = tokenizer(prefix + expected_str)["input_ids"]
    if full_ids[:len(prefix_ids)] != prefix_ids:
        print(f"  WARNING: tokenization boundary mismatch for {prefix!r} + {expected_str!r}")
    target_id = full_ids[len(prefix_ids)]
    return target_id, prefix_ids


def logit_lens_rank(h: torch.Tensor, ln_w, ln_b, Wu, target_id: int) -> int:
    h_norm = F.layer_norm(h.float(), (h.shape[-1],), ln_w, ln_b)
    logits = h_norm @ Wu
    rank   = int((logits > logits[target_id]).sum().item())
    return rank  # 0 = top-1


@torch.no_grad()
def probe(prefix_ids: list[int], target_id: int,
          model, tokenizer, device, ln_w, ln_b, Wu) -> dict:
    id_t     = torch.tensor(prefix_ids, dtype=torch.long).unsqueeze(0).to(device)
    pred_pos = len(prefix_ids) - 1

    out = model(id_t, output_hidden_states=True)
    hs  = [s[0].float().cpu() for s in out.hidden_states]  # len = n_layers + 1

    # prod_L: first hidden-state index where target enters top-3
    prod_L = None
    for idx, h in enumerate(hs):
        if logit_lens_rank(h[pred_pos], ln_w, ln_b, Wu, target_id) < 3:
            prod_L = idx - 1  # layer convention: hs[0]=embed → prod_L=-1
            break

    # output logits
    lp = F.log_softmax(out.logits[0, pred_pos].float().cpu(), dim=-1)
    p_correct = float(lp[target_id].exp())
    H         = float(-lp.max())

    top_lp, top_ids = torch.topk(lp, 5)
    top5 = [(tokenizer.decode([int(i)]), float(p.exp())) for i, p in zip(top_ids, top_lp)]

    return dict(
        p_correct = round(p_correct, 4),
        H         = round(H, 3),
        prod_L    = prod_L,
        top5      = top5,
    )


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def print_table(records, steps_run, models_run):
    """Main results table: rows = prompts, cols = (model, step), cells = P(correct)."""
    idx = {(r["model"], r["step"], r["name"]): r for r in records}

    col_labels = [f"{m}/{s}" for m in models_run for s in steps_run
                  if any(r["model"] == m and r["step"] == s for r in records)]
    col_w = max(len(c) for c in col_labels) + 2

    header = f"  {'prompt':<18}" + "".join(f"{c:>{col_w}}" for c in col_labels)
    print(f"\n{'='*len(header)}")
    print("  P(correct)")
    print(header)
    print("  " + "-" * (18 + col_w * len(col_labels)))

    for name, prefix, expected in PROMPTS:
        row = f"  {name:<18}"
        for m in models_run:
            for s in steps_run:
                r = idx.get((m, s, name))
                cell = f"{r['p_correct']:.3f}" if r else "-"
                row += f"{cell:>{col_w}}"
        print(row)

    print(f"\n  prod_L")
    print(header)
    print("  " + "-" * (18 + col_w * len(col_labels)))

    for name, prefix, expected in PROMPTS:
        row = f"  {name:<18}"
        for m in models_run:
            for s in steps_run:
                r = idx.get((m, s, name))
                if r is None:
                    cell = "-"
                elif r["prod_L"] is None:
                    cell = "?"
                elif r["prod_L"] == -1:
                    cell = "emb"
                else:
                    cell = str(r["prod_L"])
                row += f"{cell:>{col_w}}"
        print(row)


def print_top5(records, model, step):
    print(f"\n{'='*70}")
    print(f"  top-5 predictions  —  {model} {step}")
    for r in records:
        if r["model"] != model or r["step"] != step:
            continue
        print(f"\n  {r['name']}  (p_correct={r['p_correct']:.3f}  H={r['H']:.3f}"
              f"  prod_L={r['prod_L']})")
        for tok, prob in r["top5"]:
            marker = " ←" if tok == r["expected_str"] else ""
            print(f"    {repr(tok):<14} {prob:.3f}{marker}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["410m"])
    parser.add_argument("--steps",  nargs="+", default=["step143000"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}", flush=True)

    all_records = []

    for model_key in args.models:
        model_name = MODEL_NAMES[model_key]
        for step in args.steps:
            ckpt = CKPT_BASE / model_name / step
            if not ckpt.exists():
                print(f"  {model_key} {step} — not on disk, skip", flush=True)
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

            for name, prefix, expected_str in PROMPTS:
                target_id, prefix_ids = resolve_target(prefix, expected_str, tokenizer)
                result = probe(prefix_ids, target_id, model, tokenizer,
                               device, ln_w, ln_b, Wu)
                result.update(name=name, model=model_key, step=step,
                              expected_str=expected_str)
                all_records.append(result)
                print(f"  {name:<20} p={result['p_correct']:.3f}  "
                      f"H={result['H']:.3f}  prod_L={result['prod_L']}", flush=True)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print_table(all_records, args.steps, args.models)
    print_top5(all_records, args.models[0], args.steps[0])

    if not args.no_save and all_records:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        tag = "_".join(args.models) + "_" + "_".join(args.steps)
        p = OUT_DIR / f"counting_{tag}.json"
        with open(p, "w") as f:
            json.dump(all_records, f, indent=2)
        print(f"\nSaved → {p}", flush=True)


if __name__ == "__main__":
    main()
