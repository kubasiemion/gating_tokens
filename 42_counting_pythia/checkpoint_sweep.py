#!/usr/bin/env python3
"""
checkpoint_sweep.py — Exp 42: when does L10h8 emerge during 410M training?

For each checkpoint, for a focused prompt set, records:
  p_correct   — final model P(expected token)
  h8_rank     — rank of target in L10h8 VO contribution
  next_best   — rank of target in best non-h8 head

Key question: does h8 become dominant at step4000-5000 (same window as the
L13 explosion in exp 33/36 and the L8 explosion in Sub-41o)?
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

HERE      = Path(__file__).parent
OUT_DIR   = HERE / "results"
CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints/pythia-410m")

LAYER = 10
HEAD  = 8

ALL_STEPS = [
    "step0", "step1", "step2", "step4", "step8", "step16", "step32", "step64",
    "step128", "step256", "step512", "step1000", "step2000", "step3000",
    "step4000", "step5000", "step6000", "step7000", "step8000",
    "step16000", "step32000", "step64000", "step100000", "step143000",
]  # step9000 omitted (corrupted)

ANIMAL_CTX = "A is for ant, B is for bear, C is for cat, D is for dog,\n"

PROMPTS = [
    ("L0_basic",    "C:1, C:2, C:3, C:4, C:5, C:",                              "6"),
    ("L0_carry1",   "C:6, C:7, C:8, C:9, C:",                                   "10"),
    ("L1_basic",    "A:1, B:2, A:3, B:4, A:5, B:",                              "6"),
    ("readinc_inc", "read 1, read 1, inc 2, read 2, read 2, inc 3, read 3, inc", " 4"),
    ("dec_carry9",  "State is 8. Incrementing to 9. State is 9. Incrementing to", " 10"),
]


def resolve_target(prefix, expected_str, tokenizer):
    prefix_ids = tokenizer(prefix)["input_ids"]
    full_ids   = tokenizer(prefix + expected_str)["input_ids"]
    return full_ids[len(prefix_ids)], prefix_ids


def logit_lens_rank(h, ln_w, ln_b, Wu, target_id):
    h_norm = F.layer_norm(h.float(), (h.shape[-1],), ln_w, ln_b)
    logits = h_norm @ Wu
    return int((logits > logits[target_id]).sum().item())


@torch.no_grad()
def probe(prefix_ids, target_id, model, device, ln_w, ln_b, Wu):
    n_heads   = model.config.num_attention_heads
    head_size = model.config.hidden_size // n_heads

    ctx_store = {}
    def hook(module, inp, out):
        ctx_store["ctx"] = inp[0].detach().cpu().float()
    handle = model.gpt_neox.layers[LAYER].attention.dense.register_forward_hook(hook)

    id_t = torch.tensor(prefix_ids, dtype=torch.long).unsqueeze(0).to(device)
    out  = model(id_t, output_hidden_states=True)
    handle.remove()

    pred_pos = len(prefix_ids) - 1
    h_prev   = out.hidden_states[LAYER][0, pred_pos].float().cpu()
    ctx      = ctx_store["ctx"][0, pred_pos]

    W_O = model.gpt_neox.layers[LAYER].attention.dense.weight.float().detach().cpu()
    b_O = model.gpt_neox.layers[LAYER].attention.dense.bias.float().detach().cpu()

    ranks = []
    for h in range(n_heads):
        ctx_h   = ctx[h * head_size : (h + 1) * head_size]
        W_O_h   = W_O[:, h * head_size : (h + 1) * head_size]
        contrib = h_prev + W_O_h @ ctx_h + b_O / n_heads
        ranks.append(logit_lens_rank(contrib, ln_w, ln_b, Wu, target_id))

    lp = F.log_softmax(out.logits[0, pred_pos].float().cpu(), dim=-1)
    p_correct = float(lp[target_id].exp())

    h8_rank   = ranks[HEAD]
    next_best = min(r for i, r in enumerate(ranks) if i != HEAD)
    return dict(h8_rank=h8_rank, next_best=next_best, p_correct=round(p_correct, 4))


def print_table(records, steps_run, metric):
    idx  = {(r["step"], r["prompt"]): r for r in records}
    names = [p[0] for p in PROMPTS]
    col_w = 12

    print(f"\n{'='*80}")
    print(f"  {metric}")
    header = f"  {'step':>10}" + "".join(f"{n:>{col_w}}" for n in names)
    print(header)
    print("  " + "-" * (10 + col_w * len(names)))

    for step in steps_run:
        row = f"  {step:>10}"
        for name in names:
            r = idx.get((step, name))
            if r is None:
                cell = "-"
            elif metric == "h8_rank":
                cell = str(r["h8_rank"])
            elif metric == "next_best":
                cell = str(r["next_best"])
            elif metric == "p_correct":
                cell = f"{r['p_correct']:.3f}"
            elif metric == "margin":
                h8 = r["h8_rank"]
                nb = r["next_best"]
                cell = f"{nb/max(h8,1):.0f}x" if h8 > 0 else "top1"
            row += f"{cell:>{col_w}}"
        print(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps",  nargs="+", default=ALL_STEPS)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}  layer={LAYER}  head={HEAD}", flush=True)

    all_records = []
    steps_run   = []

    for step in args.steps:
        ckpt = CKPT_BASE / step
        if not ckpt.exists():
            print(f"  {step} — not on disk, skip", flush=True)
            continue

        print(f"\n{'='*50}\n410m  {step}", flush=True)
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
            r = probe(prefix_ids, target_id, model, device, ln_w, ln_b, Wu)
            r.update(step=step, prompt=name)
            all_records.append(r)
            print(f"  {name:<20} p={r['p_correct']:.3f}  "
                  f"h8={r['h8_rank']:>5}  next={r['next_best']:>5}", flush=True)

        steps_run.append(step)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print_table(all_records, steps_run, "p_correct")
    print_table(all_records, steps_run, "h8_rank")
    print_table(all_records, steps_run, "next_best")
    print_table(all_records, steps_run, "margin")

    if not args.no_save and all_records:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        p = OUT_DIR / "checkpoint_sweep_410m.json"
        with open(p, "w") as f:
            json.dump(all_records, f, indent=2)
        print(f"\nSaved → {p}", flush=True)


if __name__ == "__main__":
    main()
