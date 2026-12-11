#!/usr/bin/env python3
"""
head_attribution.py — Exp 42: per-head VO attribution at the producing layer.

For each head h at layer L, computes:
    h_prev[pred_pos] + W_O_h @ ctx_h[pred_pos] + b_O/n_heads

and runs logit-lens on the result to check whether that head alone carries
the counting signal (target token in top-3).

Same approach as Sub-41o Part A (attn_attribution.py), applied to counting prompts.

Usage:
    python head_attribution.py                          # 160m L8, all prompts
    python head_attribution.py --model 70m --layer 4
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")
MODEL_NAMES = {
    "70m":  "pythia-70m",
    "160m": "pythia-160m",
    "410m": "pythia-410m",
}

PROMPTS = [
    ("L0_basic",    "C:1, C:2, C:3, C:4, C:5, C:",           "6"),
    ("L0_carry1",   "C:6, C:7, C:8, C:9, C:",                "10"),
    ("L1_basic",    "A:1, B:2, A:3, B:4, A:5, B:",           "6"),
    ("L1_carry1",   "A:6, B:7, A:8, B:9, A:",                "10"),
    ("L2_basic",    "A:1, B:2, C:3, A:4, B:5, C:",           "6"),
    ("L3_basic",    "A:1, B:2, C:3, D:4, A:5, B:6, C:7, D:", "8"),
]


def resolve_target(prefix, expected_str, tokenizer):
    prefix_ids = tokenizer(prefix)["input_ids"]
    full_ids   = tokenizer(prefix + expected_str)["input_ids"]
    target_id  = full_ids[len(prefix_ids)]
    return target_id, prefix_ids


def logit_lens_top(h, ln_w, ln_b, Wu, tokenizer, target_id, k=3):
    h_norm = F.layer_norm(h.float(), (h.shape[-1],), ln_w, ln_b)
    logits = h_norm @ Wu
    lp     = F.log_softmax(logits, dim=-1)
    rank   = int((logits > logits[target_id]).sum().item())
    top_ids= torch.topk(lp, k).indices
    top1   = tokenizer.decode([int(top_ids[0])])
    return rank, top1


@torch.no_grad()
def attribute(prefix_ids, target_id, layer, model, tokenizer, device, ln_w, ln_b, Wu):
    n_heads   = model.config.num_attention_heads
    head_size = model.config.hidden_size // n_heads

    # capture dense input (pre-W_O context) at target layer
    ctx_store = {}
    def hook(module, inp, out):
        ctx_store["ctx"] = inp[0].detach().cpu()
    handle = model.gpt_neox.layers[layer].attention.dense.register_forward_hook(hook)

    id_t = torch.tensor(prefix_ids, dtype=torch.long).unsqueeze(0).to(device)
    out  = model(id_t, output_hidden_states=True)
    handle.remove()

    pred_pos = len(prefix_ids) - 1
    h_prev   = out.hidden_states[layer][0, pred_pos].float().cpu()   # input to layer L
    ctx      = ctx_store["ctx"][0, pred_pos].float()                  # (n_heads * head_size,)

    W_O = model.gpt_neox.layers[layer].attention.dense.weight.float().detach().cpu()  # (d_model, n_heads*head_size)
    b_O = model.gpt_neox.layers[layer].attention.dense.bias.float().detach().cpu()    # (d_model,)

    results = []
    for h in range(n_heads):
        ctx_h  = ctx[h * head_size : (h + 1) * head_size]
        W_O_h  = W_O[:, h * head_size : (h + 1) * head_size]   # (d_model, head_size)
        contrib = h_prev + W_O_h @ ctx_h + b_O / n_heads
        rank, top1 = logit_lens_top(contrib, ln_w, ln_b, Wu, tokenizer, target_id)
        results.append(dict(head=h, rank=rank, top1=top1))

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="160m")
    parser.add_argument("--step",   default="step143000")
    parser.add_argument("--layer",  type=int, default=None)
    args = parser.parse_args()

    ckpt   = CKPT_BASE / MODEL_NAMES[args.model] / args.step
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  model: {args.model}  step: {args.step}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
    model     = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt), torch_dtype=torch.float16).eval().to(device)

    ln_w = model.gpt_neox.final_layer_norm.weight.float().detach().cpu()
    ln_b = model.gpt_neox.final_layer_norm.bias.float().detach().cpu()
    Wu   = model.embed_out.weight.float().detach().cpu().T

    # default layer: 4 for 70m, 8 for 160m, 10 for 410m
    defaults = {"70m": 4, "160m": 8, "410m": 10}
    layer = args.layer if args.layer is not None else defaults[args.model]

    n_heads = model.config.num_attention_heads
    print(f"Attributing at layer {layer}  ({n_heads} heads)", flush=True)

    # header
    col_w = 6
    head_labels = "".join(f"h{h:>{col_w-1}}" for h in range(n_heads))
    sep = "-" * (22 + col_w * n_heads)

    print(f"\n  rank of target token at head VO contributions  (layer {layer})")
    print(f"  {'prompt':<20}  {head_labels}")
    print(f"  {sep}")

    all_results = {}
    for name, prefix, expected_str in PROMPTS:
        target_id, prefix_ids = resolve_target(prefix, expected_str, tokenizer)
        head_res = attribute(prefix_ids, target_id, layer,
                             model, tokenizer, device, ln_w, ln_b, Wu)
        all_results[name] = head_res

        cells = "".join(
            f"{'*' if r['rank'] < 3 else str(r['rank']):>{col_w}}"
            for r in head_res
        )
        print(f"  {name:<20}  {cells}")

    # top1 token table
    print(f"\n  top-1 decoded token at head VO contributions  (layer {layer})")
    print(f"  {'prompt':<20}  {head_labels}")
    print(f"  {sep}")
    for name, prefix, expected_str in PROMPTS:
        head_res = all_results[name]
        cells = "".join(f"{repr(r['top1'])[:col_w]:>{col_w}}" for r in head_res)
        print(f"  {name:<20}  {cells}")

    # summary: which heads are consistently in top-3 across prompts
    print(f"\n  heads in top-3 for each prompt:")
    for name, prefix, expected_str in PROMPTS:
        hits = [r["head"] for r in all_results[name] if r["rank"] < 3]
        print(f"  {name:<20}  {hits}")


if __name__ == "__main__":
    main()
