#!/usr/bin/env python3
"""
stage_b_layer_scan.py — Exp 46: Producing layer scan + per-head VO attribution

For each model size (160m, 410m, 1b) at final checkpoint, identify the producing
layer for each hex prompt (0x0b_mid, 0x09_carry, 0x0f_carry), then attribute
per-head contributions at that layer via VO decomposition.

VO attribution at layer L, pred_pos p:
  contrib_h = W_O[:, h*Hh:(h+1)*Hh] @ ctx_h + b_O/n_heads
  rank of target token in softmax(logit_lens(h_prev + contrib_h))

Producing layer = first L where target token rank ≤ 5 in per-head attribution,
or minimum rank layer.
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

MODELS = ["pythia-160m", "pythia-410m", "pythia-1b"]

PROMPTS = [
    ("0x0b_mid",   "0x07, 0x08, 0x09, 0x0a, 0x0",          "b"),
    ("0x09_carry", "0x05, 0x06, 0x07, 0x08, 0x09, 0x0",     "a"),
    ("0x0f_carry", "0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x",      "10"),
]


@torch.no_grad()
def layer_scan(model, tok, prefix, target_str, device):
    """
    Return producing layer (min-rank across layers) and per-head ranks at that layer.
    Uses logit lens: rank of target in softmax(unembed(h_prev + contrib_h)).
    """
    ids = tok(prefix)["input_ids"]
    target_id = tok(target_str)["input_ids"][0]
    pred_pos = len(ids) - 1
    id_t = torch.tensor(ids).unsqueeze(0).to(device)

    n_layers = model.config.num_hidden_layers
    n_heads  = model.config.num_attention_heads
    Hh       = model.config.hidden_size // n_heads

    # collect ctx at each attention.dense input
    ctx_store = {}
    hooks = []

    def make_ctx_hook(L):
        def h(module, inp, out):
            ctx_store[L] = inp[0][0, pred_pos].detach().float()
        return h

    for L in range(n_layers):
        hooks.append(model.gpt_neox.layers[L].attention.dense.register_forward_hook(make_ctx_hook(L)))

    out = model(id_t, output_hidden_states=True)
    for h in hooks:
        h.remove()

    # hidden_states: tuple of (n_layers+1) tensors [batch, seq, hidden]
    # index 0 = embedding, index L+1 = after layer L
    hidden_states = out.hidden_states
    residuals = {L: hidden_states[L + 1][0, pred_pos].detach().float()
                 for L in range(n_layers)}

    # unembed matrix + final layernorm
    W_U = model.embed_out.weight.detach().float()   # [vocab, hidden]
    ln_f = model.gpt_neox.final_layer_norm

    def rank_of_target(hidden):
        normed = ln_f(hidden.unsqueeze(0).unsqueeze(0))[0, 0]
        logits = W_U @ normed
        return int((logits > logits[target_id]).sum().item()) + 1

    # per-layer residual rank (logit lens)
    layer_ranks = {}
    for L in range(n_layers):
        layer_ranks[L] = rank_of_target(residuals[L])

    prod_L = min(layer_ranks, key=layer_ranks.get)

    # per-head VO attribution at prod_L
    W_O = model.gpt_neox.layers[prod_L].attention.dense.weight.detach().float()
    b_O = model.gpt_neox.layers[prod_L].attention.dense.bias.detach().float()
    h_prev = residuals[prod_L - 1] if prod_L > 0 else torch.zeros_like(residuals[0])
    ctx = ctx_store[prod_L]

    head_ranks = {}
    for hd in range(n_heads):
        ctx_h  = ctx[hd*Hh:(hd+1)*Hh]
        W_O_h  = W_O[:, hd*Hh:(hd+1)*Hh]
        contrib = h_prev + W_O_h @ ctx_h + b_O / n_heads
        head_ranks[hd] = rank_of_target(contrib)

    return {
        "prod_L":      prod_L,
        "layer_ranks": {str(k): v for k, v in layer_ranks.items()},
        "head_ranks":  {str(k): v for k, v in head_ranks.items()},
        "target_rank_at_prod_L": layer_ranks[prod_L],
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_results = {}

    for model_name in MODELS:
        print(f"\n{'='*72}")
        print(f"  {model_name}  (step143000)")
        print(f"{'='*72}")

        ckpt = CKPT_BASE / model_name / "step143000"
        tok  = AutoTokenizer.from_pretrained(str(ckpt))
        model = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt), torch_dtype=torch.float32,
        ).eval().to(device)

        n_heads = model.config.num_attention_heads
        all_results[model_name] = {}

        for pname, prefix, target in PROMPTS:
            res = layer_scan(model, tok, prefix, target, device)
            all_results[model_name][pname] = res

            prod_L = res["prod_L"]
            hr     = {int(k): v for k, v in res["head_ranks"].items()}
            top_heads = sorted(hr, key=hr.get)[:6]

            print(f"\n  [{pname}]  target={repr(target)}")
            print(f"    producing layer: L{prod_L}  "
                  f"(target rank={res['target_rank_at_prod_L']})")
            print(f"    top heads @ L{prod_L}:")
            for hd in top_heads:
                print(f"      h{hd}: rank={hr[hd]}")

        del model
        torch.cuda.empty_cache()

    out = Path(__file__).parent / "results" / "stage_b.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
