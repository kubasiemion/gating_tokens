#!/usr/bin/env python3
"""
fossil_sweep.py — Exp 42: does the 70M L4h1 fossil persist in 410M?

Per-head VO attribution at EVERY layer of 410M step143000 for L0_basic
(plain counting) and L0_carry1 (carry-1). Reports best head rank per layer.

Q: Is there any head at L4 (or nearby) that carries the counting signal?
   If yes, the 70M circuit is preserved as a fossil in 410M.
   If no, the signal first appears at a later layer.
"""

import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints/pythia-410m/step143000")

PROMPTS = [
    ("L0_basic",  "C:1, C:2, C:3, C:4, C:5, C:",  "6"),
    ("L0_carry1", "C:6, C:7, C:8, C:9, C:",        "10"),
    ("L1_basic",  "A:1, B:2, A:3, B:4, A:5, B:",   "6"),
]


def logit_lens_rank(h, ln_w, ln_b, Wu, target_id):
    h_norm = F.layer_norm(h.float(), (h.shape[-1],), ln_w, ln_b)
    logits = h_norm @ Wu
    return int((logits > logits[target_id]).sum().item())


@torch.no_grad()
def sweep_layers(prefix_ids, target_id, model, device, ln_w, ln_b, Wu):
    n_layers = model.config.num_hidden_layers   # 24
    n_heads  = model.config.num_attention_heads # 16
    Hh       = model.config.hidden_size // n_heads

    results = []
    pred_pos = len(prefix_ids) - 1
    id_t = torch.tensor(prefix_ids, dtype=torch.long).unsqueeze(0).to(device)

    for layer in range(n_layers):
        ctx_store = {}
        def hook(module, inp, out):
            ctx_store["ctx"] = inp[0].detach().cpu().float()
        handle = model.gpt_neox.layers[layer].attention.dense.register_forward_hook(hook)

        out = model(id_t, output_hidden_states=True)
        handle.remove()

        h_prev = out.hidden_states[layer][0, pred_pos].float().cpu()
        ctx    = ctx_store["ctx"][0, pred_pos]

        W_O = model.gpt_neox.layers[layer].attention.dense.weight.float().detach().cpu()
        b_O = model.gpt_neox.layers[layer].attention.dense.bias.float().detach().cpu()

        ranks = []
        for h in range(n_heads):
            ctx_h   = ctx[h * Hh : (h+1) * Hh]
            W_O_h   = W_O[:, h * Hh : (h+1) * Hh]
            contrib = h_prev + W_O_h @ ctx_h + b_O / n_heads
            ranks.append(logit_lens_rank(contrib, ln_w, ln_b, Wu, target_id))

        best_rank = min(ranks)
        best_head = ranks.index(best_rank)
        results.append((layer, best_head, best_rank, ranks))

    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    tok   = AutoTokenizer.from_pretrained(str(CKPT))
    model = GPTNeoXForCausalLM.from_pretrained(
        str(CKPT), torch_dtype=torch.float16).eval().to(device)

    ln_w = model.gpt_neox.final_layer_norm.weight.float().detach().cpu()
    ln_b = model.gpt_neox.final_layer_norm.bias.float().detach().cpu()
    Wu   = model.embed_out.weight.float().detach().cpu().T

    for name, prefix, expected in PROMPTS:
        prefix_ids = tok(prefix)["input_ids"]
        full_ids   = tok(prefix + expected)["input_ids"]
        target_id  = full_ids[len(prefix_ids)]

        print(f"\n{'='*60}")
        print(f"  {name}  target='{expected}'")
        print(f"{'='*60}")
        print(f"  {'layer':>6}  {'best_h':>7}  {'best_rank':>10}  top-3 heads (rank)")
        print(f"  {'-'*60}")

        results = sweep_layers(prefix_ids, target_id, model, device, ln_w, ln_b, Wu)

        for layer, best_head, best_rank, ranks in results:
            # top-3 heads for this layer
            top3 = sorted(enumerate(ranks), key=lambda x: x[1])[:3]
            top3_str = "  ".join(f"h{h}:{r}" for h, r in top3)
            marker = " ◄" if best_rank < 10 else ""
            print(f"  {layer:>6}  {best_head:>7}  {best_rank:>10}  {top3_str}{marker}")

        # summary: first layer where best_rank < 10
        firsts = [(layer, best_head, best_rank) for layer, best_head, best_rank, _ in results
                  if best_rank < 10]
        if firsts:
            L, h, r = firsts[0]
            print(f"\n  → First top-10 signal: L{L}h{h} (rank={r})")
        else:
            print(f"\n  → No head reaches rank < 10 at any layer")


if __name__ == "__main__":
    main()
