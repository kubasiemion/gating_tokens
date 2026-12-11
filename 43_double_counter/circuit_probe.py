#!/usr/bin/env python3
"""
circuit_probe.py — Exp 43: same circuit multiplexed or separate circuits?

For prompts where double counting works, tests whether the same head (h8 at 410M)
handles both A and B by shifting its attention, or whether different heads activate.

Diagnostic prompts are the carry cases where A and B have different values:
  alt_carry_A: A=9, B=3 → target "10"  (A carries; if h8 attends to B:3 it outputs 4, wrong)
  alt_carry_B: A=3, B=9 → target "10"  (B carries; if h8 attends to B:9 it outputs 10, right)

For each prompt:
  1. Per-head VO attribution at the producing layer — which head dominates?
  2. Attention weights of the dominant head at pred_pos — which token positions
     does it attend to? Does it shift from A-digit to B-digit based on the command?
"""

import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

PROBES = [
    # (model_tag, ckpt_rel, probe_layer)
    ("410m", "pythia-410m/step143000", 10),
    ("1b",   "pythia-1b/step143000",    7),   # prod_L from dual_sweep
]

PROMPTS = [
    # symmetric (A=B=3): sanity check — can't distinguish by attention
    ("alt_A_sym",
     "A:1, B:1, inc A, A:2, B:1, inc B, A:2, B:2, inc A, A:3, B:2, inc B, A:3, B:3, inc A, A:",
     "4"),
    ("alt_B_sym",
     "A:1, B:1, inc A, A:2, B:1, inc B, A:2, B:2, inc A, A:3, B:2, inc B, A:3, B:3, inc B, A:3, B:",
     "4"),
    # asymmetric carry: the diagnostic prompts
    ("alt_carry_A",
     "A:7, B:1, inc A, A:8, B:1, inc B, A:8, B:2, inc A, A:9, B:2, inc B, A:9, B:3, inc A, A:",
     "10"),
    ("alt_carry_B",
     "A:1, B:7, inc B, A:1, B:8, inc A, A:2, B:8, inc B, A:2, B:9, inc A, A:3, B:9, inc B, A:3, B:",
     "10"),
]


def ll_rank(h, ln_w, ln_b, Wu, target_id):
    logits = F.layer_norm(h.float(), (h.shape[-1],), ln_w, ln_b) @ Wu
    return int((logits > logits[target_id]).sum())


@torch.no_grad()
def run(model_tag, ckpt_rel, probe_layer):
    ckpt   = CKPT_BASE / ckpt_rel
    tok    = AutoTokenizer.from_pretrained(str(ckpt))
    model  = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt), torch_dtype=torch.float16,
        attn_implementation="eager",
    ).eval().to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device

    n_heads = model.config.num_attention_heads
    Hh      = model.config.hidden_size // n_heads
    ln_w    = model.gpt_neox.final_layer_norm.weight.float().cpu()
    ln_b    = model.gpt_neox.final_layer_norm.bias.float().cpu()
    Wu      = model.embed_out.weight.float().cpu().T

    print(f"\n{'='*72}")
    print(f"  {model_tag}  — probe layer L{probe_layer}  ({n_heads} heads)")
    print(f"{'='*72}")

    for name, prefix, expected in PROMPTS:
        prefix_ids = tok(prefix)["input_ids"]
        full_ids   = tok(prefix + expected)["input_ids"]
        target_id  = full_ids[len(prefix_ids)]
        pred_pos   = len(prefix_ids) - 1
        tokens     = [tok.decode([i]) for i in prefix_ids]

        id_t = torch.tensor(prefix_ids, dtype=torch.long).unsqueeze(0).to(device)

        # ── 1. attention weights at probe_layer ───────────────────────────
        attn_store = {}
        def hook_attn(module, inp, out):
            # out[1] = attention weights [B, heads, seq, seq] when output_attentions=True
            attn_store["w"] = out[1].detach().cpu().float()
        handle_a = model.gpt_neox.layers[probe_layer].attention.register_forward_hook(hook_attn)

        # ── 2. ctx vectors at probe_layer ─────────────────────────────────
        ctx_store = {}
        def hook_ctx(module, inp, out):
            ctx_store["ctx"] = inp[0].detach().cpu().float()
        handle_c = model.gpt_neox.layers[probe_layer].attention.dense.register_forward_hook(hook_ctx)

        out = model(id_t, output_hidden_states=True, output_attentions=True)
        handle_a.remove()
        handle_c.remove()

        h_prev = out.hidden_states[probe_layer][0, pred_pos].float().cpu()
        ctx    = ctx_store["ctx"][0, pred_pos]          # [n_heads * Hh]
        W_O    = model.gpt_neox.layers[probe_layer].attention.dense.weight.float().cpu()
        b_O    = model.gpt_neox.layers[probe_layer].attention.dense.bias.float().cpu()

        # per-head VO ranks
        head_ranks = []
        for h in range(n_heads):
            ctx_h   = ctx[h*Hh:(h+1)*Hh]
            W_O_h   = W_O[:, h*Hh:(h+1)*Hh]
            contrib = h_prev + W_O_h @ ctx_h + b_O / n_heads
            r = ll_rank(contrib, ln_w, ln_b, Wu, target_id)
            head_ranks.append((h, r))
        head_ranks.sort(key=lambda x: x[1])
        best_h, best_r = head_ranks[0]

        # final p_correct
        lp = F.log_softmax(out.logits[0, pred_pos].float().cpu(), dim=-1)
        p  = float(lp[target_id].exp())

        print(f"\n  [{name}]  p={p:.3f}  target={repr(expected)}")
        print(f"  Top-4 heads: " +
              "  ".join(f"h{h}:rank={r}" for h, r in head_ranks[:4]))

        # attention pattern of best head at pred_pos
        attn_w = attn_store["w"][0, best_h, pred_pos]  # [seq_len]
        # find positions of A-digits and B-digits
        # label token positions
        print(f"\n  h{best_h} attention at pred_pos (top-8 positions):")
        top_pos = attn_w.topk(min(8, len(attn_w))).indices.tolist()
        for pos in sorted(top_pos):
            ctx_win = tokens[max(0,pos-1):pos+2]
            print(f"    pos {pos:>3}: {attn_w[pos]:.4f}  context={ctx_win}")

        # summarise: total attention on A-digit positions vs B-digit positions
        # A label tokens: 'A' (first) or ' A' (subsequent), followed by ':'
        # B label tokens: ' B', followed by ':'
        a_attn, b_attn = 0.0, 0.0
        a_positions, b_positions = [], []
        for pos in range(len(tokens) - 1):
            if tokens[pos] == ':':
                prev = tokens[pos-1] if pos > 0 else ''
                if prev in ('A', ' A') and pos+1 < len(tokens):
                    a_attn += float(attn_w[pos+1])
                    a_positions.append(pos+1)
                elif prev == ' B' and pos+1 < len(tokens):
                    b_attn += float(attn_w[pos+1])
                    b_positions.append(pos+1)
        print(f"\n  A-value positions {a_positions}: attn={a_attn:.4f}")
        print(f"  B-value positions {b_positions}: attn={b_attn:.4f}")
        print(f"  A/(A+B) ratio: {a_attn/(a_attn+b_attn+1e-9):.3f}")

    del model


def main():
    for model_tag, ckpt_rel, probe_layer in PROBES:
        run(model_tag, ckpt_rel, probe_layer)


if __name__ == "__main__":
    main()
