#!/usr/bin/env python3
"""
readinc_trace.py — Exp 42: readinc_inc murder mystery (Q1b)

Two traces for "read 1, read 1, inc 2, read 2, read 2, inc 3, read 3, inc" → " 4"

  1. step143000: logit-lens rank of " 4" at every hidden state.
     h8 VO attribution places " 4" at rank ≈6 at L10.
     Which layer KILLS that signal downstream?

  2. step2000: same logit-lens trace.
     p_correct=0.900 at this checkpoint, but h8_rank=1069 (h8 not involved).
     Which layer FIRST brings rank(" 4") low?

Also reports per-head VO attribution at the producing layer for step2000,
to identify the early circuit.
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints/pythia-410m")
STEPS     = ["step2000", "step143000"]

PREFIX   = "read 1, read 1, inc 2, read 2, read 2, inc 3, read 3, inc"
EXPECTED = " 4"

LAYER_VO = 10   # layer for per-head VO attribution


def logit_lens_rank(h, ln_w, ln_b, Wu, target_id):
    h_norm = F.layer_norm(h.float(), (h.shape[-1],), ln_w, ln_b)
    logits = h_norm @ Wu
    return int((logits > logits[target_id]).sum().item()), tok_decode_top1(logits)

def tok_decode_top1(logits):
    return int(logits.argmax().item())


@torch.no_grad()
def run_step(step, device):
    ckpt = CKPT_BASE / step
    tok  = AutoTokenizer.from_pretrained(str(ckpt))
    model = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt), torch_dtype=torch.float16).eval().to(device)

    ln_w = model.gpt_neox.final_layer_norm.weight.float().cpu()
    ln_b = model.gpt_neox.final_layer_norm.bias.float().cpu()
    Wu   = model.embed_out.weight.float().cpu().T   # [H, vocab]

    prefix_ids = tok(PREFIX)["input_ids"]
    full_ids   = tok(PREFIX + EXPECTED)["input_ids"]
    target_id  = full_ids[len(prefix_ids)]
    pred_pos   = len(prefix_ids) - 1

    target_str = tok.convert_ids_to_tokens([target_id])[0]

    id_t = torch.tensor(prefix_ids, dtype=torch.long).unsqueeze(0).to(device)
    out  = model(id_t, output_hidden_states=True)
    n_hs = len(out.hidden_states)  # n_layers + 1

    # final model p_correct
    lp = F.log_softmax(out.logits[0, pred_pos].float().cpu(), dim=-1)
    p_correct = float(lp[target_id].exp())

    print(f"\n{'='*68}")
    print(f"  {step}   target='{EXPECTED}'  p_correct={p_correct:.3f}")
    print(f"{'='*68}")
    print(f"  {'hs':>4}  {'layer':>6}  {'rank':>7}  top-1 token")
    print(f"  {'-'*50}")

    trace = []
    for hs_idx in range(n_hs):
        h = out.hidden_states[hs_idx][0, pred_pos].float().cpu()
        h_norm = F.layer_norm(h, (h.shape[-1],), ln_w, ln_b)
        logits = h_norm @ Wu
        rank   = int((logits > logits[target_id]).sum())
        top1   = tok.decode([int(logits.argmax())])
        layer  = hs_idx - 1  # hs[0] = embed, hs[k+1] = after layer k
        trace.append((hs_idx, layer, rank, top1))
        print(f"  {hs_idx:>4}  {str(layer) if layer >= 0 else 'emb':>6}  {rank:>7}  {repr(top1)}")

    # first and last hs where target is in top-3
    in_top3 = [(hs, L, r, t) for hs, L, r, t in trace if r < 3]
    if in_top3:
        first = in_top3[0]
        last  = in_top3[-1]
        print(f"\n  In top-3: first at hs={first[0]} (after L{first[1]}), "
              f"last at hs={last[0]} (after L{last[1]})")
    else:
        print(f"\n  Never in top-3")

    # ── per-head VO attribution at LAYER_VO ──────────────────────────────
    print(f"\n  Per-head VO at L{LAYER_VO}:")
    n_heads = model.config.num_attention_heads
    Hh      = model.config.hidden_size // n_heads

    ctx_store = {}
    def hook(module, inp, out_h):
        ctx_store["ctx"] = inp[0].detach().cpu().float()
    handle = model.gpt_neox.layers[LAYER_VO].attention.dense.register_forward_hook(hook)
    model(id_t, output_hidden_states=True)
    handle.remove()

    h_prev = out.hidden_states[LAYER_VO][0, pred_pos].float().cpu()
    ctx    = ctx_store["ctx"][0, pred_pos]
    W_O    = model.gpt_neox.layers[LAYER_VO].attention.dense.weight.float().cpu()
    b_O    = model.gpt_neox.layers[LAYER_VO].attention.dense.bias.float().cpu()

    head_ranks = []
    for h_idx in range(n_heads):
        ctx_h   = ctx[h_idx * Hh : (h_idx+1) * Hh]
        W_O_h   = W_O[:, h_idx * Hh : (h_idx+1) * Hh]
        contrib = h_prev + W_O_h @ ctx_h + b_O / n_heads
        h_norm  = F.layer_norm(contrib, (contrib.shape[-1],), ln_w, ln_b)
        logits  = h_norm @ Wu
        r       = int((logits > logits[target_id]).sum())
        t       = tok.decode([int(logits.argmax())])
        head_ranks.append((h_idx, r, t))

    head_ranks.sort(key=lambda x: x[1])
    print(f"  {'head':>5}  {'rank':>7}  top-1")
    for h_idx, r, t in head_ranks[:6]:
        marker = " ★" if r < 10 else ""
        print(f"  h{h_idx:>4}  {r:>7}  {repr(t)}{marker}")

    del model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Prompt: {repr(PREFIX)}")
    print(f"Target: {repr(EXPECTED)}")

    for step in STEPS:
        run_step(step, device)


if __name__ == "__main__":
    main()
