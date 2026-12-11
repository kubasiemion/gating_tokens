#!/usr/bin/env python3
"""
stage_c_checkpoint_trace.py — Exp 46: Checkpoint trace of hex circuits

Traces per-head VO attribution at the identified producing layers across
410m checkpoints. Focuses on 0x0f_carry @ L21 (the phase-transition case)
and 0x09_carry @ L15 for comparison.

For each checkpoint, computes:
  - per-head rank at the producing layer
  - p_correct (behavioral)
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

STEPS_410M = [
    "step1000", "step2000", "step3000", "step4000", "step5000",
    "step6000", "step7000", "step8000", "step16000", "step32000",
    "step64000", "step100000", "step143000",
]

# from Stage B: 410m producing layers
PROBES = [
    ("0x0f_carry", "0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x", "10", 21),
    ("0x09_carry", "0x05, 0x06, 0x07, 0x08, 0x09, 0x0",  "a", 15),
    ("0x0b_mid",   "0x07, 0x08, 0x09, 0x0a, 0x0",         "b", 11),
]


@torch.no_grad()
def trace_checkpoint(model, tok, prefix, target_str, probe_L, device):
    ids = tok(prefix)["input_ids"]
    target_id = tok(target_str)["input_ids"][0]
    pred_pos = len(ids) - 1
    id_t = torch.tensor(ids).unsqueeze(0).to(device)

    n_heads = model.config.num_attention_heads
    Hh      = model.config.hidden_size // n_heads

    ctx_store = {}
    hooks = []

    def make_ctx_hook(L):
        def h(module, inp, out):
            ctx_store[L] = inp[0][0, pred_pos].detach().float()
        return h

    hooks.append(
        model.gpt_neox.layers[probe_L].attention.dense
        .register_forward_hook(make_ctx_hook(probe_L))
    )

    out = model(id_t, output_hidden_states=True)
    for h in hooks:
        h.remove()

    # p_correct
    logits = out.logits[0, pred_pos].float().cpu()
    p = float(F.log_softmax(logits, dim=-1)[target_id].exp())

    # per-head ranks at probe_L
    W_U = model.embed_out.weight.detach().float()
    ln_f = model.gpt_neox.final_layer_norm
    hidden_states = out.hidden_states

    def rank_of(hidden):
        normed = ln_f(hidden.unsqueeze(0).unsqueeze(0))[0, 0]
        logits_ln = W_U @ normed
        return int((logits_ln > logits_ln[target_id]).sum().item()) + 1

    h_prev = hidden_states[probe_L][0, pred_pos].detach().float()
    W_O = model.gpt_neox.layers[probe_L].attention.dense.weight.detach().float()
    b_O = model.gpt_neox.layers[probe_L].attention.dense.bias.detach().float()
    ctx = ctx_store[probe_L]

    head_ranks = {}
    for hd in range(n_heads):
        ctx_h  = ctx[hd*Hh:(hd+1)*Hh]
        W_O_h  = W_O[:, hd*Hh:(hd+1)*Hh]
        contrib = h_prev + W_O_h @ ctx_h + b_O / n_heads
        head_ranks[hd] = rank_of(contrib)

    return {"p_correct": round(p, 4), "head_ranks": head_ranks}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "pythia-410m"
    tok = AutoTokenizer.from_pretrained(
        str(CKPT_BASE / model_name / "step143000")
    )
    all_results = {p[0]: {} for p in PROBES}

    for pname, prefix, target, probe_L in PROBES:
        print(f"\n{'='*72}")
        print(f"  {pname}  @ L{probe_L}   target={repr(target)}")
        print(f"{'='*72}")

        n_heads_max = 16  # 410m has 16 heads
        top_n = 6
        hdr = f"  {'step':<12}  {'p_cor':>6}  " + \
              "  ".join(f"h{h:02d}" for h in range(top_n))
        print(hdr)
        print(f"  {'-'*70}")

        for step in STEPS_410M:
            ckpt = CKPT_BASE / model_name / step
            model = GPTNeoXForCausalLM.from_pretrained(
                str(ckpt), torch_dtype=torch.float32,
            ).eval().to(device)

            res = trace_checkpoint(model, tok, prefix, target, probe_L, device)
            all_results[pname][step] = res

            del model
            torch.cuda.empty_cache()

            hr = res["head_ranks"]
            top_heads = sorted(hr, key=hr.get)[:top_n]
            head_str = "  ".join(f"h{hd}:{hr[hd]:>4}" for hd in top_heads)
            print(f"  {step:<12}  {res['p_correct']:>6.4f}  {head_str}")

    out = Path(__file__).parent / "results" / "stage_c.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
