#!/usr/bin/env python3
"""
stage_b_circuit_trace.py — Exp 45: Checkpoint-traced circuit competition

Track per-head VO attribution across 160m checkpoints (step16000/32000/143000)
for three prompts:
  - nl_inc_baseline  (stable control)
  - nl_dec_mid       (arithmetic circuit — expect regression at step32000)
  - nl_dec_to_zero   (shortcut circuit  — expect strengthening at step32000)

Probe layer: L8 (exp 44 Finding 5: producing layer for all three prompts at 160m).
All runs in float32 to avoid NaN at deep layers.

End summary: for each prompt, report the head that dominates at step143000,
then track that head's rank across all three checkpoints to make the competition
directly visible.
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")
STEPS     = ["step16000", "step32000", "step143000"]
PROBE_L   = 8  # 160m producing layer

STATE_VAL_POS   = [2, 12, 22]
PREV_TARGET_POS = [8, 18]
VERB_POS        = [4, 5, 6, 14, 15, 16, 24, 25, 26]

PROMPTS = [
    ("nl_inc_baseline",
     "State is 4. Incrementing to 5. State is 5. Incrementing to 6. State is 6. Incrementing to",
     " 7"),
    ("nl_dec_mid",
     "State is 27. Decrementing to 26. State is 26. Decrementing to 25. State is 25. Decrementing to",
     " 24"),
    ("nl_dec_to_zero",
     "State is 3. Decrementing to 2. State is 2. Decrementing to 1. State is 1. Decrementing to",
     " 0"),
]


def ll_rank(h, ln_w, ln_b, Wu, target_id):
    logits = F.layer_norm(h.float(), (h.shape[-1],), ln_w, ln_b) @ Wu
    return int((logits > logits[target_id]).sum())


def attn_fractions(attn_w):
    sv  = sum(float(attn_w[p]) for p in STATE_VAL_POS   if p < len(attn_w))
    pt  = sum(float(attn_w[p]) for p in PREV_TARGET_POS if p < len(attn_w))
    vb  = sum(float(attn_w[p]) for p in VERB_POS        if p < len(attn_w))
    top3_pos = attn_w.topk(min(3, len(attn_w))).indices.tolist()
    return sv, pt, vb, top3_pos


@torch.no_grad()
def probe_one_step(ckpt_path):
    tok    = AutoTokenizer.from_pretrained(str(ckpt_path))
    model  = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt_path), torch_dtype=torch.float32,
        attn_implementation="eager",
    ).eval().to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device

    n_heads = model.config.num_attention_heads
    Hh      = model.config.hidden_size // n_heads
    ln_w    = model.gpt_neox.final_layer_norm.weight.float().cpu()
    ln_b    = model.gpt_neox.final_layer_norm.bias.float().cpu()
    Wu      = model.embed_out.weight.float().cpu().T

    step_results = {}

    for pname, prefix, expected in PROMPTS:
        ids_p     = tok(prefix)["input_ids"]
        ids_f     = tok(prefix + expected)["input_ids"]
        if len(ids_f) <= len(ids_p):
            step_results[pname] = None
            continue
        target_id = ids_f[len(ids_p)]
        pred_pos  = len(ids_p) - 1
        tokens    = [tok.decode([i]) for i in ids_p]
        id_t      = torch.tensor(ids_p, dtype=torch.long).unsqueeze(0).to(device)

        attn_store, ctx_store = {}, {}

        def hook_attn(module, inp, out):
            attn_store["w"] = out[1].detach().cpu().float()

        def hook_ctx(module, inp, out):
            ctx_store["ctx"] = inp[0].detach().cpu().float()

        ha = model.gpt_neox.layers[PROBE_L].attention.register_forward_hook(hook_attn)
        hc = model.gpt_neox.layers[PROBE_L].attention.dense.register_forward_hook(hook_ctx)
        out = model(id_t, output_hidden_states=True, output_attentions=True)
        ha.remove(); hc.remove()

        h_prev = out.hidden_states[PROBE_L][0, pred_pos].float().cpu()
        ctx    = ctx_store["ctx"][0, pred_pos]
        W_O    = model.gpt_neox.layers[PROBE_L].attention.dense.weight.float().cpu()
        b_O    = model.gpt_neox.layers[PROBE_L].attention.dense.bias.float().cpu()

        head_ranks = []
        head_attns = []
        for h in range(n_heads):
            ctx_h   = ctx[h*Hh:(h+1)*Hh]
            W_O_h   = W_O[:, h*Hh:(h+1)*Hh]
            contrib = h_prev + W_O_h @ ctx_h + b_O / n_heads
            r = ll_rank(contrib, ln_w, ln_b, Wu, target_id)
            head_ranks.append((h, r))

            attn_w = attn_store["w"][0, h, pred_pos]
            sv, pt, vb, top3 = attn_fractions(attn_w)
            head_attns.append({"sv": round(sv, 3), "pt": round(pt, 3),
                                "vb": round(vb, 3), "top3_pos": top3})

        head_ranks.sort(key=lambda x: x[1])
        top4 = [(h, r) for h, r in head_ranks[:4]]
        best_h = top4[0][0]

        step_results[pname] = {
            "top4":       top4,
            "best_h":     best_h,
            "best_rank":  top4[0][1],
            "attn":       head_attns[best_h],
            "all_ranks":  {h: r for h, r in head_ranks},
        }

    del model
    torch.cuda.empty_cache()
    return step_results


def main():
    all_results = {}

    for step in STEPS:
        ckpt = CKPT_BASE / "pythia-160m" / step
        if not ckpt.exists():
            print(f"\n{step}: missing checkpoint")
            continue

        print(f"\n{'='*72}")
        print(f"  160m / {step}")
        print(f"{'='*72}")

        res = probe_one_step(ckpt)
        all_results[step] = res

        for pname, _, expected in PROMPTS:
            r = res.get(pname)
            if r is None:
                print(f"\n  [{pname}] — tokenizer issue")
                continue
            top4_str = "  ".join(f"h{h}:rank={rk}" for h, rk in r["top4"])
            a = r["attn"]
            top3_str = str(r["attn"]["top3_pos"])
            print(f"\n  [{pname}]  target={repr(expected.strip())}")
            print(f"  Top-4: {top4_str}")
            print(f"  h{r['best_h']} attn: SV={a['sv']:.3f}  PT={a['pt']:.3f}  VB={a['vb']:.3f}  top3_pos={top3_str}")

    # Competition summary: track the step143000 winner head for each prompt
    # across all checkpoints
    print(f"\n{'='*72}")
    print(f"  Competition summary — best-final-checkpoint head rank across steps")
    print(f"{'='*72}")
    final = all_results.get("step143000", {})
    header = f"  {'prompt':<20}  {'head':>5}  " + "  ".join(f"{s:>12}" for s in STEPS)
    print(header)
    print("  " + "-" * (len(header) - 2))

    for pname, _, _ in PROMPTS:
        f = final.get(pname)
        if f is None:
            continue
        winner_h = f["best_h"]
        ranks = []
        for step in STEPS:
            r = all_results.get(step, {}).get(pname)
            if r is None:
                ranks.append("   —")
            else:
                ranks.append(f"{r['all_ranks'].get(winner_h, -1):>12}")
        print(f"  {pname:<20}  h{winner_h:>3}  " + "  ".join(ranks))

    out_path = Path(__file__).parent / "results" / "stage_b.json"
    with open(out_path, "w") as f:
        json.dump(
            {step: {pname: {k: v for k, v in res.items() if k != "all_ranks"}
                    for pname, res in step_res.items() if res is not None}
             for step, step_res in all_results.items()},
            f, indent=2
        )
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
