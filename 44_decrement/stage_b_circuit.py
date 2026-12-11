#!/usr/bin/env python3
"""
stage_b_circuit.py — Exp 44: Circuit localization for decrement

Per-head VO attribution at the producing layer. For each prompt, probe at:
  - the INCREMENT producing layer (L10 at 410m, L7 at 1b) — is the increment
    head already active for decrement at that depth?
  - the DECREMENT producing layer (from Stage A) — what head dominates?

NL prompt token structure (28 tokens, same for inc and dec):
  0:'State'  1:' is'  2:<N>  3:'.'
  4:<verb0>  5:'ment'  6:'ing'  7:' to'  8:<N-1>  9:'.'
  10:' State' 11:' is' 12:<N-1> 13:'.'
  14:<verb0> 15:'ment' 16:'ing' 17:' to' 18:<N-2> 19:'.'
  20:' State' 21:' is' 22:<N-2> 23:'.'
  24:<verb0> 25:'ment' 26:'ing' 27:' to'   ← pred_pos

Where verb0 is ' Incre' (inc) or ' Decre' (dec).

Position classification:
  state_vals   : [2, 12, 22]  — number after "State is"
  prev_targets : [8, 18]      — number after "Decrementing/Incrementing to" (shown in context)
  verb_tokens  : [4,5,6, 14,15,16, 24,25,26]  — the operator subtokens
"""

import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

# NL position structure (fixed by format)
STATE_VAL_POS    = [2, 12, 22]
PREV_TARGET_POS  = [8, 18]
VERB_POS         = [4, 5, 6, 14, 15, 16, 24, 25, 26]

# From Stage A: producing layers (prod_L = first layer entering top-3)
# Format: (model_tag, ckpt_rel, prompt_name, prefix, expected, probe_layers)
# probe_layers: list — we probe at each, to compare inc-layer vs dec-layer
PROBES_BY_MODEL = {
    "410m": {
        "ckpt": "pythia-410m/step143000",
        "prompts": [
            ("nl_inc_baseline",
             "State is 4. Incrementing to 5. State is 5. Incrementing to 6. State is 6. Incrementing to",
             " 7",
             [10]),           # inc prod_L

            ("nl_dec_mid",
             "State is 27. Decrementing to 26. State is 26. Decrementing to 25. State is 25. Decrementing to",
             " 24",
             [10, 18]),       # at inc_L and at dec prod_L

            ("nl_dec_probe10",
             "State is 12. Decrementing to 11. State is 11. Decrementing to 10. State is 10. Decrementing to",
             " 9",
             [10, 16]),

            ("nl_dec_to_zero",
             "State is 3. Decrementing to 2. State is 2. Decrementing to 1. State is 1. Decrementing to",
             " 0",
             [10, 16]),
        ],
    },
    "1b": {
        "ckpt": "pythia-1b/step143000",
        "prompts": [
            ("nl_inc_baseline",
             "State is 4. Incrementing to 5. State is 5. Incrementing to 6. State is 6. Incrementing to",
             " 7",
             [7]),            # inc prod_L

            ("nl_dec_mid",
             "State is 27. Decrementing to 26. State is 26. Decrementing to 25. State is 25. Decrementing to",
             " 24",
             [7, 11]),        # at inc_L and at dec prod_L

            ("nl_dec_probe10",
             "State is 12. Decrementing to 11. State is 11. Decrementing to 10. State is 10. Decrementing to",
             " 9",
             [7, 10]),

            ("nl_dec_to_zero",
             "State is 3. Decrementing to 2. State is 2. Decrementing to 1. State is 1. Decrementing to",
             " 0",
             [6]),
        ],
    },
}


def ll_rank(h, ln_w, ln_b, Wu, target_id):
    logits = F.layer_norm(h.float(), (h.shape[-1],), ln_w, ln_b) @ Wu
    return int((logits > logits[target_id]).sum())


def summarise_attn(attn_w, tokens):
    """Return attention mass on state_val, prev_target, verb positions,
       most-recent state val (pos 22), and top-8 positions."""
    sv   = sum(float(attn_w[p]) for p in STATE_VAL_POS if p < len(attn_w))
    pt   = sum(float(attn_w[p]) for p in PREV_TARGET_POS if p < len(attn_w))
    vb   = sum(float(attn_w[p]) for p in VERB_POS if p < len(attn_w))
    rec  = float(attn_w[22]) if 22 < len(attn_w) else 0.0

    top8 = attn_w.topk(min(8, len(attn_w))).indices.tolist()
    top8_strs = []
    for pos in sorted(top8):
        ctx = tokens[max(0, pos-1):pos+2]
        ptype = ("SV" if pos in STATE_VAL_POS
                 else "PT" if pos in PREV_TARGET_POS
                 else "VB" if pos in VERB_POS
                 else "  ")
        top8_strs.append(f"pos{pos}[{ptype}]={attn_w[pos]:.3f}{ctx}")

    return sv, pt, vb, rec, top8_strs


@torch.no_grad()
def run_model(model_tag, cfg):
    ckpt   = CKPT_BASE / cfg["ckpt"]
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
    print(f"  {model_tag}  ({n_heads} heads)")
    print(f"{'='*72}")

    for pname, prefix, expected, probe_layers in cfg["prompts"]:
        ids_p     = tok(prefix)["input_ids"]
        ids_f     = tok(prefix + expected)["input_ids"]
        target_id = ids_f[len(ids_p)]
        pred_pos  = len(ids_p) - 1
        tokens    = [tok.decode([i]) for i in ids_p]

        id_t = torch.tensor(ids_p, dtype=torch.long).unsqueeze(0).to(device)

        for probe_L in probe_layers:
            attn_store, ctx_store = {}, {}

            def hook_attn(module, inp, out, _L=probe_L):
                attn_store["w"] = out[1].detach().cpu().float()
            def hook_ctx(module, inp, out):
                ctx_store["ctx"] = inp[0].detach().cpu().float()

            ha = model.gpt_neox.layers[probe_L].attention.register_forward_hook(hook_attn)
            hc = model.gpt_neox.layers[probe_L].attention.dense.register_forward_hook(hook_ctx)
            out = model(id_t, output_hidden_states=True, output_attentions=True)
            ha.remove(); hc.remove()

            h_prev = out.hidden_states[probe_L][0, pred_pos].float().cpu()
            ctx    = ctx_store["ctx"][0, pred_pos]
            W_O    = model.gpt_neox.layers[probe_L].attention.dense.weight.float().cpu()
            b_O    = model.gpt_neox.layers[probe_L].attention.dense.bias.float().cpu()

            head_ranks = []
            for h in range(n_heads):
                ctx_h   = ctx[h*Hh:(h+1)*Hh]
                W_O_h   = W_O[:, h*Hh:(h+1)*Hh]
                contrib = h_prev + W_O_h @ ctx_h + b_O / n_heads
                r = ll_rank(contrib, ln_w, ln_b, Wu, target_id)
                head_ranks.append((h, r))
            head_ranks.sort(key=lambda x: x[1])

            best_h, best_r = head_ranks[0]
            attn_w = attn_store["w"][0, best_h, pred_pos]

            sv, pt, vb, rec, top8_strs = summarise_attn(attn_w, tokens)

            print(f"\n  [{pname}] @ L{probe_L}  target={repr(expected.strip())}")
            print(f"  Top-4 heads: " +
                  "  ".join(f"h{h}:rank={r}" for h, r in head_ranks[:4]))
            print(f"  h{best_h} attn summary:")
            print(f"    state_vals(SV) {STATE_VAL_POS}: {sv:.3f}")
            print(f"    prev_targets(PT) {PREV_TARGET_POS}: {pt:.3f}")
            print(f"    verb_tokens(VB): {vb:.3f}")
            print(f"    most_recent_SV pos22: {rec:.3f}")
            print(f"  Top-8 positions:")
            for s in top8_strs:
                print(f"    {s}")

    del model


def main():
    for model_tag, cfg in PROBES_BY_MODEL.items():
        run_model(model_tag, cfg)


if __name__ == "__main__":
    main()
