#!/usr/bin/env python3
"""
stage_c_localize.py — Exp 47: Circuit localization for stride-2 counting

Key question: does decimal stride-2 (hint_dec_easy) share circuitry with the
hex stride-1 carry circuit (L21, h0-h5), or are they fully independent?

Three probes on pythia-410m at four checkpoints (step5000/32000/64000/143000):

  hint_dec_easy  "+2: 2, 4, 6, 8, 10," → " 12"   decimal stride-2 WITH hint
  bare_dec_easy  "2, 4, 6, 8, 10,"     → " 12"   decimal stride-2 NO hint (control)
  hint_hex_trap  "+2: 0x0b, 0x0d, 0x0f, 0x" → "11"  stride-2 answer, wrong="10"

Sub-experiments:
  A. Logit-lens rank profile: rank of target token at each layer's output.
     Identifies the producing layer (min-rank layer) and whether it shifts.
  B. Attention at producing layer from pred_pos: what positions are read?
     Key: does decimal stride-2 attend to "+2:" tokens?
  C. For hint_hex_trap: track rank of WRONG token "10" (the carry reflex output)
     to see where the stride-1 circuit's output comes from.

Step selection rationale:
  step5000  — first unstable emergence of decimal stride-2 (p=0.62)
  step32000 — grokking jump (p=0.74, also p_wrong=0.202 for carry trap)
  step64000 — post-grokking peak (p_dec=0.89, p_wrong_carry=0.578 — both peak)
  step143000— final
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")
MODEL     = "pythia-410m"
N_LAYERS  = 24

STEPS = ["step5000", "step32000", "step64000", "step143000"]

PROBES = [
    dict(name="hint_dec_easy", prefix="+2: 2, 4, 6, 8, 10,", target=" 12", wrong=None),
    dict(name="bare_dec_easy", prefix="2, 4, 6, 8, 10,",      target=" 12", wrong=None),
    dict(name="hint_hex_trap", prefix="+2: 0x0b, 0x0d, 0x0f, 0x", target="11", wrong="10"),
]


@torch.no_grad()
def full_probe(model, id_t, target_id, wrong_id, device):
    pred_pos = id_t.shape[1] - 1

    out = model(id_t, output_hidden_states=True, output_attentions=True)

    # p_correct
    logits = out.logits[0, pred_pos].float().cpu()
    probs  = F.softmax(logits, dim=-1)
    p      = float(probs[target_id])
    pw     = float(probs[wrong_id]) if wrong_id is not None else None

    W_U  = model.embed_out.weight.detach().float()
    ln_f = model.gpt_neox.final_layer_norm

    def rank_of(hidden, query_id):
        normed = ln_f(hidden.unsqueeze(0).unsqueeze(0))[0, 0]
        lgs    = (W_U @ normed).float().cpu()
        return int((lgs > lgs[query_id]).sum().item()) + 1

    # logit-lens rank profiles
    layer_ranks        = {}
    layer_ranks_wrong  = {} if wrong_id is not None else None

    for L in range(N_LAYERS):
        h = out.hidden_states[L + 1][0, pred_pos].detach().float()
        layer_ranks[L] = rank_of(h, target_id)
        if wrong_id is not None:
            layer_ranks_wrong[L] = rank_of(h, wrong_id)

    # attention at every layer from pred_pos
    attn_all = []
    for L in range(N_LAYERS):
        a = out.attentions[L][0, :, pred_pos, :].detach().float().cpu()
        # mean across all heads: shape [seq]
        attn_all.append(a.mean(dim=0).tolist())

    return p, pw, layer_ranks, layer_ranks_wrong, attn_all


def fmt_rank_profile(ranks):
    best_L = min(ranks, key=ranks.get)
    window = range(max(0, best_L - 2), min(N_LAYERS, best_L + 4))
    parts  = [f"L{L}{'*' if L == best_L else ' '}:{ranks[L]}"
              for L in window]
    return "  ".join(parts)


def fmt_attn_top(attn_vec, tokens, n=4):
    top = sorted(range(len(attn_vec)), key=lambda i: attn_vec[i], reverse=True)[:n]
    return "  ".join(f"pos{i}={tokens[i]!r}({attn_vec[i]:.3f})" for i in top)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    final_ckpt = CKPT_BASE / MODEL / "step143000"
    tok = AutoTokenizer.from_pretrained(str(final_ckpt))

    # Pre-tokenize all probes
    probe_meta = []
    for probe in PROBES:
        ids_p    = tok(probe["prefix"])["input_ids"]
        ids_full = tok(probe["prefix"] + probe["target"])["input_ids"]
        target_id = ids_full[len(ids_p)]
        assert tok(probe["target"])["input_ids"] == [target_id]
        id_t = torch.tensor(ids_p).unsqueeze(0).to(device)
        tokens = [tok.decode([i]) for i in ids_p]

        wrong_id = None
        if probe["wrong"]:
            ids_w = tok(probe["prefix"] + probe["wrong"])["input_ids"]
            wrong_id = ids_w[len(ids_p)]

        probe_meta.append(dict(
            name=probe["name"], id_t=id_t, tokens=tokens,
            target_id=target_id, wrong_id=wrong_id,
        ))

    all_results = {m["name"]: {} for m in probe_meta}

    for step in STEPS:
        ckpt = CKPT_BASE / MODEL / step
        print(f"\n{'='*72}")
        print(f"  {step}")
        print(f"{'='*72}")

        model = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt), torch_dtype=torch.float32,
            attn_implementation="eager",
        ).eval().to(device)

        for m in probe_meta:
            p, pw, ranks, ranks_w, attn_all = full_probe(
                model, m["id_t"], m["target_id"], m["wrong_id"], device
            )
            prod_L = min(ranks, key=ranks.get)

            pw_str = f"  p_wrong={pw:.4f}" if pw is not None else ""
            print(f"\n  [{m['name']}]  p={p:.4f}{pw_str}")
            print(f"    Rank profile:    {fmt_rank_profile(ranks)}")
            if ranks_w:
                prod_L_w = min(ranks_w, key=ranks_w.get)
                print(f"    Wrong rank prof: {fmt_rank_profile(ranks_w)}")
                print(f"    (correct prod_L={prod_L}  wrong prod_L={prod_L_w})")
            print(f"    Attn@prod_L={prod_L}: "
                  f"{fmt_attn_top(attn_all[prod_L], m['tokens'])}")
            # Also show attn at L21 for comparison with hex carry circuit
            if prod_L != 21:
                print(f"    Attn@L21:        "
                      f"{fmt_attn_top(attn_all[21], m['tokens'])}")

            all_results[m["name"]][step] = {
                "p_correct":         round(p, 4),
                "p_wrong":           round(pw, 4) if pw is not None else None,
                "layer_ranks":       {str(k): v for k, v in ranks.items()},
                "layer_ranks_wrong": ({str(k): v for k, v in ranks_w.items()}
                                      if ranks_w else None),
                "producing_layer":   prod_L,
                "attn_at_prod_L":    [round(x, 4) for x in attn_all[prod_L]],
                "attn_at_L21":       [round(x, 4) for x in attn_all[21]],
            }

        del model
        torch.cuda.empty_cache()

    out = Path(__file__).parent / "results" / "stage_c.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
