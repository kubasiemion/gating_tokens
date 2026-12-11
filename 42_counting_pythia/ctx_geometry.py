#!/usr/bin/env python3
"""
ctx_geometry.py — Exp 42: two targeted probes from Gemini review

1. ctx_h8 test: does W_O_h8 @ ctx_h8 encode the successor WITHOUT h_prev?
   Captures the actual context vector from a live forward pass (not raw
   token embeddings) and tests whether h8 is actively computing the
   transition or gating/modulating what h_prev already brought.

   Decomposition:
     h_prev alone   → rank(target)?    (what layers 0-9 deposited at pred_pos)
     VO only        → rank(target)?    (what h8's attention output alone encodes)
     combined       → rank(target)?    (full VO attribution, known from Part B/D)

   If VO_only rank << h_prev rank: h8 is ACTIVE — computes transition from
     the attended token's accumulated representation.
   If h_prev rank << VO_only rank: h8 is MODULATING — pred_pos already knows
     the answer; h8 confirms/sharpens an existing direction.

2. Embedding geometry: do 96-99 embeddings cluster more tightly than 1-9?
   Tests Gemini's hypothesis that the lower pure-VO ranks for 96-99 (Finding 19)
   reflect compressed embedding clusters near dense boundary zones.
"""

import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT  = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints/pythia-410m/step143000")
LAYER = 10
HEAD  = 8

PROMPTS = [
    ("L0_carry1",   "C:6, C:7, C:8, C:9, C:",                               "10"),
    ("L1_basic",    "A:1, B:2, A:3, B:4, A:5, B:",                          "6"),
    ("L0_basic",    "C:1, C:2, C:3, C:4, C:5, C:",                          "6"),
    ("readinc_inc", "read 1, read 1, inc 2, read 2, read 2, inc 3, read 3, inc", " 4"),
    ("dec_carry9",  "State is 8. Incrementing to 9. State is 9. Incrementing to", " 10"),
]


def ll_rank(h, ln_w, ln_b, Wu, tid):
    logits = F.layer_norm(h.float(), (h.shape[-1],), ln_w, ln_b) @ Wu
    return int((logits > logits[tid]).sum())


@torch.no_grad()
def probe(prefix_ids, target_id, model, device, ln_w, ln_b, Wu):
    Nh = model.config.num_attention_heads
    Hh = model.config.hidden_size // Nh

    ctx_store = {}
    def hook(module, inp, out):
        ctx_store["ctx"] = inp[0].detach().cpu().float()
    handle = model.gpt_neox.layers[LAYER].attention.dense.register_forward_hook(hook)

    id_t = torch.tensor(prefix_ids, dtype=torch.long).unsqueeze(0).to(device)
    out  = model(id_t, output_hidden_states=True)
    handle.remove()

    pred_pos = len(prefix_ids) - 1
    h_prev   = out.hidden_states[LAYER][0, pred_pos].float().cpu()
    ctx_h8   = ctx_store["ctx"][0, pred_pos, HEAD*Hh : (HEAD+1)*Hh]

    W_O    = model.gpt_neox.layers[LAYER].attention.dense.weight.float().cpu()
    b_O    = model.gpt_neox.layers[LAYER].attention.dense.bias.float().cpu()
    W_O_h8 = W_O[:, HEAD*Hh : (HEAD+1)*Hh]

    vo_only  = W_O_h8 @ ctx_h8 + b_O / Nh
    combined = h_prev + vo_only

    return (ll_rank(h_prev,   ln_w, ln_b, Wu, target_id),
            ll_rank(vo_only,  ln_w, ln_b, Wu, target_id),
            ll_rank(combined, ln_w, ln_b, Wu, target_id))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok    = AutoTokenizer.from_pretrained(str(CKPT))
    model  = GPTNeoXForCausalLM.from_pretrained(
        str(CKPT), torch_dtype=torch.float16).eval().to(device)

    ln_w = model.gpt_neox.final_layer_norm.weight.float().cpu()
    ln_b = model.gpt_neox.final_layer_norm.bias.float().cpu()
    Wu   = model.embed_out.weight.float().cpu().T

    # ── 1. ctx_h8 decomposition ───────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"  L{LAYER}h{HEAD} ctx_h8 test  (live forward pass, actual attention output)")
    print(f"{'='*72}")
    print(f"  {'prompt':<20}  {'h_prev alone':>13}  {'VO only':>8}  {'combined':>9}  verdict")
    print(f"  {'-'*72}")

    for name, prefix, expected in PROMPTS:
        prefix_ids = tok(prefix)["input_ids"]
        full_ids   = tok(prefix + expected)["input_ids"]
        target_id  = full_ids[len(prefix_ids)]

        r_prev, r_vo, r_both = probe(prefix_ids, target_id, model, device, ln_w, ln_b, Wu)

        if r_vo < r_prev / 5 and r_vo < 20:
            verdict = "ACTIVE"
        elif r_prev < r_vo / 5 and r_prev < 20:
            verdict = "MODULATING"
        elif r_both < min(r_prev, r_vo) / 2:
            verdict = "synergistic"
        else:
            verdict = "mixed"

        print(f"  {name:<20}  {r_prev:>13}  {r_vo:>8}  {r_both:>9}  {verdict}")

    # ── 2. Embedding geometry: 1-10 vs 96-101 ────────────────────────────
    W_e = model.gpt_neox.embed_in.weight.float().cpu()

    def embed(d):
        ids = tok(str(d))["input_ids"]
        return W_e[ids[0]] if len(ids) == 1 else None

    print(f"\n{'='*72}")
    print(f"  Token embedding geometry — do high-magnitude digits cluster more tightly?")
    print(f"{'='*72}")

    for label, digits in [("1–10", range(1, 11)), ("96–101", range(96, 102))]:
        vecs = [(d, e) for d in digits if (e := embed(d)) is not None]
        if len(vecs) < 2:
            continue
        ns   = torch.stack([v for _, v in vecs])
        norms = ns.norm(dim=1)

        # pairwise L2
        diffs = []
        for i in range(len(vecs)):
            for j in range(i+1, len(vecs)):
                diffs.append(float((vecs[i][1] - vecs[j][1]).norm()))

        # nearest-neighbour L2
        nn_dists = []
        for i in range(len(vecs)):
            others = [float((vecs[i][1] - vecs[j][1]).norm())
                      for j in range(len(vecs)) if j != i]
            nn_dists.append(min(others))

        print(f"\n  {label}:")
        print(f"    mean pairwise L2 : {sum(diffs)/len(diffs):.2f}  "
              f"(min={min(diffs):.2f}  max={max(diffs):.2f})")
        print(f"    mean NN dist     : {sum(nn_dists)/len(nn_dists):.2f}")
        print(f"    mean embed norm  : {norms.mean():.2f}  (std={norms.std():.2f})")

        # cosine similarities between consecutive digits
        print(f"    consecutive cosine sims:")
        for i in range(len(vecs) - 1):
            d0, e0 = vecs[i]
            d1, e1 = vecs[i+1]
            cos = float(F.cosine_similarity(e0.unsqueeze(0), e1.unsqueeze(0)))
            print(f"      {d0}→{d1}: {cos:.4f}")

    del model


if __name__ == "__main__":
    main()
