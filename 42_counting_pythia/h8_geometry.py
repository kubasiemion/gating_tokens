#!/usr/bin/env python3
"""
h8_geometry.py — Exp 42: geometry of the L10h8 carry transform (410M)

Q: Does W_O_h8 @ W_V_h8 implement a successor operator on digit tokens?

Method: pure matrix algebra — extract W_V_h8, W_O_h8, apply to raw
digit token embeddings (with input_layernorm of L10), check logit-lens
rank of d+1 and cosine similarity to W_u[d+1]. No model forward pass.

Also reports SVD structure of the VO matrix and top input/output singular
directions to characterise the numerical subspace hypothesis.
"""

import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT  = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints/pythia-410m/step143000")
LAYER = 10
HEAD  = 8
CTRL  = 0   # control head for comparison


@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(str(CKPT))
    m   = GPTNeoXForCausalLM.from_pretrained(str(CKPT), torch_dtype=torch.float16).eval()

    H  = m.config.hidden_size           # 1024
    Nh = m.config.num_attention_heads   # 16
    Hh = H // Nh                        # 64

    qkv_w   = m.gpt_neox.layers[LAYER].attention.query_key_value.weight.float().cpu()
    qkv_b   = m.gpt_neox.layers[LAYER].attention.query_key_value.bias.float().cpu()
    W_O_all = m.gpt_neox.layers[LAYER].attention.dense.weight.float().cpu()  # [H, H]
    b_O     = m.gpt_neox.layers[LAYER].attention.dense.bias.float().cpu()
    ln_in_w = m.gpt_neox.layers[LAYER].input_layernorm.weight.float().cpu()
    ln_in_b = m.gpt_neox.layers[LAYER].input_layernorm.bias.float().cpu()
    ln_f_w  = m.gpt_neox.final_layer_norm.weight.float().cpu()
    ln_f_b  = m.gpt_neox.final_layer_norm.bias.float().cpu()
    W_u     = m.embed_out.weight.float().cpu()           # [vocab, H]
    W_e     = m.gpt_neox.embed_in.weight.float().cpu()   # [vocab, H]
    del m

    def get_head(h):
        WV = qkv_w[2*H + h*Hh : 2*H + (h+1)*Hh, :]   # [Hh, H]
        bV = qkv_b[2*H + h*Hh : 2*H + (h+1)*Hh]
        WO = W_O_all[:, h*Hh : (h+1)*Hh]               # [H, Hh]
        return WV, bV, WO

    WV8, bV8, WO8 = get_head(HEAD)
    WV0, bV0, WO0 = get_head(CTRL)

    def vo(d_id, WV, bV, WO):
        e_ln = F.layer_norm(W_e[d_id], (H,), ln_in_w, ln_in_b)
        v    = WV @ e_ln + bV
        return WO @ v + b_O / Nh

    def ll_rank(h, tid):
        logits = F.layer_norm(h, (H,), ln_f_w, ln_f_b) @ W_u.T
        return int((logits > logits[tid]).sum()), tok.decode([int(logits.argmax())])

    def single_tok(s):
        ids = tok(s)["input_ids"]
        return ids[0] if len(ids) == 1 else None

    # ── Main table: h8 vs h0 ─────────────────────────────────────────────
    test_d = list(range(1, 11)) + [96, 97, 98, 99]
    print(f"\n{'='*82}")
    print(f"  L{LAYER}h{HEAD} vs h{CTRL}  —  pure VO on digit embeddings  →  rank of successor")
    print(f"  (L{LAYER} input_layernorm applied; b_O/n_heads included; no h_prev)")
    print(f"{'='*82}")
    print(f"  {'d→succ':>9}  {'h8 rank':>8}  {'h8 top-1':>10}  {'h8 cos→W_u':>12}  ‖  {'h0 rank':>8}  {'h0 top-1':>10}")
    print(f"  {'-'*82}")

    for d in test_d:
        d_id = single_tok(str(d))
        s_id = single_tok(str(d + 1))
        if d_id is None or s_id is None:
            print(f"  {d}→{d+1}: multi-token, skip")
            continue
        c8 = vo(d_id, WV8, bV8, WO8)
        c0 = vo(d_id, WV0, bV0, WO0)
        r8, t8 = ll_rank(c8, s_id)
        r0, t0 = ll_rank(c0, s_id)
        cos8 = float(F.cosine_similarity(c8.unsqueeze(0), W_u[s_id].unsqueeze(0)))
        print(f"  {str(d):>4}→{str(d+1):<4}  {r8:>8}  {repr(t8):>10}  {cos8:>12.4f}  ‖  {r0:>8}  {repr(t0):>10}")

    # ── No-bias variant: isolate pure W_O @ W_V geometry ─────────────────
    print(f"\n  No-bias variant (W_O8 @ W_V8 @ ln_in(embed) only):")
    print(f"  {'d→succ':>9}  {'h8 rank':>8}  {'h8 top-1':>10}  {'h8 cos→W_u':>12}")
    print(f"  {'-'*50}")
    for d in [1, 5, 9, 99]:
        d_id = single_tok(str(d))
        s_id = single_tok(str(d + 1))
        if d_id is None or s_id is None:
            continue
        e_ln = F.layer_norm(W_e[d_id], (H,), ln_in_w, ln_in_b)
        c = WO8 @ (WV8 @ e_ln)   # no bias
        r, t = ll_rank(c, s_id)
        cos = float(F.cosine_similarity(c.unsqueeze(0), W_u[s_id].unsqueeze(0)))
        print(f"  {str(d):>4}→{str(d+1):<4}  {r:>8}  {repr(t):>10}  {cos:>12.4f}")

    # ── SVD of the VO composite matrix ───────────────────────────────────
    VO  = WO8 @ WV8   # [H, H], rank ≤ Hh=64
    print(f"\n  SVD of VO = W_O8 @ W_V8  ({H}×{H}, rank ≤ {Hh})")
    svs = torch.linalg.svdvals(VO)
    top_k = svs[:10].tolist()
    total_energy = float((svs**2).sum())
    print(f"  Top-10 σ: {[round(v, 3) for v in top_k]}")
    print(f"  Energy: σ₁²/Σ = {float(svs[0]**2)/total_energy:.1%}  "
          f"  σ₁₋₅²/Σ = {float((svs[:5]**2).sum())/total_energy:.1%}  "
          f"  σ₁₋{Hh}²/Σ = {float((svs[:Hh]**2).sum())/total_energy:.1%}")

    # ── Top singular directions ───────────────────────────────────────────
    U, _, Vh = torch.linalg.svd(VO, full_matrices=False)
    v1 = Vh[0]    # dominant input direction
    u1 = U[:, 0]  # dominant output direction

    print(f"\n  Top input direction v₁ — digit 1-10 ranked by |ln_in(embed(d)) · v₁|:")
    scores = []
    for d in range(1, 11):
        d_id = single_tok(str(d))
        if d_id is not None:
            e_ln = F.layer_norm(W_e[d_id], (H,), ln_in_w, ln_in_b)
            scores.append((float(abs(e_ln @ v1)), d))
    for sc, d in sorted(scores, reverse=True):
        print(f"    {d:>3}: {sc:.4f}")

    print(f"\n  Top output direction u₁ — tokens most aligned with u₁ in W_u:")
    u1_proj = (W_u @ u1).abs()
    for tid in u1_proj.topk(10).indices.tolist():
        print(f"    {repr(tok.decode([tid]))}: {float(u1_proj[tid]):.4f}")

    # ── Control: same analysis for h0 ────────────────────────────────────
    VO0 = WO0 @ WV0
    svs0 = torch.linalg.svdvals(VO0)
    print(f"\n  Control h0 SVD: top-5 σ = {[round(float(v),3) for v in svs0[:5]]}")
    print(f"  h0 energy: σ₁²/Σ = {float(svs0[0]**2)/(float((svs0**2).sum())):.1%}")


if __name__ == "__main__":
    main()
