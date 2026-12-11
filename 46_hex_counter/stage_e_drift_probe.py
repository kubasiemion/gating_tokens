#!/usr/bin/env python3
"""
stage_e_drift_probe.py — Exp 46: Probing two post-mastery mysteries

Mystery 1 (0x0f_carry, representation drift): delta_in_norm peaks at step32000
AFTER behavioral mastery at step16000. Where in the sequence is the drift
concentrated? Does the producing layer shift?

Mystery 2 (0x09_carry, oscillation): p_correct crashes at step8000 (0.79→0.46)
despite h6@L15 rank improving. Does h6 change what it attends to? Does the
producing layer migrate?

Three sub-experiments, all computed from one forward pass per checkpoint:

A. Per-position delta norm at probe_L input:
   ||final_h[probe_L][pos] - early_h[probe_L][pos]|| for every sequence position.
   Key question: are the K/V positions (pos0 and the last-element start) also
   drifting, or is the drift concentrated at pred_pos?

B. Attention pattern of carry heads at probe_L from pred_pos:
   How does h6@L15 (0x09) and mean(h0-h5)@L21 (0x0f) redistribute attention
   across checkpoints? Crash = attention to wrong positions?

C. Logit-lens rank profile across all layers:
   rank of target token at each layer's residual stream output, at pred_pos.
   Reveals whether the producing layer (min-rank layer) shifts at the crash /
   peak-drift steps.
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")
MODEL     = "pythia-410m"

PROBES = [
    dict(
        name        = "0x0f_carry",
        prefix      = "0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x",
        target      = "10",
        probe_L     = 21,
        carry_heads = list(range(6)),          # h0-h5
        steps       = ["step8000", "step16000", "step32000",
                        "step64000", "step100000", "step143000"],
    ),
    dict(
        name        = "0x09_carry",
        prefix      = "0x05, 0x06, 0x07, 0x08, 0x09, 0x0",
        target      = "a",
        probe_L     = 15,
        carry_heads = [6],                     # h6
        steps       = ["step6000", "step7000", "step8000",
                        "step16000", "step32000"],
    ),
]


@torch.no_grad()
def full_probe(model, id_t, target_id, probe_L, carry_heads, device):
    """
    Single forward pass: returns everything needed for sub-exps A, B, C.

    Returns:
        p_correct: float
        h_probe_L: [seq, hidden]  hidden state at probe_L input
        carry_attn: [seq]         mean attention of carry_heads at probe_L from pred_pos
        layer_ranks: {L: int}     logit-lens rank at each layer's output
    """
    pred_pos = id_t.shape[1] - 1
    n_layers = model.config.num_hidden_layers

    out = model(id_t, output_hidden_states=True, output_attentions=True)

    # p_correct
    logits = out.logits[0, pred_pos].float().cpu()
    p = float(F.softmax(logits, dim=-1)[target_id])

    # sub-exp A: hidden state at probe_L input (= hidden_states[probe_L])
    h_probe_L = out.hidden_states[probe_L][0].detach().float().cpu()  # [seq, hidden]

    # sub-exp B: attention at probe_L from pred_pos
    attn_L = out.attentions[probe_L][0].detach().float().cpu()  # [n_heads, seq, seq]
    carry_attn = attn_L[carry_heads, pred_pos, :].mean(dim=0)   # [seq]

    # sub-exp C: logit-lens rank profile (rank at each layer's output)
    W_U  = model.embed_out.weight.detach().float()
    ln_f = model.gpt_neox.final_layer_norm

    def rank_of(hidden):
        normed = ln_f(hidden.unsqueeze(0).unsqueeze(0))[0, 0]
        lgs = (W_U @ normed).float().cpu()
        return int((lgs > lgs[target_id]).sum().item()) + 1

    layer_ranks = {}
    for L in range(n_layers):
        h = out.hidden_states[L + 1][0, pred_pos].detach().float()
        layer_ranks[L] = rank_of(h)

    return p, h_probe_L, carry_attn, layer_ranks


def fmt_top(vals, tokens, n=4):
    top = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)[:n]
    return "  ".join(f"pos{i}={tokens[i]!r}({vals[i]:.3f})" for i in top)


def fmt_rank_profile(ranks, n_layers):
    """Compact rank profile: show minimum and nearby layers."""
    best_L = min(ranks, key=ranks.get)
    window = range(max(0, best_L - 2), min(n_layers, best_L + 4))
    parts = []
    for L in window:
        marker = "*" if L == best_L else " "
        parts.append(f"L{L}{marker}:{ranks[L]}")
    return "  ".join(parts)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    final_ckpt = CKPT_BASE / MODEL / "step143000"
    tok = AutoTokenizer.from_pretrained(str(final_ckpt))

    all_results = {}

    for probe in PROBES:
        name        = probe["name"]
        prefix      = probe["prefix"]
        target      = probe["target"]
        probe_L     = probe["probe_L"]
        carry_heads = probe["carry_heads"]
        steps       = probe["steps"]

        ids_p    = tok(prefix)["input_ids"]
        ids_full = tok(prefix + target)["input_ids"]
        target_id = ids_full[len(ids_p)]
        pred_pos  = len(ids_p) - 1
        id_t      = torch.tensor(ids_p).unsqueeze(0).to(device)
        seq_len   = len(ids_p)
        tokens    = [tok.decode([i]) for i in ids_p]
        n_layers  = 24  # pythia-410m

        assert tok(target)["input_ids"] == [target_id], \
            f"Token boundary mismatch for {target!r}"

        print(f"\n{'='*72}")
        print(f"  {name}  probe_L={probe_L}  pred_pos={pred_pos}  seq_len={seq_len}")
        print(f"  Tokens: {'|'.join(repr(t) for t in tokens)}")
        print(f"{'='*72}")

        # Load final model once for this prompt
        model_final = GPTNeoXForCausalLM.from_pretrained(
            str(final_ckpt), torch_dtype=torch.float32,
            attn_implementation="eager",
        ).eval().to(device)

        p_final, h_final, attn_final, ranks_final = full_probe(
            model_final, id_t, target_id, probe_L, carry_heads, device
        )
        print(f"\n  [step143000] p={p_final:.4f}")
        print(f"    Attn (final):  {fmt_top(attn_final.tolist(), tokens)}")
        print(f"    Ranks (final): {fmt_rank_profile(ranks_final, n_layers)}")

        all_results[name] = {}
        all_results[name]["step143000"] = {
            "p_correct": round(p_final, 4),
            "carry_attn": [round(x, 4) for x in attn_final.tolist()],
            "layer_ranks": {str(k): v for k, v in ranks_final.items()},
            "pos_delta_norms": [0.0] * seq_len,
        }

        print(f"\n  {'step':<12}  {'p':>6}  "
              f"{'Δ_pred':>8}  {'Δ_pos0':>8}  {'top_Δ_pos':>6}  "
              f"{'top_attn':>6}  {'prod_L':>6}")
        print(f"  {'-'*72}")

        for step in steps:
            if step == "step143000":
                continue
            ckpt = CKPT_BASE / MODEL / step
            model_early = GPTNeoXForCausalLM.from_pretrained(
                str(ckpt), torch_dtype=torch.float32,
                attn_implementation="eager",
            ).eval().to(device)

            p_e, h_early, attn_e, ranks_e = full_probe(
                model_early, id_t, target_id, probe_L, carry_heads, device
            )

            # Sub-exp A: per-position delta norms
            delta = h_final - h_early           # [seq, hidden]
            pos_norms = delta.norm(dim=-1).tolist()  # [seq]

            # Key scalar summaries
            d_pred = pos_norms[pred_pos]
            d_pos0 = pos_norms[0]
            top_drift_pos = max(range(seq_len), key=lambda i: pos_norms[i])

            # Sub-exp B: top attended position
            top_attn_pos = int(attn_e.argmax().item())

            # Sub-exp C: producing layer
            prod_L = min(ranks_e, key=ranks_e.get)

            all_results[name][step] = {
                "p_correct":       round(p_e, 4),
                "pos_delta_norms": [round(x, 3) for x in pos_norms],
                "carry_attn":      [round(x, 4) for x in attn_e.tolist()],
                "layer_ranks":     {str(k): v for k, v in ranks_e.items()},
            }

            print(f"  {step:<12}  {p_e:>6.4f}  "
                  f"{d_pred:>8.2f}  {d_pos0:>8.2f}  "
                  f"pos{top_drift_pos}:{tokens[top_drift_pos]!r:>4}  "
                  f"pos{top_attn_pos}:{tokens[top_attn_pos]!r:>4}  "
                  f"L{prod_L}:{ranks_e[prod_L]}")

            # Detailed attention and delta prints at key checkpoints
            key_steps = {"step7000", "step8000", "step9000",
                         "step16000", "step32000"}
            if step in key_steps:
                print(f"    Δ top4:   {fmt_top(pos_norms, tokens)}")
                print(f"    Attn:     {fmt_top(attn_e.tolist(), tokens)}")
                print(f"    Rnk prfl: {fmt_rank_profile(ranks_e, n_layers)}")

            del model_early
            torch.cuda.empty_cache()

        del model_final
        torch.cuda.empty_cache()

    out = Path(__file__).parent / "results" / "stage_e.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
