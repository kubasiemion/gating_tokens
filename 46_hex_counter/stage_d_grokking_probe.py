#!/usr/bin/env python3
"""
stage_d_grokking_probe.py — Exp 46: Hidden-progress measure for hex carry

Nanda et al.: the Fourier circuit is present during the grokking plateau —
the jump occurs when memorization noise is cleaned up, not when the
generalizing circuit forms.

Analogous prediction from Stage C: L21's carry circuit is functional from
step3000; the plateau is caused by immature upstream routing (L1–L20).

Test: inject the IMPROVEMENT in the upstream residual stream at pred_pos into
each early checkpoint model. Specifically, compute:

  delta_in  = final_h[probe_L][pred_pos]   - early_h[probe_L][pred_pos]
  delta_out = final_h[probe_L+1][pred_pos] - early_h[probe_L+1][pred_pos]

and add these deltas to the early model's residual stream at pred_pos.
Only pred_pos is patched — positions that probe_L attends to (e.g. pos0,
pos25) are left in the early model's coordinate frame, so the K/V content
L21 reads from is unmodified.

Three conditions per checkpoint:
  baseline:         natural early model
  patch_upstream:   add delta_in  before probe_L  (improves probe_L's query)
  patch_bypass:     add delta_out after  probe_L  (bypasses probe_L's computation)

Decision matrix:
  patch_upstream recovers:  probe_L was functional given correct query signal;
                            upstream was the bottleneck
  patch_bypass recovers:    downstream (probe_L+1 onward) was functional;
                            probe_L itself (or its K/V context) was the bottleneck
  both recover:             probe_L functional + downstream functional;
                            upstream query was sole bottleneck
  neither recovers:         pred_pos-only delta insufficient; may need full-seq
                            patching, or there are multiple simultaneous bottlenecks

Secondary: same on 0x09_carry @ L15 (different layer, cross-check).
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE  = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")
MODEL_NAME = "pythia-410m"

PROBE_L_CARRY = 21
PROBE_L_09    = 15

STEPS = [
    "step1000", "step2000", "step3000", "step4000", "step5000",
    "step6000", "step7000", "step8000", "step16000", "step32000",
    "step64000", "step100000", "step143000",
]

PROMPTS = [
    ("0x0f_carry", "0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x", "10", PROBE_L_CARRY),
    ("0x09_carry", "0x05, 0x06, 0x07, 0x08, 0x09, 0x0",  "a", PROBE_L_09),
]


# ── Helpers ────────────────────────────────────────────────────────────────

@torch.no_grad()
def get_hidden_states(model, id_t):
    """hidden_states[L] = residual stream entering layer L (= output of L-1)."""
    out = model(id_t, output_hidden_states=True)
    return [h.detach().float().cpu() for h in out.hidden_states]


@torch.no_grad()
def p_correct_with_delta(model, id_t, pred_pos, target_id,
                         probe_L, delta, hook_kind, device):
    """
    Run model with an additive delta at pred_pos.

    hook_kind = "pre":  add delta to residual stream BEFORE probe_L (query boost)
    hook_kind = "post": add delta to residual stream AFTER  probe_L (bypass)
    hook_kind = None:   baseline, no delta
    """
    handles = []

    if hook_kind == "pre":
        def pre_hook(module, inp):
            h = inp[0].clone()
            h[0, pred_pos] = h[0, pred_pos] + delta.to(h.device)
            return (h,) + inp[1:]
        handles.append(
            model.gpt_neox.layers[probe_L]
            .register_forward_pre_hook(pre_hook)
        )

    elif hook_kind == "post":
        def post_hook(module, inp, out):
            # out is a raw tensor [batch, seq, hidden], not a tuple
            h = out.clone()
            h[0, pred_pos] = h[0, pred_pos] + delta.to(h.device)
            return h
        handles.append(
            model.gpt_neox.layers[probe_L]
            .register_forward_hook(post_hook)
        )

    logits = model(id_t).logits[0, pred_pos].float().cpu()
    for h in handles:
        h.remove()

    return float(F.log_softmax(logits, dim=-1)[target_id].exp())


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    final_ckpt = CKPT_BASE / MODEL_NAME / "step143000"

    tok = AutoTokenizer.from_pretrained(str(final_ckpt))
    model_final = GPTNeoXForCausalLM.from_pretrained(
        str(final_ckpt), torch_dtype=torch.float32,
    ).eval().to(device)

    all_results = {}

    for pname, prefix, target, probe_L in PROMPTS:
        print(f"\n{'='*72}")
        print(f"  {pname}  [probe_L={probe_L}]")
        print(f"{'='*72}")

        ids_p     = tok(prefix)["input_ids"]
        ids_full  = tok(prefix + target)["input_ids"]
        target_id = ids_full[len(ids_p)]
        pred_pos  = len(ids_p) - 1
        id_t      = torch.tensor(ids_p).unsqueeze(0).to(device)

        # sanity check: target token identity
        assert tok(target)["input_ids"] == [target_id], \
            f"Boundary tokenization mismatch for {repr(target)}"

        hs_final = get_hidden_states(model_final, id_t)
        final_h_in  = hs_final[probe_L    ][0, pred_pos]   # [hidden]
        final_h_out = hs_final[probe_L + 1][0, pred_pos]   # [hidden]

        print(f"  {'step':<12}  {'baseline':>10}  {'patch_up':>10}  "
              f"{'patch_bypass':>14}  {'up_gain':>9}  {'bp_gain':>9}")
        print(f"  {'-'*75}")

        all_results[pname] = {}

        for step in STEPS:
            ckpt = CKPT_BASE / MODEL_NAME / step
            model_early = GPTNeoXForCausalLM.from_pretrained(
                str(ckpt), torch_dtype=torch.float32,
            ).eval().to(device)

            # baseline run — also captures early hidden states for delta
            hs_early = get_hidden_states(model_early, id_t)
            early_h_in  = hs_early[probe_L    ][0, pred_pos]
            early_h_out = hs_early[probe_L + 1][0, pred_pos]

            delta_in  = final_h_in  - early_h_in    # [hidden]
            delta_out = final_h_out - early_h_out   # [hidden]

            b  = p_correct_with_delta(model_early, id_t, pred_pos, target_id,
                                      probe_L, None,      None,    device)
            pu = p_correct_with_delta(model_early, id_t, pred_pos, target_id,
                                      probe_L, delta_in,  "pre",   device)
            pb = p_correct_with_delta(model_early, id_t, pred_pos, target_id,
                                      probe_L, delta_out, "post",  device)

            all_results[pname][step] = {
                "baseline":       round(b,  4),
                "patch_upstream": round(pu, 4),
                "patch_bypass":   round(pb, 4),
                "delta_in_norm":  round(float(delta_in.norm()),  4),
                "delta_out_norm": round(float(delta_out.norm()), 4),
            }

            del model_early
            torch.cuda.empty_cache()

            print(f"  {step:<12}  {b:>10.4f}  {pu:>10.4f}  "
                  f"{pb:>14.4f}  {pu-b:>+9.4f}  {pb-b:>+9.4f}")

    out = Path(__file__).parent / "results" / "stage_d.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
