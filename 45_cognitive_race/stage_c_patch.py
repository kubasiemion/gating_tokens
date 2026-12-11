#!/usr/bin/env python3
"""
stage_c_patch.py — Exp 45: Subcircuit activation patching

For each 410m checkpoint, measure p_correct under four conditions:
  baseline:   natural early model, no patching
  patch_A:    inject final-model h8 @ L10  (subcircuit A: PT-reader / inc head)
  patch_BC:   inject final-model h0-h3 @ L16 + h9 @ L18  (subcircuits B+C)
  patch_ABC:  both A and BC

Tests whether subcircuit A (the increment head's contribution at L10) is the
bottleneck for dec_mid at early checkpoints, or whether the deeper arithmetic
heads B+C are the constraint regardless.

From exp 44 Stage B (410m, float32):
  - h8  @ L10: inc head, rank=1 for inc, rank=769 for dec_mid
  - h0-h3 @ L16: 4-way tie rank=3 for dec_mid
  - h9  @ L18: self-attending readout, rank=7 for dec_mid

Patching: for head h at layer L, add delta to the residual stream at pred_pos:
  delta_h = W_O_final[:, h*Hh:(h+1)*Hh] @ ctx_h_final
          - W_O_early[:, h*Hh:(h+1)*Hh] @ ctx_h_early
Each model uses its own W_O — no parameter mixing.
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

# 410m subcircuit heads (exp 44 Stage B)
PROBE_L_A   = 10
H_A         = [8]

PROBE_L_BC1 = 16
H_BC1       = [0, 1, 2, 3]

PROBE_L_BC2 = 18
H_BC2       = [9]

PROBE_LAYERS    = [PROBE_L_A, PROBE_L_BC1, PROBE_L_BC2]
HEADS_BY_LAYER  = {PROBE_L_A: H_A, PROBE_L_BC1: H_BC1, PROBE_L_BC2: H_BC2}

CONDITIONS = {
    "baseline":  {},
    "patch_A":   {PROBE_L_A:   H_A},
    "patch_BC":  {PROBE_L_BC1: H_BC1, PROBE_L_BC2: H_BC2},
    "patch_ABC": {PROBE_L_A:   H_A, PROBE_L_BC1: H_BC1, PROBE_L_BC2: H_BC2},
}

STEPS = ["step1000", "step4000", "step8000", "step16000",
         "step32000", "step64000", "step143000"]

PROMPTS = [
    ("nl_dec_mid",
     "State is 27. Decrementing to 26. State is 26. Decrementing to 25. "
     "State is 25. Decrementing to",
     " 24"),
    ("nl_inc_baseline",
     "State is 4. Incrementing to 5. State is 5. Incrementing to 6. "
     "State is 6. Incrementing to",
     " 7"),
]


def cache_final_ctx(model_final, id_t, pred_pos, probe_layers):
    """Run final model; return {layer: full_ctx_at_pred_pos} (CPU, float32)."""
    cache = {}
    handles = []

    def make_h(L):
        def h(module, inp, out):
            cache[L] = inp[0][0, pred_pos].detach().float().cpu()
        return h

    for L in probe_layers:
        handles.append(
            model_final.gpt_neox.layers[L].attention.dense
            .register_forward_hook(make_h(L))
        )
    with torch.no_grad():
        model_final(id_t)
    for hnd in handles:
        hnd.remove()
    return cache


def preload_W_O_final(model_final, heads_by_layer, Hh):
    """Pre-extract final W_O slices: {layer: {head: W_O_h tensor}} (CPU, float32)."""
    W = {}
    for L, heads in heads_by_layer.items():
        W_O = model_final.gpt_neox.layers[L].attention.dense.weight.detach().float().cpu()
        W[L] = {h: W_O[:, h*Hh:(h+1)*Hh] for h in heads}
    return W


def make_patch_hook(heads, ctx_final_L, W_O_final_L, pred_pos, Hh):
    """
    Returns a forward hook for attention.dense that adds the per-head delta
    (final - early contribution) to the output at pred_pos.
    """
    def hook(module, inp, out):
        device = out.device
        ctx_early = inp[0][0, pred_pos].float()          # [n_heads*Hh], on device
        delta = torch.zeros(out.shape[-1], device=device)

        for h in heads:
            ctx_h_e = ctx_early[h*Hh:(h+1)*Hh]
            ctx_h_f = ctx_final_L[h*Hh:(h+1)*Hh].to(device)
            W_h_e   = module.weight[:, h*Hh:(h+1)*Hh].float()   # early W_O_h
            W_h_f   = W_O_final_L[h].to(device)                  # final W_O_h
            delta  += W_h_f @ ctx_h_f - W_h_e @ ctx_h_e

        out_new = out.float().clone()
        out_new[0, pred_pos] += delta
        return out_new

    return hook


@torch.no_grad()
def run_conditions(model_early, id_t, pred_pos, target_id,
                   ctx_final, W_O_final, Hh, conditions):
    """Run one forward pass per condition; return {cond_name: p_correct}."""
    results = {}
    for cond_name, patches in conditions.items():
        handles = []
        for L, heads in patches.items():
            handles.append(
                model_early.gpt_neox.layers[L].attention.dense
                .register_forward_hook(
                    make_patch_hook(heads, ctx_final[L], W_O_final[L], pred_pos, Hh)
                )
            )
        logits = model_early(id_t).logits[0, pred_pos].float().cpu()
        for hnd in handles:
            hnd.remove()
        p = float(F.log_softmax(logits, dim=-1)[target_id].exp())
        results[cond_name] = round(p, 4)
    return results


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    final_ckpt = CKPT_BASE / "pythia-410m/step143000"

    print("Loading final model (step143000) …")
    tok = AutoTokenizer.from_pretrained(str(final_ckpt))
    model_final = GPTNeoXForCausalLM.from_pretrained(
        str(final_ckpt), torch_dtype=torch.float32,
    ).eval().to(device)

    n_heads = model_final.config.num_attention_heads
    Hh      = model_final.config.hidden_size // n_heads

    W_O_final = preload_W_O_final(model_final, HEADS_BY_LAYER, Hh)

    all_results = {}

    for pname, prefix, expected in PROMPTS:
        print(f"\n{'='*72}")
        print(f"  {pname}")
        print(f"{'='*72}")
        print(f"  {'step':<12}  {'baseline':>10}  {'patch_A':>10}  "
              f"{'patch_BC':>10}  {'patch_ABC':>11}  "
              f"{'A_benefit':>11}  {'BC_benefit':>11}")
        print(f"  {'-'*80}")

        ids_p     = tok(prefix)["input_ids"]
        ids_f     = tok(prefix + expected)["input_ids"]
        target_id = ids_f[len(ids_p)]
        pred_pos  = len(ids_p) - 1
        id_t      = torch.tensor(ids_p).unsqueeze(0).to(device)

        ctx_final = cache_final_ctx(model_final, id_t, pred_pos, PROBE_LAYERS)

        all_results[pname] = {}

        for step in STEPS:
            ckpt = CKPT_BASE / "pythia-410m" / step
            if not ckpt.exists():
                print(f"  {step:<12}  (missing)")
                continue

            model_early = GPTNeoXForCausalLM.from_pretrained(
                str(ckpt), torch_dtype=torch.float32,
            ).eval().to(device)

            res = run_conditions(
                model_early, id_t, pred_pos, target_id,
                ctx_final, W_O_final, Hh, CONDITIONS,
            )
            all_results[pname][step] = res

            del model_early
            torch.cuda.empty_cache()

            b    = res["baseline"]
            pA   = res["patch_A"]
            pBC  = res["patch_BC"]
            pABC = res["patch_ABC"]
            A_b  = pA  - b
            BC_b = pABC - pA
            print(f"  {step:<12}  {b:>10.4f}  {pA:>10.4f}  "
                  f"{pBC:>10.4f}  {pABC:>11.4f}  "
                  f"{A_b:>+11.4f}  {BC_b:>+11.4f}")

    out_path = Path(__file__).parent / "results" / "stage_c.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
