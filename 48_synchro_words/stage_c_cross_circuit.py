#!/usr/bin/env python3
"""
stage_c_cross_circuit.py — Exp 48: Cross-circuit robustness sweep

Pre-registered prediction (Opus round 2): neutral-text robustness should track
producing-layer self-sufficiency for every localized circuit, not just hex carry.

Three circuits, all on pythia-410m:

  hex_carry    producing L21, grokking step16000, robustness jump known: step32000
  dec_stride2  producing L11, grokking step32000, robustness jump predicted: ~step32k–64k
  dec_decrement producing L16–18, grokking step16000, robustness jump predicted: ~step16k–32k

For each circuit, pairs (P1, P2) with different constraints; anchor reinstates
the prediction context after growing neutral interruption.

  hex_carry:    P1='0x0b..0x0f'   P2='0x0b..0x0e'   anchor=', 0x'
  dec_stride2:  P1='+2: 2,4,6,8,10' P2='+1: 2,3,4,5,6' anchor=','
  dec_decrement: P1='27,26,25,24,23' P2='4,5,6,7,8'     anchor=','

Key metric: P1_top at L=4 — is the expected token retained after 4 neutral tokens?
Robustness jump = first checkpoint where P1_top@L4 == expected.
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")
MODEL     = "pythia-410m"

NEUTRAL_TEXT = (
    "the old house stood at the end of the road and no one had lived "
    "there for many years the windows were dark"
)

PROBES = [
    dict(
        name     = "hex_carry",
        p1       = "0x0b, 0x0c, 0x0d, 0x0e, 0x0f",
        p2       = "0x0b, 0x0c, 0x0d, 0x0e, 0x0e",
        anchor   = ", 0x",
        expected = "10",
        prod_L   = 21,
        grok_step= "step16000",
    ),
    dict(
        name     = "dec_stride2",
        p1       = "+2: 2, 4, 6, 8, 10",
        p2       = "+1: 2, 3, 4, 5, 6",
        anchor   = ",",
        expected = " 12",
        prod_L   = 11,
        grok_step= "step32000",
    ),
    dict(
        name     = "dec_decrement",
        p1       = "27, 26, 25, 24, 23",
        p2       = "4, 5, 6, 7, 8",
        anchor   = ",",
        expected = " 22",
        prod_L   = "L16-18",
        grok_step= "step16000",
    ),
]

STEPS = [
    "step4000", "step8000", "step16000", "step32000",
    "step64000", "step100000", "step143000",
]

L_VALUES = [0, 4, 8]


def sym_kl(lg1, lg2):
    lp1 = F.log_softmax(lg1.float(), dim=-1)
    lp2 = F.log_softmax(lg2.float(), dim=-1)
    p1, p2 = lp1.exp(), lp2.exp()
    return float(((p1 * (lp1 - lp2)) + (p2 * (lp2 - lp1))).sum() / 2)


@torch.no_grad()
def fwd(model, ids, device):
    id_t = torch.tensor(ids).unsqueeze(0).to(device)
    return model(id_t).logits[0, -1].float().cpu()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ref_ckpt = CKPT_BASE / MODEL / "step143000"
    tok = AutoTokenizer.from_pretrained(str(ref_ckpt))

    neutral_ids = tok(NEUTRAL_TEXT)["input_ids"]

    # Pre-tokenize probes
    probe_meta = []
    for probe in PROBES:
        p1_ids  = tok(probe["p1"])["input_ids"]
        p2_ids  = tok(probe["p2"])["input_ids"]
        anc_ids = tok(probe["anchor"])["input_ids"]
        exp_id  = tok(probe["p1"] + probe["anchor"] + probe["expected"])["input_ids"][
                      len(p1_ids) + len(anc_ids)]
        assert tok(probe["expected"])["input_ids"] == [exp_id], \
            f"Boundary mismatch: {probe['expected']}"
        probe_meta.append(dict(**probe, p1_ids=p1_ids, p2_ids=p2_ids,
                               anc_ids=anc_ids, exp_id=exp_id))

    all_results = {p["name"]: {} for p in probe_meta}

    # Header
    col_w = 28
    print(f"\n{'step':<12}  " +
          "  ".join(f"{p['name']:<{col_w}}" for p in probe_meta))
    print(f"{'':12}  " +
          "  ".join(f"{'KL0':>6} {'KL4':>6} {'top@4':>6}" for _ in probe_meta))
    print("-" * (12 + len(probe_meta) * (col_w + 2)))

    for step in STEPS:
        ckpt = CKPT_BASE / MODEL / step
        if not ckpt.exists():
            continue

        model = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt), torch_dtype=torch.float32,
        ).eval().to(device)

        row_parts = []

        for pm in probe_meta:
            step_results = {}

            for L in L_VALUES:
                c = neutral_ids[:L]
                ids1 = pm["p1_ids"] + c + pm["anc_ids"]
                ids2 = pm["p2_ids"] + c + pm["anc_ids"]

                lg1 = fwd(model, ids1, device)
                lg2 = fwd(model, ids2, device)

                kl   = sym_kl(lg1, lg2)
                top1 = tok.decode([lg1.argmax().item()])
                p_exp = float(F.softmax(lg1, dim=-1)[pm["exp_id"]])

                step_results[L] = {
                    "sym_kl": round(kl, 4),
                    "top1_P1": top1,
                    "p_expected": round(p_exp, 4),
                }

            all_results[pm["name"]][step] = step_results

            kl0   = step_results[0]["sym_kl"]
            kl4   = step_results[4]["sym_kl"]
            top4  = step_results[4]["top1_P1"]
            flag  = "✓" if top4 == pm["expected"] else "✗"
            row_parts.append(f"{kl0:>6.3f} {kl4:>6.3f} {repr(top4):>5}{flag}")

        print(f"{step:<12}  " + "  ".join(
            f"{r:<{col_w}}" for r in row_parts))

        del model
        torch.cuda.empty_cache()

    # Summary: robustness jump per circuit
    print("\n=== Robustness jump (first step where P1_top@L4 == expected) ===")
    for pm in probe_meta:
        jump = None
        for step in STEPS:
            if step not in all_results[pm["name"]]:
                continue
            if all_results[pm["name"]][step][4]["top1_P1"] == pm["expected"]:
                jump = step
                break
        print(f"  {pm['name']:<20}  grok={pm['grok_step']:<12}  "
              f"prod_L={str(pm['prod_L']):<6}  robustness_jump={jump or 'none'}")

    out = Path(__file__).parent / "results" / "stage_c.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
