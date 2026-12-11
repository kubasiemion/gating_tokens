#!/usr/bin/env python3
"""
stage_b_emergence.py — Exp 47: Checkpoint emergence of stride-2 counting

Three probes, two models:
  A) hint_dec_easy @ 410m  — when does decimal stride-2 emerge? Grokking dynamics?
  B) bare_hex_mid  @ 1b    — when does hex stride-2 (non-carry) emerge?
  C) hint_hex_trap @ 1b    — when does p_wrong (stride-1 reflex) > p_correct?
                             Traces the DOMINANCE of the carry circuit over the hint.

Checkpoints: step1000..step8000 (every 1k), step16000, step32000, step64000,
             step100000, step143000.
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

STEPS = [
    "step1000", "step2000", "step3000", "step4000", "step5000",
    "step6000", "step7000", "step8000", "step16000", "step32000",
    "step64000", "step100000", "step143000",
]

PROBES = [
    dict(
        name        = "hint_dec_easy",
        model       = "pythia-410m",
        prefix      = "+2: 2, 4, 6, 8, 10,",
        target      = " 12",
        wrong       = None,
    ),
    dict(
        name        = "bare_hex_mid",
        model       = "pythia-410m",
        prefix      = "0x02, 0x04, 0x06, 0x08, 0x0a, 0x0",
        target      = "c",
        wrong       = None,
    ),
    dict(
        name        = "hint_hex_trap",
        model       = "pythia-410m",
        prefix      = "+2: 0x0b, 0x0d, 0x0f, 0x",
        target      = "11",
        wrong       = "10",   # stride-1 reflex: 0x0f + 1 = 0x10
    ),
]


@torch.no_grad()
def probe_step(model, id_t, target_id, wrong_id, pred_pos, tok):
    logits = model(id_t).logits[0, pred_pos].float().cpu()
    probs  = F.softmax(logits, dim=-1)
    p      = float(probs[target_id])
    pw     = float(probs[wrong_id]) if wrong_id is not None else None
    topk   = probs.topk(3)
    top3   = [(tok.decode([i]), round(float(v), 4))
              for i, v in zip(topk.indices.tolist(), topk.values.tolist())]
    return p, pw, top3


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_results = {}

    # Group probes by model to load each model once per checkpoint pass
    from collections import defaultdict
    model_to_probes = defaultdict(list)
    for p in PROBES:
        model_to_probes[p["model"]].append(p)

    for model_name, probes in model_to_probes.items():
        print(f"\n{'='*72}")
        print(f"  {model_name}")
        print(f"{'='*72}")

        ref_ckpt = CKPT_BASE / model_name / "step143000"
        tok = AutoTokenizer.from_pretrained(str(ref_ckpt))

        # Pre-compute token IDs for all probes using this model's tokenizer
        probe_meta = []
        for probe in probes:
            ids_p    = tok(probe["prefix"])["input_ids"]
            ids_full = tok(probe["prefix"] + probe["target"])["input_ids"]
            target_id = ids_full[len(ids_p)]
            pred_pos  = len(ids_p) - 1
            id_t      = torch.tensor(ids_p).unsqueeze(0).to(device)

            assert tok(probe["target"])["input_ids"] == [target_id], \
                f"Boundary mismatch for {probe['target']!r}"

            wrong_id = None
            if probe["wrong"]:
                ids_w  = tok(probe["prefix"] + probe["wrong"])["input_ids"]
                wrong_id = ids_w[len(ids_p)]

            probe_meta.append(dict(
                name=probe["name"], id_t=id_t,
                target_id=target_id, wrong_id=wrong_id, pred_pos=pred_pos,
            ))
            all_results[probe["name"]] = {}

        # Print header for each probe
        headers = "  ".join(f"{m['name']:<22}" for m in probe_meta)
        print(f"\n  {'step':<12}  {headers}")
        print(f"  {'-'*72}")

        for step in STEPS:
            ckpt = CKPT_BASE / model_name / step
            if not ckpt.exists():
                continue
            model = GPTNeoXForCausalLM.from_pretrained(
                str(ckpt), torch_dtype=torch.float32,
            ).eval().to(device)

            row_parts = []
            for m in probe_meta:
                p, pw, top3 = probe_step(
                    model, m["id_t"], m["target_id"], m["wrong_id"],
                    m["pred_pos"], tok
                )
                all_results[m["name"]][step] = {
                    "p_correct": round(p, 4),
                    "p_wrong":   round(pw, 4) if pw is not None else None,
                    "top3":      top3,
                }
                flag = " ✓" if p > 0.7 else (" ✗" if p < 0.05 else "")
                if pw is not None:
                    row_parts.append(f"p={p:.3f}{flag} pw={pw:.3f}")
                else:
                    row_parts.append(f"p={p:.3f}{flag}")

            print(f"  {step:<12}  {'  '.join(row_parts)}")
            del model
            torch.cuda.empty_cache()

    out = Path(__file__).parent / "results" / "stage_b.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
