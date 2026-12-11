#!/usr/bin/env python3
"""
stage_a_sweep.py — Exp 46: Behavioral sweep of hex counting ability

For each model size × checkpoint, measure p_correct for three cloze prompts:
  0x0b_mid:   "0x07, 0x08, 0x09, 0x0a, 0x0" → target "b"  (mid-range)
  0x09_carry: "0x05, 0x06, 0x07, 0x08, 0x09, 0x0" → target "a"  (digit-to-letter)
  0x0f_carry: "0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x" → target "10" (word-level carry)

p_correct = softmax probability of the target token at the prediction position.
"""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

MODELS = ["pythia-70m", "pythia-160m", "pythia-410m", "pythia-1b"]

# per-model steps that actually have model weights
STEPS = {
    "pythia-70m":  ["step128", "step256", "step512", "step1000",
                    "step2000", "step4000", "step143000"],
    "pythia-160m": ["step1000", "step2000", "step4000", "step5000",
                    "step8000", "step16000", "step32000", "step143000"],
    "pythia-410m": ["step1000", "step2000", "step3000", "step4000",
                    "step5000", "step6000", "step7000", "step8000",
                    "step16000", "step32000", "step64000", "step100000",
                    "step143000"],
    "pythia-1b":   ["step143000"],
}

PROMPTS = [
    ("0x0b_mid",   "0x07, 0x08, 0x09, 0x0a, 0x0",          "b"),
    ("0x09_carry", "0x05, 0x06, 0x07, 0x08, 0x09, 0x0",     "a"),
    ("0x0f_carry", "0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x",      "10"),
]


@torch.no_grad()
def p_correct(model, tok, prefix, target_str, device):
    ids = tok(prefix)["input_ids"]
    target_ids = tok(target_str)["input_ids"]
    assert len(target_ids) == 1, f"target {repr(target_str)} tokenizes to {target_ids}"
    target_id = target_ids[0]
    id_t = torch.tensor(ids).unsqueeze(0).to(device)
    logits = model(id_t).logits[0, -1].float().cpu()
    p = float(F.log_softmax(logits, dim=-1)[target_id].exp())
    return round(p, 4)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_results = {}

    # verify tokenization assumptions once
    ref_ckpt = CKPT_BASE / "pythia-1b/step143000"
    tok = AutoTokenizer.from_pretrained(str(ref_ckpt))
    print("Tokenization check:")
    for pname, prefix, target in PROMPTS:
        ids = tok(target)["input_ids"]
        print(f"  {repr(target):6s} → {ids}  {'OK' if len(ids)==1 else 'MULTI-TOKEN!'}")
    del tok

    for model_name in MODELS:
        print(f"\n{'='*72}")
        print(f"  {model_name}")
        print(f"{'='*72}")
        hdr = f"  {'step':<12}" + "".join(f"  {p[0]:>14}" for p in PROMPTS)
        print(hdr)
        print(f"  {'-'*70}")

        all_results[model_name] = {}
        tok = AutoTokenizer.from_pretrained(str(CKPT_BASE / model_name / "step143000"))

        for step in STEPS[model_name]:
            ckpt = CKPT_BASE / model_name / step
            if not (ckpt / "model.safetensors").exists() and not (ckpt / "pytorch_model.bin").exists():
                print(f"  {step:<12}  (no weights)")
                continue

            model = GPTNeoXForCausalLM.from_pretrained(
                str(ckpt), torch_dtype=torch.float32,
            ).eval().to(device)

            row = {}
            for pname, prefix, target in PROMPTS:
                row[pname] = p_correct(model, tok, prefix, target, device)

            all_results[model_name][step] = row

            del model
            torch.cuda.empty_cache()

            vals = "".join(f"  {row[p[0]]:>14.4f}" for p in PROMPTS)
            print(f"  {step:<12}{vals}")

    out = Path(__file__).parent / "results" / "stage_a.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
