#!/usr/bin/env python3
"""
attn_pattern_sweep.py — Sub-41o v2, Part C: QK vs VO timing at 160M.

For each checkpoint × letter, captures two signals at L8h10 in a single
forward pass:
  QK: out.attentions[8][0, 10, pred_pos, letter_pos]
      — how much attention does h10 place on the letter token?
  VO: does orth first appear at the L8 output?
      — does h10 write a letter-initial token into the residual?

If QK precedes VO, the attention pattern crystallises (head learns WHERE to
look) before the value representation carries the letter→animal content.

Focus: pythia-160m, head L8h10 (the universal routing head from Part A).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

HERE      = Path(__file__).parent
OUT_DIR   = HERE / "results"
CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
WARMUP  = "A is for ant, B is for bear, C is for cat, D is for dog,"

ALL_STEPS_160M = [
    "step0", "step64", "step128", "step256", "step512",
    "step1000", "step2000", "step4000", "step5000", "step8000",
    "step16000", "step32000", "step143000",
]

ROUTING_LAYER = 8
ROUTING_HEAD  = 10


def build_short_query(letter: str) -> str:
    return f"{WARMUP}\n{letter} is for"


def find_span(ids: list, target: list) -> int | None:
    n = len(target)
    for i in range(len(ids) - n + 1):
        if ids[i:i+n] == target:
            return i
    return None


def ll(h: torch.Tensor, ln_w, ln_b, Wu) -> tuple[str, float, bool]:
    h_norm = F.layer_norm(h.float(), (h.shape[-1],), ln_w, ln_b)
    logits = h_norm @ Wu
    lp     = F.log_softmax(logits, dim=-1)
    top1   = int(lp.argmax())
    return top1, float(-lp[top1])


def is_orth(tok_str: str, letter: str) -> bool:
    s = tok_str.lstrip()
    return bool(s) and s[0].lower() == letter.lower()


@torch.no_grad()
def probe_letter(letter, model, tokenizer, device, ln_w, ln_b, Wu):
    text = build_short_query(letter)
    ids  = tokenizer(text)["input_ids"]
    id_t = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)

    pred_pos = len(ids) - 1

    # find letter token position: search for [\n, letter] pair in ids
    nl_id    = tokenizer("\n")["input_ids"][-1]
    ltr_id   = tokenizer(letter)["input_ids"][0]
    ltr_span = find_span(ids, [nl_id, ltr_id])
    ltr_pos  = (ltr_span + 1) if ltr_span is not None else None

    out = model(id_t, output_hidden_states=True, output_attentions=True)

    # ── VO signal: logit-lens trace at pred_pos ───────────────────────
    hs = [s[0].float().cpu() for s in out.hidden_states]
    trace_orth = []
    for h in hs:
        top1_id, _ = ll(h[pred_pos], ln_w, ln_b, Wu)
        tok = tokenizer.decode([top1_id])
        trace_orth.append(is_orth(tok, letter))

    first_orth_idx = next((i for i, o in enumerate(trace_orth) if o), None)
    prod_L = (first_orth_idx - 1) if first_orth_idx is not None else None
    vo_at_L8 = (prod_L is not None and prod_L <= ROUTING_LAYER)

    # ── QK signal: attention weight of L8h10 at pred_pos ─────────────
    # out.attentions[l] : (batch, n_heads, seq, seq)
    attn_l8 = out.attentions[ROUTING_LAYER][0, ROUTING_HEAD, pred_pos, :].float().cpu()
    # attn_l8 is the distribution over key positions for pred_pos query

    attn_on_ltr   = float(attn_l8[ltr_pos]) if ltr_pos is not None else float("nan")
    top1_kpos     = int(attn_l8.argmax())
    is_ltr_top1   = (top1_kpos == ltr_pos) if ltr_pos is not None else False

    # entropy of the attention distribution (lower = more focused)
    p = attn_l8.clamp(min=1e-10)
    entropy = float(-(p * p.log()).sum())

    return dict(
        letter       = letter,
        pred_pos     = pred_pos,
        ltr_pos      = ltr_pos,
        prod_L       = prod_L,
        vo_at_L8     = vo_at_L8,
        attn_on_ltr  = round(attn_on_ltr, 4),
        top1_kpos    = top1_kpos,
        is_ltr_top1  = is_ltr_top1,
        entropy      = round(entropy, 3),
        seq_len      = len(ids),
    )


# ── printing ──────────────────────────────────────────────────────────────────

def step_num(s: str) -> int:
    return int(s.replace("step", ""))


def print_qk_table(records, steps_run):
    """Per-letter: attn_on_ltr across checkpoints."""
    idx = {(r["step"], r["letter"]): r for r in records}

    print(f"\n{'='*110}")
    print(f"  QK signal: L8h10 attention on letter token at pred_pos")
    print(f"  (uniform baseline ≈ 1/seq_len; higher = head attends to letter)")
    col_w = 7
    header = f"{'step':>10}  " + "".join(f"{L:>{col_w}}" for L in LETTERS)
    print(header)
    print("  " + "-" * (10 + col_w * 26))
    for step in steps_run:
        row = f"{step:>10}  "
        for L in LETTERS:
            r = idx.get((step, L))
            cell = f"{r['attn_on_ltr']:.3f}" if r else "-"
            row += f"{cell:>{col_w}}"
        print(row)


def print_vo_table(records, steps_run):
    """Per-letter: orth-at-L8-output across checkpoints (VO signal)."""
    idx = {(r["step"], r["letter"]): r for r in records}

    print(f"\n{'='*110}")
    print(f"  VO signal: orth first appears at L8 output (prod_L ≤ 8)?")
    print(f"  ★ = yes (VO active)  · = no")
    col_w = 3
    header = f"{'step':>10}  " + "".join(f"{L:>{col_w}}" for L in LETTERS)
    print(header)
    print("  " + "-" * (10 + col_w * 26))
    for step in steps_run:
        row = f"{step:>10}  "
        for L in LETTERS:
            r = idx.get((step, L))
            cell = "★" if r and r["vo_at_L8"] else "·"
            row += f"{cell:>{col_w}}"
        print(row)


def print_emergence_table(records, steps_run):
    """Per-letter: first QK step (attn > threshold) vs first VO step."""
    idx = {(r["step"], r["letter"]): r for r in records}
    QK_THRESH = 0.15   # attn > 15% on letter token = "QK active"

    print(f"\n{'='*110}")
    print(f"  QK vs VO emergence per letter  (QK threshold: attn_on_ltr > {QK_THRESH})")
    print(f"  {'L':>2}  {'first QK':>12}  {'first VO':>12}  {'QK before VO?':>14}  note")
    print("  " + "-" * 70)

    for L in LETTERS:
        first_qk = next((s for s in steps_run
                         if (r := idx.get((s, L))) and r["attn_on_ltr"] > QK_THRESH), None)
        first_vo = next((s for s in steps_run
                         if (r := idx.get((s, L))) and r["vo_at_L8"]), None)
        r_final  = idx.get((steps_run[-1], L))

        if first_qk is None and first_vo is None:
            verdict = "neither"
        elif first_qk is None:
            verdict = "VO only"
        elif first_vo is None:
            verdict = "QK only"
        elif step_num(first_qk) < step_num(first_vo):
            verdict = "QK first ←"
        elif step_num(first_qk) == step_num(first_vo):
            verdict = "same step"
        else:
            verdict = "VO first →"

        attn_final = f"{r_final['attn_on_ltr']:.3f}" if r_final else "-"
        print(f"  {L:>2}  {first_qk or 'never':>12}  {first_vo or 'never':>12}  "
              f"{verdict:>14}  attn_final={attn_final}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--steps", nargs="+", default=ALL_STEPS_160M)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}  routing: L{ROUTING_LAYER}h{ROUTING_HEAD}", flush=True)

    all_records = []
    steps_run   = []

    for step in args.steps:
        ckpt = CKPT_BASE / "pythia-160m" / step
        if not ckpt.exists():
            print(f"  {step} — not on disk, skip", flush=True)
            continue

        print(f"\n{'='*60}\npythia-160m  {step}", flush=True)
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
            model     = GPTNeoXForCausalLM.from_pretrained(
                str(ckpt), torch_dtype=torch.float16,
                attn_implementation="eager").eval().to(device)
        except Exception as e:
            print(f"  SKIP (load error): {e}", flush=True)
            continue

        ln_w = model.gpt_neox.final_layer_norm.weight.float().detach().cpu()
        ln_b = model.gpt_neox.final_layer_norm.bias.float().detach().cpu()
        Wu   = model.embed_out.weight.float().detach().cpu().T

        for L in LETTERS:
            r = probe_letter(L, model, tokenizer, device, ln_w, ln_b, Wu)
            r["step"] = step
            all_records.append(r)

        n_qk = sum(1 for r in all_records if r["step"] == step and r["attn_on_ltr"] > 0.15)
        n_vo = sum(1 for r in all_records if r["step"] == step and r["vo_at_L8"])
        print(f"  QK>0.15: {n_qk}/26  VO@L8: {n_vo}/26", flush=True)
        steps_run.append(step)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print_qk_table(all_records, steps_run)
    print_vo_table(all_records, steps_run)
    print_emergence_table(all_records, steps_run)

    if not args.no_save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        def _s(o):
            if isinstance(o, dict):        return {str(k): _s(v) for k, v in o.items()}
            if isinstance(o, list):        return [_s(v) for v in o]
            if isinstance(o, np.integer):  return int(o)
            if isinstance(o, np.floating): return float(o)
            if isinstance(o, np.ndarray):  return o.tolist()
            return o

        p = OUT_DIR / "attn_pattern_sweep.json"
        with open(p, "w") as f:
            json.dump(_s(all_records), f, indent=2)
        print(f"\nSaved → {p}", flush=True)


if __name__ == "__main__":
    main()
