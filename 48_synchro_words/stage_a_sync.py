#!/usr/bin/env python3
"""
stage_a_sync.py — Exp 48: Synchronization word measurement

Tests the Fischer-cover / finite-automata conjecture:
after L shared tokens C, two divergent histories P1/P2 should converge
to a common predictive state — D(L) = sym-KL decays exponentially in L.

Two conditions (Opus S1 / S3):

  S1 generic:  P1, P2 are semantically divergent but carry no pending
               constraint. Append neutral text C; measure KL at each
               shared position.
               Prediction: D(L) ~ exp(-λL), D(L)/D(1) → 0.

  S3 carry:    P1 ends in a live hex carry (0x0f); P2 ends in no-carry
               (0x0e). Same structure otherwise. Append neutral[:L] then
               the hex anchor ", 0x". Measure KL at the 'x' position.
               Prediction: D(L) plateaus > 0  (constraint survives).
               Falsification: D(L) → 0  (model forgets the carry).

Also computed: layer-wise residual distance ||h1[L] - h2[L]|| at the
prediction position — shows WHERE in the network synchronization happens.

Neutral text (shared C for all pairs):
  "the old house stood at the end of the road and no one had lived there
   for many years the windows were dark"  (~23 tokens)

L_VALUES for S1: [1, 4, 8, 16, 22]  (up to full neutral text)
L_VALUES for S3: [0, 4, 8, 16, 22]  (0 = no interruption, baseline)
"""

import json
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")
MODEL     = "pythia-410m"
N_LAYERS  = 24

NEUTRAL_TEXT = (
    "the old house stood at the end of the road and no one had lived "
    "there for many years the windows were dark"
)

# S1: semantically divergent prefixes, no pending constraint.
# Both are followed by the shared neutral text; KL measured at each position.
S1_PAIRS = [
    ("prose_vs_code",
     "The ancient library contained thousands of manuscripts. Scholars had dedicated their lives to understanding",
     "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) //"),
    ("formal_vs_casual",
     "Pursuant to the provisions set forth in Article 7 of the agreement, the parties acknowledge that",
     "omg so I was literally just thinking about this yesterday and I honestly cannot believe how"),
    ("science_vs_poetry",
     "The eigenvectors of a Hermitian operator form a complete orthonormal basis for the Hilbert space.",
     "O wild West Wind, thou breath of Autumn being, thou from whose unseen presence the leaves dead"),
]

# S3: one pair differs ONLY in the final hex element (0x0f vs 0x0e).
# Neutral text interrupts; anchor ", 0x" reinstates the hex context.
# KL at 'x' position measures whether the carry distinction survives.
S3_CARRY = (
    "hex_carry_vs_no_carry",
    "0x0b, 0x0c, 0x0d, 0x0e, 0x0f",   # carry live  → expects "10" after 0x
    "0x0b, 0x0c, 0x0d, 0x0e, 0x0e",   # no carry    → expects "0"  after 0x
    ", 0x",                             # anchor (3 tokens, predict at 'x')
)

L_VALUES_S1 = [1, 4, 8, 16, 22]
L_VALUES_S3 = [0, 4, 8, 16, 22]


def sym_kl(logits1, logits2):
    lp1 = F.log_softmax(logits1.float(), dim=-1)
    lp2 = F.log_softmax(logits2.float(), dim=-1)
    p1, p2 = lp1.exp(), lp2.exp()
    return float(((p1 * (lp1 - lp2)) + (p2 * (lp2 - lp1))).sum() / 2)


@torch.no_grad()
def run_prefix(model, ids, device):
    """Last-position logits + hidden states for a token-id list."""
    id_t = torch.tensor(ids).unsqueeze(0).to(device)
    out  = model(id_t, output_hidden_states=True)
    last = id_t.shape[1] - 1
    logits  = out.logits[0, last].float().cpu()
    hiddens = [h[0, last].float().cpu() for h in out.hidden_states]
    return logits, hiddens


def layer_dists(h1, h2):
    return [float((a - b).norm()) for a, b in zip(h1, h2)]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = CKPT_BASE / MODEL / "step143000"
    tok  = AutoTokenizer.from_pretrained(str(ckpt))

    neutral_ids = tok(NEUTRAL_TEXT)["input_ids"]
    print(f"Neutral text: {len(neutral_ids)} tokens")
    print(f"  tokens: {[tok.decode([i]) for i in neutral_ids]}\n")

    model = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt), torch_dtype=torch.float32,
    ).eval().to(device)

    all_results = {}

    # ── S1: generic synchronization ──────────────────────────────────────
    print(f"{'='*72}")
    print("S1: Generic synchronization — D(L) should decay to ~0")
    print(f"{'='*72}\n")

    for name, p1_text, p2_text in S1_PAIRS:
        p1_ids = tok(p1_text)["input_ids"]
        p2_ids = tok(p2_text)["input_ids"]

        print(f"  [{name}]  |P1|={len(p1_ids)}  |P2|={len(p2_ids)}")
        print(f"  {'L':>4}  {'KL':>8}  {'KL/KL1':>8}  "
              f"{'max_layer_Δ':>12}  token@last")
        print(f"  {'-'*55}")

        results_L = {}
        kl1 = None

        for L in L_VALUES_S1:
            c = neutral_ids[:L]
            ids1 = p1_ids + c
            ids2 = p2_ids + c

            lg1, h1 = run_prefix(model, ids1, device)
            lg2, h2 = run_prefix(model, ids2, device)

            kl  = sym_kl(lg1, lg2)
            lds = layer_dists(h1, h2)

            if L == L_VALUES_S1[0]:
                kl1 = kl

            norm    = kl / kl1 if kl1 else 1.0
            max_l   = int(np.argmax(lds))
            tok_str = repr(tok.decode([tok(NEUTRAL_TEXT)["input_ids"][L - 1]]))

            results_L[L] = {
                "sym_kl":      round(kl, 5),
                "kl_norm":     round(norm, 4),
                "layer_dists": [round(x, 3) for x in lds],
            }

            print(f"  {L:>4}  {kl:>8.4f}  {norm:>8.4f}  "
                  f"L{max_l}:{max(lds):>6.2f}        {tok_str}")

        all_results[f"S1_{name}"] = results_L
        print()

    # ── S3: constraint-bearing (hex carry) ───────────────────────────────
    print(f"{'='*72}")
    print("S3: Hex carry — D(L) should PLATEAU (constraint survives neutral text)")
    print(f"{'='*72}\n")

    name, p1_text, p2_text, anchor = S3_CARRY
    p1_ids     = tok(p1_text)["input_ids"]
    p2_ids     = tok(p2_text)["input_ids"]
    anchor_ids = tok(anchor)["input_ids"]

    # Sanity: what does each path predict at baseline (L=0)?
    lg_base1, _ = run_prefix(model, p1_ids + anchor_ids, device)
    lg_base2, _ = run_prefix(model, p2_ids + anchor_ids, device)
    top1_p1 = tok.decode([lg_base1.argmax().item()])
    top1_p2 = tok.decode([lg_base2.argmax().item()])
    print(f"  [{name}]  anchor={repr(anchor)}  ({len(anchor_ids)} tokens)")
    print(f"  Baseline (L=0): P1 top='{top1_p1}'  P2 top='{top1_p2}'\n")

    print(f"  {'L':>4}  {'KL':>8}  {'KL/KL0':>8}  "
          f"{'P1_top':>10}  {'P2_top':>10}  max_layer_Δ")
    print(f"  {'-'*65}")

    results_s3 = {}
    kl0 = None

    for L in L_VALUES_S3:
        c = neutral_ids[:L]
        ids1 = p1_ids + c + anchor_ids
        ids2 = p2_ids + c + anchor_ids

        lg1, h1 = run_prefix(model, ids1, device)
        lg2, h2 = run_prefix(model, ids2, device)

        kl  = sym_kl(lg1, lg2)
        lds = layer_dists(h1, h2)

        if L == 0:
            kl0 = kl

        norm    = kl / kl0 if kl0 else 1.0
        max_l   = int(np.argmax(lds))
        t1      = tok.decode([lg1.argmax().item()])
        t2      = tok.decode([lg2.argmax().item()])

        results_s3[L] = {
            "sym_kl":      round(kl, 5),
            "kl_norm":     round(norm, 4),
            "top1_P1":     t1,
            "top1_P2":     t2,
            "layer_dists": [round(x, 3) for x in lds],
        }

        print(f"  {L:>4}  {kl:>8.4f}  {norm:>8.4f}  "
              f"{repr(t1):>10}  {repr(t2):>10}  "
              f"L{max_l}:{max(lds):.2f}")

    all_results[f"S3_{name}"] = results_s3

    del model
    torch.cuda.empty_cache()

    out = Path(__file__).parent / "results" / "stage_a.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
