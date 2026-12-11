#!/usr/bin/env python3
"""
stage_b_training.py — Exp 48: Training dynamics of synchronization rate (S4)

Opus prediction S4: synchronization rate λ rises over training in the
step512–4000 window, tracking other consolidation events.

Protocol: for each checkpoint, compute D(L) on one S1 pair
(science_vs_poetry) at L = [1, 4, 8, 16, 22], normalised by D(1).
Also run the S3 carry pair at each checkpoint to see when/whether
the model can retain carry across neutral interruption.

Rate λ estimated as the negative log-slope from a least-squares fit to
log(D(L)/D(1)) ~ -λL, using only points where D(L)/D(1) > 0.01.

Checkpoints: step512, step1000, step2000, step4000, step8000, step16000,
             step32000, step64000, step100000, step143000.
"""

import json
import numpy as np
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

P1_S1 = "The eigenvectors of a Hermitian operator form a complete orthonormal basis for the Hilbert space."
P2_S1 = "O wild West Wind, thou breath of Autumn being, thou from whose unseen presence the leaves dead"

P1_S3 = "0x0b, 0x0c, 0x0d, 0x0e, 0x0f"   # carry live
P2_S3 = "0x0b, 0x0c, 0x0d, 0x0e, 0x0e"   # no carry
ANCHOR_S3 = ", 0x"

L_VALUES_S1 = [1, 4, 8, 16, 22]
L_VALUES_S3 = [0, 2, 4, 8]

STEPS = [
    "step512", "step1000", "step2000", "step4000", "step8000",
    "step16000", "step32000", "step64000", "step100000", "step143000",
]


def sym_kl(lg1, lg2):
    lp1 = F.log_softmax(lg1.float(), dim=-1)
    lp2 = F.log_softmax(lg2.float(), dim=-1)
    p1, p2 = lp1.exp(), lp2.exp()
    return float(((p1 * (lp1 - lp2)) + (p2 * (lp2 - lp1))).sum() / 2)


@torch.no_grad()
def fwd(model, ids, device):
    id_t = torch.tensor(ids).unsqueeze(0).to(device)
    return model(id_t).logits[0, -1].float().cpu()


def fit_lambda(L_vals, kl_norms):
    """Least-squares fit of log(D/D1) ~ -λL. Returns λ (or None)."""
    xs, ys = [], []
    for L, kn in zip(L_vals, kl_norms):
        if kn > 0.02 and L > 0:
            xs.append(L)
            ys.append(np.log(kn))
    if len(xs) < 2:
        return None
    xs, ys = np.array(xs), np.array(ys)
    slope = np.polyfit(xs, ys, 1)[0]
    return float(-slope)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ref_ckpt = CKPT_BASE / MODEL / "step143000"
    tok = AutoTokenizer.from_pretrained(str(ref_ckpt))

    neutral_ids  = tok(NEUTRAL_TEXT)["input_ids"]
    p1_s1_ids    = tok(P1_S1)["input_ids"]
    p2_s1_ids    = tok(P2_S1)["input_ids"]
    p1_s3_ids    = tok(P1_S3)["input_ids"]
    p2_s3_ids    = tok(P2_S3)["input_ids"]
    anchor_ids   = tok(ANCHOR_S3)["input_ids"]

    all_results = {}

    print(f"{'step':<12}  {'λ_S1':>8}  "
          f"{'D(1)':>8}  {'D(4)':>8}  {'D(8)':>8}  {'D(22)':>8}  ||  "
          f"{'S3_L0':>8}  {'S3_L4':>8}  P1@L4  P2@L4")
    print("-" * 90)

    for step in STEPS:
        ckpt = CKPT_BASE / MODEL / step
        if not ckpt.exists():
            continue

        model = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt), torch_dtype=torch.float32,
        ).eval().to(device)

        # S1: science_vs_poetry
        kls_s1 = {}
        for L in L_VALUES_S1:
            c = neutral_ids[:L]
            lg1 = fwd(model, p1_s1_ids + c, device)
            lg2 = fwd(model, p2_s1_ids + c, device)
            kls_s1[L] = sym_kl(lg1, lg2)

        d1 = kls_s1[1]
        norms = [kls_s1[L] / d1 if d1 > 0 else 0 for L in L_VALUES_S1]
        lam = fit_lambda(L_VALUES_S1, norms)

        # S3: hex carry
        kls_s3 = {}
        tops_s3 = {}
        for L in L_VALUES_S3:
            c = neutral_ids[:L]
            lg1 = fwd(model, p1_s3_ids + c + anchor_ids, device)
            lg2 = fwd(model, p2_s3_ids + c + anchor_ids, device)
            kls_s3[L] = sym_kl(lg1, lg2)
            tops_s3[L] = (tok.decode([lg1.argmax().item()]),
                          tok.decode([lg2.argmax().item()]))

        all_results[step] = {
            "S1_kls":    {L: round(kls_s1[L], 5) for L in L_VALUES_S1},
            "S1_lambda": round(lam, 4) if lam else None,
            "S3_kls":    {L: round(kls_s3[L], 5) for L in L_VALUES_S3},
            "S3_tops":   {L: list(tops_s3[L]) for L in L_VALUES_S3},
        }

        t1_4, t2_4 = tops_s3[4]
        print(f"{step:<12}  {lam if lam else 0:>8.4f}  "
              f"{kls_s1[1]:>8.4f}  {kls_s1[4]:>8.4f}  "
              f"{kls_s1[8]:>8.4f}  {kls_s1[22]:>8.4f}  ||  "
              f"{kls_s3[0]:>8.4f}  {kls_s3[4]:>8.4f}  "
              f"{repr(t1_4):<6} {repr(t2_4):<6}")

        del model
        torch.cuda.empty_cache()

    out = Path(__file__).parent / "results" / "stage_b.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
