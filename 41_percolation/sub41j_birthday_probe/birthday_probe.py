#!/usr/bin/env python3
"""
birthday_probe.py — Sub-41j: does the birthday leap-year sequence demand
two-automaton intersection and separate the two percolation events on 160M?

Three texts:
  birthday : Ann was born ... Her Nth birthday was on [Day]. (N=1..25, correct)
  shuffled : same template, days randomly permuted — no learnable rule (control)
  gap      : B0..B10 + B20 + B21, skipping B11..B19 to break induction escape

Usage (from 41_percolation/):
    python3 sub41j_birthday_probe/birthday_probe.py --device cuda
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

HERE    = Path(__file__).parent
EXP_DIR = HERE.parent.parent
OUT_DIR = HERE / "results"
sys.path.insert(0, str(EXP_DIR / "31_tooling_overhaul"))

from lib32 import raw_signals

CKPT_BASE   = EXP_DIR / "32_strata_gates" / "checkpoints"
MODEL_SIZES = {"70m": "pythia-70m", "160m": "pythia-160m"}
CHECKPOINTS = ["step1000", "step4000", "step143000"]

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"]
BIRTH_DAY_IDX = 2  # Wednesday, Mon=0

ORDINALS = [
    "first", "second", "third", "fourth", "fifth",
    "sixth", "seventh", "eighth", "ninth", "tenth",
    "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth",
    "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth",
    "twenty-first", "twenty-second", "twenty-third", "twenty-fourth", "twenty-fifth",
]

# ── Sequence logic ────────────────────────────────────────────────────────────

def birthday_day(n: int) -> str:
    """Day of week for birthday N.  N=0 → birth day (Wednesday)."""
    day = BIRTH_DAY_IDX
    for i in range(1, n + 1):
        day = (day + (2 if i % 4 == 1 else 1)) % 7
    return DAYS[day]

def is_leap(n: int) -> bool:
    """Birthday N crosses a leap year (shift +2): n % 4 == 1, n > 0."""
    return n > 0 and n % 4 == 1

# ── Text builders ─────────────────────────────────────────────────────────────

def build_birthday_text(n_max: int = 25) -> str:
    lines = ["Ann was born in 2000 on Wednesday."]
    for i in range(1, n_max + 1):
        lines.append(f"Her {ORDINALS[i-1]} birthday was on {birthday_day(i)}.")
    return "\n".join(lines)

def build_shuffled_text(n_max: int = 25, seed: int = 42) -> str:
    """Same template; days randomly permuted across positions — no learnable rule."""
    rng   = np.random.default_rng(seed)
    pool  = [birthday_day(i) for i in range(1, n_max + 1)]
    perm  = list(rng.permutation(pool))
    lines = ["Ann was born in 2000 on Wednesday."]
    for i in range(1, n_max + 1):
        lines.append(f"Her {ORDINALS[i-1]} birthday was on {perm[i-1]}.")
    return "\n".join(lines)

def build_gap_text() -> tuple:
    """
    B0..B10 followed immediately by B20 then B21.
    B11..B19 are omitted so the model cannot count the 4-period from local context.
    Returns (text, bday_indices) where bday_indices[k] is the birthday number
    for the k-th day token found in the text.
    """
    lines = ["Ann was born in 2000 on Wednesday."]
    for i in range(1, 11):
        lines.append(f"Her {ORDINALS[i-1]} birthday was on {birthday_day(i)}.")
    lines.append(f"Her {ORDINALS[19]} birthday was on {birthday_day(20)}.")
    lines.append(f"Her {ORDINALS[20]} birthday was on {birthday_day(21)}.")
    bday_indices = list(range(11)) + [20, 21]   # B0..B10, B20, B21
    return "\n".join(lines), bday_indices

# ── Forward pass ──────────────────────────────────────────────────────────────

@torch.no_grad()
def forward_signals(text: str, model, tokenizer, device, day_ids: set) -> dict:
    """
    Single forward pass returning per-position data for every day token.
    H[t] = -log P(ids[t+1] | ids[0..t]) = surprisal of the NEXT token.
    For a day token at position p, surprisal = H[p-1].
    """
    ids   = tokenizer(text)["input_ids"]
    toks  = tokenizer.convert_ids_to_tokens(ids)
    id_t  = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    logits = model(id_t).logits[0].float()
    lp    = F.log_softmax(logits, dim=-1)

    n = len(ids)
    H = np.zeros(n, dtype=np.float64)
    for t in range(n - 1):
        H[t] = float(-lp[t, ids[t + 1]])

    top5_vals, _ = torch.topk(lp, k=5, dim=-1)
    sig = raw_signals(top5_vals.cpu().numpy().tolist())
    margin_arr    = sig["margin"]
    varentropy_arr = sig["varentropy"]

    id_to_day = {tokenizer(f" {d}")["input_ids"][0]: d for d in DAYS}

    positions = []
    for pos, tok_id in enumerate(ids):
        if tok_id not in day_ids or pos == 0:
            continue
        pred = pos - 1
        # top-1 restricted to day tokens: argmax over day token log-probs
        day_lp = {name: float(lp[pred, tid]) for tid, name in id_to_day.items()}
        top1_restricted = max(day_lp, key=day_lp.get)

        positions.append(dict(
            pos               =pos,
            token             =toks[pos],
            day_name          =id_to_day[tok_id],
            h_val             =float(H[pred]),
            margin            =float(margin_arr[pred]),
            varentropy        =float(varentropy_arr[pred]),
            top1_restricted   =top1_restricted,
            day_lp            =day_lp,
        ))

    H_non = [float(H[t]) for t in range(n - 1)
             if ids[t + 1] not in day_ids]

    return dict(positions=positions, H_non_mean=float(np.mean(H_non)),
                n_tokens=n)

# ── Per-run statistics ────────────────────────────────────────────────────────

def compute_stats(positions: list, bday_indices: list) -> dict:
    """
    Aggregate H and accuracy metrics over birthday positions.
    bday_indices[k] = integer birthday number for positions[k].
    """
    assert len(positions) == len(bday_indices), (
        f"position count mismatch: {len(positions)} vs {len(bday_indices)}")

    pred = [(bi, p) for bi, p in zip(bday_indices, positions) if bi > 0]
    if not pred:
        nan = float("nan")
        return dict(H_day=nan, H_leap=nan, H_nonleap=nan, gap=nan,
                    leap_acc=nan, nonleap_acc=nan, plus1_err=nan,
                    n_leap=0, n_nonleap=0)

    H_leap_vals, H_nl_vals = [], []
    leap_correct = leap_plus1 = leap_total = 0
    nl_correct   = nl_total = 0

    for bi, p in pred:
        correct   = birthday_day(bi)
        # +1 error: model predicts the day that would follow from a simple +1 shift
        prev_day  = birthday_day(bi - 1)
        plus1     = DAYS[(DAYS.index(prev_day) + 1) % 7]
        predicted = p["top1_restricted"]
        h         = p["h_val"]

        if is_leap(bi):
            H_leap_vals.append(h)
            leap_total += 1
            if predicted == correct: leap_correct += 1
            if predicted == plus1:   leap_plus1  += 1
        else:
            H_nl_vals.append(h)
            nl_total += 1
            if predicted == correct: nl_correct += 1

    H_day  = float(np.mean([p["h_val"] for _, p in pred]))
    H_l    = float(np.mean(H_leap_vals)) if H_leap_vals else float("nan")
    H_nl   = float(np.mean(H_nl_vals))   if H_nl_vals   else float("nan")

    return dict(
        H_day       =H_day,
        H_leap      =H_l,
        H_nonleap   =H_nl,
        gap         =H_l - H_nl,
        leap_acc    =leap_correct / leap_total  if leap_total  else float("nan"),
        nonleap_acc =nl_correct   / nl_total    if nl_total    else float("nan"),
        plus1_err   =leap_plus1   / leap_total  if leap_total  else float("nan"),
        n_leap      =leap_total,
        n_nonleap   =nl_total,
    )

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",  default=None)
    parser.add_argument("--sizes",   nargs="+", default=list(MODEL_SIZES),
                        choices=list(MODEL_SIZES))
    parser.add_argument("--steps",   nargs="+", default=CHECKPOINTS)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}  sizes={args.sizes}  steps={args.steps}", flush=True)

    birthday_text = build_birthday_text(25)
    shuffled_text = build_shuffled_text(25)
    gap_text, gap_bday_indices = build_gap_text()

    texts = {
        "birthday": (birthday_text, list(range(26))),
        "shuffled": (shuffled_text, list(range(26))),
        "gap":      (gap_text,      gap_bday_indices),
    }

    all_results: dict = {}
    raw_records: list = []

    for size in args.sizes:
        ckpt_root = CKPT_BASE / MODEL_SIZES[size]
        print(f"\n{'='*60}\nModel: {MODEL_SIZES[size]}", flush=True)

        for step in args.steps:
            ckpt_path = ckpt_root / step
            if not ckpt_path.exists():
                print(f"  {step} not on disk — skip", flush=True)
                continue

            print(f"\n  {step}", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
            model     = GPTNeoXForCausalLM.from_pretrained(
                str(ckpt_path), torch_dtype=torch.float16).eval().to(device)

            day_ids = {tokenizer(f" {d}")["input_ids"][0] for d in DAYS}

            for text_name, (text, bday_indices) in texts.items():
                result = forward_signals(text, model, tokenizer, device, day_ids)
                n_found = len(result["positions"])
                n_expected = len(bday_indices)

                if n_found != n_expected:
                    print(f"    WARNING {text_name}: expected {n_expected} day "
                          f"positions, found {n_found} — skip", flush=True)
                    continue

                stats = compute_stats(result["positions"], bday_indices)
                key   = (size, step, text_name)
                all_results[str(key)] = dict(stats=stats,
                                              H_non_mean=result["H_non_mean"])
                raw_records.append(dict(
                    size=size, step=step, text=text_name,
                    stats=stats, H_non_mean=result["H_non_mean"],
                    bday_indices=bday_indices,
                    positions=[{k: v for k, v in p.items() if k != "token"}
                               for p in result["positions"]],
                ))

                print(f"    {text_name:>9}  "
                      f"H_day={stats['H_day']:.3f}  "
                      f"H_non={result['H_non_mean']:.3f}  "
                      f"H_leap={stats['H_leap']:.3f}  "
                      f"H_nleap={stats['H_nonleap']:.3f}  "
                      f"gap={stats['gap']:+.3f}  "
                      f"leap_acc={stats['leap_acc']:.2f}  "
                      f"nleap_acc={stats['nonleap_acc']:.2f}  "
                      f"plus1_err={stats['plus1_err']:.2f}",
                      flush=True)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ── Summary tables ────────────────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("SUMMARY TABLE")
    for size in args.sizes:
        for text_name in ["birthday", "shuffled", "gap"]:
            print(f"\n  [{size}] {text_name}")
            hdr = (f"  {'step':>12}  H_day   H_leap  H_nleap   gap  "
                   f"leap_acc nleap_acc plus1_err H_non")
            print(hdr)
            for step in args.steps:
                key = str((size, step, text_name))
                if key not in all_results:
                    continue
                s  = all_results[key]["stats"]
                hn = all_results[key]["H_non_mean"]
                print(f"  {step:>12}  "
                      f"{s['H_day']:6.3f}  "
                      f"{s['H_leap']:6.3f}  "
                      f"{s['H_nonleap']:6.3f}  "
                      f"{s['gap']:+6.3f}  "
                      f"{s['leap_acc']:7.3f}  "
                      f"{s['nonleap_acc']:8.3f}  "
                      f"{s['plus1_err']:8.3f}  "
                      f"{hn:5.3f}")

    # ── Per-birthday breakdown for 160M birthday text at step143000 ───────────

    print(f"\n\n{'='*80}")
    print("PER-BIRTHDAY H at step143000, 160m, birthday text")
    rec = next((r for r in raw_records
                if r["size"] == "160m" and r["step"] == "step143000"
                and r["text"] == "birthday"), None)
    if rec:
        print(f"  {'B':>3}  {'day':>10}  {'leap':>5}  {'H':>6}  top1")
        for bi, p in zip(rec["bday_indices"], rec["positions"]):
            if bi == 0:
                continue
            marker = "L" if is_leap(bi) else " "
            print(f"  {bi:>3}  {p['day_name']:>10}  {marker:>5}  "
                  f"{p['h_val']:>6.3f}  {p['top1_restricted']}")

    # ── Save ──────────────────────────────────────────────────────────────────

    if not args.no_save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        def _serial(obj):
            if isinstance(obj, dict):        return {str(k): _serial(v) for k, v in obj.items()}
            if isinstance(obj, list):        return [_serial(v) for v in obj]
            if isinstance(obj, np.integer):  return int(obj)
            if isinstance(obj, np.floating): return float(obj)
            if isinstance(obj, np.ndarray):  return obj.tolist()
            return obj

        out_path = OUT_DIR / "birthday_probe.json"
        with open(out_path, "w") as f:
            json.dump(_serial(dict(results=all_results, raw=raw_records,
                                   meta=dict(birthday_text=birthday_text,
                                             shuffled_text=shuffled_text,
                                             gap_text=gap_text))), f, indent=2)
        print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
