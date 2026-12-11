#!/usr/bin/env python3
"""
temperature_sweep.py — Sub-41i: meltdown vs narrative escape at high temperature.

Prospecting run — no pre-registered predictions. Generates text at T ∈ {1.0..2.5},
teacher-forces the generated sequence to get the H trace, measures gate structure.

Conjecture: pre-fold → meltdown (uniform high H, clock_frac→1);
            post-fold → narrative escape (template spans survive, content gates rise).

Usage (from 41_percolation/):
    python3 sub41i_temperature_sweep/temperature_sweep.py --device cuda
    python3 sub41i_temperature_sweep/temperature_sweep.py --device cuda --sizes 70m --texts counting
    python3 sub41i_temperature_sweep/temperature_sweep.py --device cuda --temps 1.0 2.0
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

# ── Paths ─────────────────────────────────────────────────────────────────────

HERE    = Path(__file__).parent
EXP_DIR = HERE.parent.parent          # experiments/
OUT_DIR = HERE / "results"

sys.path.insert(0, str(EXP_DIR / "31_tooling_overhaul"))

from lib32 import detect_gates, span_stats, THETA_GATE, THETA_PROM, THETA_LOW

CKPT_BASE = EXP_DIR / "32_strata_gates" / "checkpoints"

MODEL_SIZES = {
    "70m":  "pythia-70m",
    "160m": "pythia-160m",
}

# Checkpoints that bracket the fold for each model:
#   70M:  step1000 (pre-fold), step4000 (post-fold), step143000 (fully trained)
#   160M: step4000 (pre-fold for meeting), step143000 (post-fold)
CHECKPOINTS = ["step1000", "step4000", "step143000"]

TEMPERATURES = [1.0, 1.5, 2.0, 2.5]
N_SAMPLES    = 5
MAX_NEW_TOKENS = 150

# ── Prompts ───────────────────────────────────────────────────────────────────

# First 10 lines of seqB as counting prompt
COUNTING_PROMPT = "\n".join(
    f"State is {n}. Incrementing to {n + 1}." for n in range(900, 911)
) + "\n"

# Header + first 10 events as meeting prompt
_DAYS_CYCLE = ["Monday", "Wednesday", "Friday", "Sunday",
               "Tuesday", "Thursday", "Saturday"]
MEETING_PROMPT = (
    "Events repeat every 9 days.\n"
    + "\n".join(
        f"Event {i} was on {_DAYS_CYCLE[(i - 1) % 7]}." for i in range(1, 11)
    )
    + "\n"
)

PROMPTS = {
    "counting": COUNTING_PROMPT,
    "meeting":  MEETING_PROMPT,
}

# ── H trace ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def teacher_forced_h(ids: list, model, device) -> np.ndarray:
    """
    H[t] = -log P(ids[t+1] | ids[0..t]).  Last position is 0.
    ids: plain Python list of token ints.
    """
    id_t   = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    logits = model(id_t).logits[0].float()
    lp     = F.log_softmax(logits, dim=-1)
    n = len(ids)
    H = np.zeros(n, dtype=np.float64)
    for t in range(n - 1):
        H[t] = float(-lp[t, ids[t + 1]])
    return H


# ── Gate stats over a generated H slice ───────────────────────────────────────

def h_slice_stats(H_gen: np.ndarray) -> dict:
    """Gate density, span structure, and mean H for the generated portion."""
    n = len(H_gen)
    if n < 5:
        nan = float("nan")
        return dict(gate_density=nan, clock_frac=nan, long_span_frac=nan,
                    mean_H=nan, std_H=nan, n_gates=0, n_tokens=n)
    gates = detect_gates(H_gen, theta_gate=THETA_GATE, theta_prom=THETA_PROM,
                         theta_low=THETA_LOW)
    sp = span_stats(gates, n)
    return dict(
        gate_density  =sp["gate_density"],
        clock_frac    =sp["token_clock_frac"],
        long_span_frac=sp["long_span_frac"],
        mean_H        =float(np.mean(H_gen)),
        std_H         =float(np.std(H_gen)),
        n_gates       =len(gates),
        n_tokens      =n,
    )


# ── Day-cycle analysis (meeting probe only) ────────────────────────────────────

_DAY_TO_IDX = {d: i for i, d in enumerate(_DAYS_CYCLE)}

def check_day_cycle(generated_text: str) -> dict:
    """
    Extract (event_number, day) pairs from generated text.
    Test whether days follow a valid cycle — either the correct one or any
    shifted version (narrative escape) vs random (meltdown).
    """
    matches = re.findall(r"Event\s+(\d+)\s+was\s+on\s+(\w+)\.", generated_text)
    pairs = [(int(n), d) for n, d in matches if d in _DAY_TO_IDX]

    if not pairs:
        return dict(n_found=0, exact_accuracy=float("nan"),
                    best_shift=None, best_accuracy=float("nan"),
                    is_structured=False)

    n = len(pairs)

    # Exact match: days_cycle[(event_number - 1) % 7]
    n_exact = sum(1 for evt, day in pairs if _DAYS_CYCLE[(evt - 1) % 7] == day)

    # Best-shift match: find the offset that maximises agreement
    best_shift, best_count = 0, 0
    for shift in range(7):
        count = sum(1 for evt, day in pairs
                    if _DAYS_CYCLE[(evt - 1 + shift) % 7] == day)
        if count > best_count:
            best_count, best_shift = count, shift

    return dict(
        n_found       =n,
        exact_accuracy=n_exact / n,
        best_shift    =best_shift,
        best_accuracy =best_count / n,
        is_structured =best_count / n >= 0.7,   # ≥70% follow SOME cycle
    )


# ── Per-sample generation + analysis ──────────────────────────────────────────

@torch.no_grad()
def run_sample(prompt_ids: list, model, tokenizer, device,
               temperature: float, text_name: str) -> dict:
    """Generate one sample and return gate stats (and day-cycle check if meeting)."""
    prompt_t = torch.tensor(prompt_ids, dtype=torch.long).unsqueeze(0).to(device)

    out = model.generate(
        prompt_t,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=temperature,
        pad_token_id=tokenizer.eos_token_id,
    )

    full_ids  = out[0].cpu().tolist()
    gen_ids   = full_ids[len(prompt_ids):]
    n_gen     = len(gen_ids)

    if n_gen == 0:
        nan = float("nan")
        rec = dict(gate_density=nan, clock_frac=nan, long_span_frac=nan,
                   mean_H=nan, std_H=nan, n_gates=0, n_tokens=0, n_generated=0)
        if text_name == "meeting":
            rec["day_cycle"] = dict(n_found=0, exact_accuracy=nan,
                                    best_shift=None, best_accuracy=nan,
                                    is_structured=False)
        return rec

    # Teacher-forced H on the full sequence, extract generated slice
    # H[t] = surprisal of full_ids[t+1]; first generated token is full_ids[prompt_len],
    # so its surprisal is H[prompt_len - 1].
    H_full = teacher_forced_h(full_ids, model, device)
    gen_start = len(prompt_ids) - 1
    H_gen = H_full[gen_start : gen_start + n_gen]

    rec = h_slice_stats(H_gen)
    rec["n_generated"] = n_gen

    if text_name == "meeting":
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        rec["day_cycle"] = check_day_cycle(gen_text)

    return rec


# ── Aggregate N samples ────────────────────────────────────────────────────────

def aggregate_samples(sample_list: list) -> dict:
    """Mean and std of scalar stats over a list of sample dicts."""
    scalar_keys = ["gate_density", "clock_frac", "long_span_frac",
                   "mean_H", "std_H", "n_generated"]
    agg = {}
    for k in scalar_keys:
        vals = [s[k] for s in sample_list if not np.isnan(s.get(k, float("nan")))]
        agg[f"{k}_mean"] = float(np.mean(vals))  if vals else float("nan")
        agg[f"{k}_std"]  = float(np.std(vals))   if vals else float("nan")

    # Day cycle (meeting probe)
    day_samples = [s["day_cycle"] for s in sample_list if "day_cycle" in s]
    if day_samples:
        for k in ["exact_accuracy", "best_accuracy", "n_found"]:
            vals = [d[k] for d in day_samples
                    if not np.isnan(d.get(k, float("nan")))]
            agg[f"day_{k}_mean"] = float(np.mean(vals)) if vals else float("nan")
        agg["day_structured_frac"] = float(
            np.mean([d["is_structured"] for d in day_samples]))

    agg["n_samples"] = len(sample_list)
    return agg


# ── Display ───────────────────────────────────────────────────────────────────

def print_table(all_results: dict, sizes: list, steps: list,
                texts: list, temps: list) -> None:
    """Print gate_density and clock_frac as a checkpoint × temperature table."""
    for text_name in texts:
        for size in sizes:
            print(f"\n  [{size}] {text_name} — gate_density (mean ± std over {N_SAMPLES} samples)")
            hdr = f"  {'step':>12s}" + "".join(f"  T={t:.1f}       " for t in temps)
            print(hdr)
            for step in steps:
                row = f"  {step:>12s}"
                for t in temps:
                    key = (size, step, text_name, t)
                    agg = all_results.get(key, {})
                    gd_m = agg.get("gate_density_mean", float("nan"))
                    gd_s = agg.get("gate_density_std",  float("nan"))
                    row += f"  {gd_m:5.1f}±{gd_s:4.1f} "
                print(row)

        for size in sizes:
            print(f"\n  [{size}] {text_name} — clock_frac")
            hdr = f"  {'step':>12s}" + "".join(f"  T={t:.1f}       " for t in temps)
            print(hdr)
            for step in steps:
                row = f"  {step:>12s}"
                for t in temps:
                    key = (size, step, text_name, t)
                    agg = all_results.get(key, {})
                    cf_m = agg.get("clock_frac_mean", float("nan"))
                    cf_s = agg.get("clock_frac_std",  float("nan"))
                    row += f"  {cf_m:5.3f}±{cf_s:5.3f}"
                print(row)

        if text_name == "meeting":
            for size in sizes:
                print(f"\n  [{size}] meeting — day_best_accuracy (fraction following any cycle)")
                hdr = f"  {'step':>12s}" + "".join(f"  T={t:.1f}  " for t in temps)
                print(hdr)
                for step in steps:
                    row = f"  {step:>12s}"
                    for t in temps:
                        key = (size, step, text_name, t)
                        agg = all_results.get(key, {})
                        v = agg.get("day_best_accuracy_mean", float("nan"))
                        row += f"  {v:6.3f}  "
                    print(row)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--sizes",  nargs="+", default=list(MODEL_SIZES),
                        choices=list(MODEL_SIZES))
    parser.add_argument("--steps",  nargs="+", default=CHECKPOINTS)
    parser.add_argument("--texts",  nargs="+", default=list(PROMPTS),
                        choices=list(PROMPTS))
    parser.add_argument("--temps",  nargs="+", type=float, default=TEMPERATURES)
    parser.add_argument("--n-samples", type=int, default=N_SAMPLES)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}  sizes={args.sizes}  steps={args.steps}  "
          f"texts={args.texts}  temps={args.temps}  n_samples={args.n_samples}",
          flush=True)

    # all_results[(size, step, text_name, T)] = aggregated dict
    all_results: dict = {}
    # raw_records: list of every individual sample record for JSON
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
            model = GPTNeoXForCausalLM.from_pretrained(
                str(ckpt_path), torch_dtype=torch.float16
            ).eval().to(device)

            for text_name in args.texts:
                prompt_text = PROMPTS[text_name]
                prompt_ids  = tokenizer(prompt_text)["input_ids"]
                print(f"\n    text={text_name}  prompt_tokens={len(prompt_ids)}",
                      flush=True)

                for T in args.temps:
                    samples = []
                    for s_idx in range(args.n_samples):
                        rec = run_sample(prompt_ids, model, tokenizer,
                                         device, T, text_name)
                        samples.append(rec)
                        raw_records.append(dict(
                            size=size, step=step, text=text_name,
                            temperature=T, sample=s_idx, **{
                                k: v for k, v in rec.items()
                                if k != "day_cycle"
                            },
                            **({"day_cycle": rec["day_cycle"]}
                               if "day_cycle" in rec else {}),
                        ))

                    agg = aggregate_samples(samples)
                    all_results[(size, step, text_name, T)] = agg

                    gd = agg.get("gate_density_mean", float("nan"))
                    cf = agg.get("clock_frac_mean",   float("nan"))
                    mH = agg.get("mean_H_mean",        float("nan"))
                    extra = ""
                    if text_name == "meeting":
                        da = agg.get("day_best_accuracy_mean", float("nan"))
                        st = agg.get("day_structured_frac",    float("nan"))
                        extra = f"  day_acc={da:.2f}  structured={st:.2f}"
                    print(f"    T={T:.1f}  gd={gd:5.1f}  cf={cf:.3f}"
                          f"  H={mH:.3f}{extra}", flush=True)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ── Summary tables ────────────────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("SUMMARY TABLES")
    print_table(all_results, args.sizes, args.steps, args.texts, args.temps)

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

        payload = dict(
            aggregated={str(k): v for k, v in all_results.items()},
            raw=raw_records,
            meta=dict(
                sizes=args.sizes, steps=args.steps,
                texts=args.texts, temperatures=args.temps,
                n_samples=args.n_samples,
                max_new_tokens=MAX_NEW_TOKENS,
                THETA_GATE=float(THETA_GATE),
                THETA_PROM=float(THETA_PROM),
                counting_prompt=COUNTING_PROMPT,
                meeting_prompt=MEETING_PROMPT,
            ),
        )
        out_path = OUT_DIR / "temperature_sweep.json"
        with open(out_path, "w") as f:
            json.dump(_serial(payload), f, indent=2)
        print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
