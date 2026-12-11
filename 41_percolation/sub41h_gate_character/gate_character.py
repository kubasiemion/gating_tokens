#!/usr/bin/env python3
"""
gate_character.py — Sub-41h: gate margin and varentropy across the folding window.

Tests whether the entropy bump at content-hard positions (day tokens in the meeting
probe) changes character (margin, varentropy, gate type) before vs. after folding.

Pre-registered predictions (see README):
  H1: 160M meeting step4000  — deadlock_frac_day > 0.6 (gates are symmetric at bump peak)
  H2: 160M meeting step143000 — deadlock_frac_day < 0.4 (gates shift after fold)
  H3: 160M meeting — margin_mean_day increases step4000→step143000
  H4: 160M meeting — T2_frac_day increases step4000→step143000
  H5: 70M meeting  — deadlock_frac_day stays > 0.5 at all steps (no rule learning)
  H6: content-specificity ratio Δmargin(meeting)/Δmargin(topology) > 1.5 for 160M, ≈1 for 70M

Usage (from 41_percolation/):
    python3 sub41h_gate_character/gate_character.py --device cuda
    python3 sub41h_gate_character/gate_character.py --device cuda --sizes 160m
    python3 sub41h_gate_character/gate_character.py --device cuda --steps step4000 step143000
"""

import argparse
import json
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

from lib32 import (detect_gates, raw_signals,
                   THETA_GATE, THETA_PROM, THETA_LOW, THETA_HIGH)

CKPT_BASE = EXP_DIR / "32_strata_gates" / "checkpoints"

MODEL_SIZES = {
    "70m":  "pythia-70m",
    "160m": "pythia-160m",
}

CHECKPOINTS = ["step1000", "step4000", "step143000"]

# Day names as they appear in the tokenizer vocabulary (space-prefixed).
DAY_SET = {" Monday", " Tuesday", " Wednesday", " Thursday",
           " Friday", " Saturday", " Sunday"}


# ── Texts ─────────────────────────────────────────────────────────────────────

def _meeting_text(n_events: int = 100) -> str:
    """
    "Event N was on [Day]." for N=1..n_events.
    Day cycles Mon→Wed→Fri→Sun→Tue→Thu→Sat→Mon (period 7, step +2 mod 7).
    Each line is 7 tokens; day names are single tokens.
    """
    days_cycle = ["Monday", "Wednesday", "Friday", "Sunday",
                  "Tuesday", "Thursday", "Saturday"]
    lines = ["Events repeat every 9 days."]
    for i in range(1, n_events + 1):
        lines.append(f"Event {i} was on {days_cycle[(i - 1) % 7]}.")
    return "\n".join(lines)


TOPOLOGY_TEXT = (
    "The shape of a ball differs from the shape of a donut in the following aspects:\n"
    "1. Topology: A ball has no holes, while a donut has one hole passing through its center.\n"
    "2. Euler characteristic: The Euler characteristic of a sphere is 2, "
    "while that of a torus is 0.\n"
    "3. Genus: A sphere has genus 0, meaning it has no handles, "
    "while a torus has genus 1.\n"
    "4. Connectivity: The surface of a ball is simply connected, "
    "while the surface of a torus is not.\n"
    "5. Homotopy: The fundamental group of a sphere is trivial, "
    "while that of a torus is not."
)

TEXTS = {
    "meeting":  _meeting_text(),
    "topology": TOPOLOGY_TEXT,
}


# ── Forward pass ──────────────────────────────────────────────────────────────

@torch.no_grad()
def forward_with_signals(text: str, model, tokenizer, device):
    """
    Single forward pass.

    Returns
    -------
    H          : np.ndarray [T]  teacher-forced surprisal, H[t] = -log P(token_{t+1} | 0..t)
    margin     : np.ndarray [T]  top-1 minus top-2 log-prob gap at each position (lib32 D7)
    varentropy : np.ndarray [T]  Var(surprise) over top-5 distribution (lib32 D8)
    tokens     : list[str]       raw token strings (Ġ-prefixed)
    """
    ids     = tokenizer(text)["input_ids"]
    n       = len(ids)
    id_t    = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    logits  = model(id_t).logits[0].float()               # [T, vocab]
    lp      = F.log_softmax(logits, dim=-1)                # [T, vocab]

    # Teacher-forced H
    H = np.zeros(n, dtype=np.float64)
    for t in range(n - 1):
        H[t] = float(-lp[t, ids[t + 1]])

    # Top-5 log-probs for margin and varentropy (lib32 raw_signals)
    top5_vals, _ = torch.topk(lp, k=5, dim=-1)            # [T, 5]
    top5_lp      = top5_vals.cpu().numpy().tolist()
    sig          = raw_signals(top5_lp)

    tokens = tokenizer.convert_ids_to_tokens(ids)
    return H, sig["margin"], sig["varentropy"], tokens


# ── Gate classification ────────────────────────────────────────────────────────

def classify_gates(gates, tokens):
    """
    Split gate list into day-token gates and non-day gates.

    A gate at position g.t corresponds to H[g.t] = surprisal of tokens[g.t+1].
    The gate is a "day gate" when the predicted token (tokens[g.t+1]) is a day name.
    """
    n = len(tokens)
    day_gates, other_gates = [], []
    for g in gates:
        nxt = g.t + 1
        if nxt < n:
            clean = tokens[nxt].replace("Ġ", " ").replace("▁", " ")
            if clean in DAY_SET:
                day_gates.append(g)
                continue
        other_gates.append(g)
    return day_gates, other_gates


# ── Gate statistics ────────────────────────────────────────────────────────────

_NAN = float("nan")

def gate_stats(gate_list: list) -> dict:
    """Aggregate character statistics over a list of GateEvents."""
    if not gate_list:
        return dict(n=0, deadlock_frac=_NAN, contested_frac=_NAN, decided_frac=_NAN,
                    margin_mean=_NAN, margin_median=_NAN, varentropy_mean=_NAN,
                    T1_frac=_NAN, T2_frac=_NAN, unclass_frac=_NAN,
                    H_peak_mean=_NAN, committed_run_mean=_NAN)
    n = len(gate_list)
    margins = [g.margin      for g in gate_list]
    varents = [g.varentropy  for g in gate_list]
    H_peaks = [g.H_peak      for g in gate_list]
    cruns   = [g.committed_run for g in gate_list]
    return dict(
        n=n,
        deadlock_frac =sum(1 for g in gate_list if g.margin_class == "deadlocked") / n,
        contested_frac=sum(1 for g in gate_list if g.margin_class == "contested")  / n,
        decided_frac  =sum(1 for g in gate_list if g.margin_class == "decided")    / n,
        margin_mean   =float(np.mean(margins)),
        margin_median =float(np.median(margins)),
        varentropy_mean=float(np.mean(varents)),
        T1_frac  =sum(1 for g in gate_list if g.gate_type == "T1") / n,
        T2_frac  =sum(1 for g in gate_list if g.gate_type == "T2") / n,
        unclass_frac=sum(1 for g in gate_list if g.gate_type == "unclassified") / n,
        H_peak_mean       =float(np.mean(H_peaks)),
        committed_run_mean=float(np.mean(cruns)),
    )


# ── Display helpers ───────────────────────────────────────────────────────────

def verdict(cond: bool, label: str, detail: str = "") -> bool:
    status = "CONFIRMED    " if cond else "NOT CONFIRMED"
    suffix = f"  ({detail})" if detail else ""
    print(f"  {status}  {label}{suffix}")
    return cond


def print_stats_row(label: str, stats: dict) -> None:
    n = stats["n"]
    if n == 0:
        print(f"    {label:10s}  n=0 (no gates)")
        return
    print(
        f"    {label:10s}  n={n:3d}  "
        f"dead={stats['deadlock_frac']:.2f}  "
        f"cont={stats['contested_frac']:.2f}  "
        f"dec={stats['decided_frac']:.2f}  "
        f"margin={stats['margin_mean']:.3f}  "
        f"varent={stats['varentropy_mean']:.3f}  "
        f"T2={stats['T2_frac']:.2f}  "
        f"H={stats['H_peak_mean']:.3f}  "
        f"crun={stats['committed_run_mean']:.1f}"
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--sizes", nargs="+", default=list(MODEL_SIZES),
                        choices=list(MODEL_SIZES))
    parser.add_argument("--steps", nargs="+", default=CHECKPOINTS)
    parser.add_argument("--texts", nargs="+", default=list(TEXTS),
                        choices=list(TEXTS))
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}  sizes={args.sizes}  steps={args.steps}  "
          f"texts={args.texts}", flush=True)

    # results[size][step][text] = {day: stats_dict, other: stats_dict, n_total: int, n_tokens: int}
    results: dict = {sz: {} for sz in args.sizes}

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

            results[size][step] = {}

            for text_name in args.texts:
                text = TEXTS[text_name]
                H, margin, varentropy, tokens = forward_with_signals(
                    text, model, tokenizer, device
                )
                gates = detect_gates(
                    H, margin=margin, varentropy=varentropy,
                    theta_gate=THETA_GATE, theta_prom=THETA_PROM,
                    theta_low=THETA_LOW, theta_high=THETA_HIGH,
                )
                day_gates, other_gates = classify_gates(gates, tokens)

                rec = dict(
                    day   =gate_stats(day_gates),
                    other =gate_stats(other_gates),
                    n_total_gates=len(gates),
                    n_tokens     =len(tokens),
                )
                results[size][step][text_name] = rec

                print(f"    {text_name:10s}  total_gates={len(gates)}")
                print_stats_row("day",   rec["day"])
                print_stats_row("other", rec["other"])

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ── Summary table ─────────────────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("SUMMARY — day-token gate character across checkpoints")

    for text_name in args.texts:
        print(f"\n  Text: {text_name}")
        col_w = 8
        header = (f"  {'metric':18s}"
                  + "".join(f"  {sz+'/'+st:>{col_w+4}s}"
                             for sz in args.sizes
                             for st in args.steps
                             if st in results.get(sz, {})))
        print(header)
        for key, label in [
            ("H_peak_mean",        "H_peak"),
            ("deadlock_frac",      "deadlock"),
            ("contested_frac",     "contested"),
            ("decided_frac",       "decided"),
            ("margin_mean",        "margin"),
            ("varentropy_mean",    "varentropy"),
            ("T1_frac",            "T1_frac"),
            ("T2_frac",            "T2_frac"),
            ("committed_run_mean", "crun_mean"),
        ]:
            row = f"  {label:18s}"
            for sz in args.sizes:
                for st in args.steps:
                    val = (results.get(sz, {}).get(st, {})
                                  .get(text_name, {}).get("day", {}).get(key, _NAN))
                    row += f"  {val:{col_w+4}.3f}"
            print(row)

    # ── Content-specificity ratio ──────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("CONTENT-SPECIFICITY — Δmargin_day (step4000 → step143000)")
    print(f"  {'size':8s}  {'Δmargin_meeting':>16s}  {'Δmargin_topology':>16s}  {'ratio':>8s}")

    for sz in args.sizes:
        r = results.get(sz, {})
        def mg(text, step):
            return (r.get(step, {}).get(text, {})
                     .get("day", {}).get("margin_mean", _NAN))
        dm = mg("meeting",  "step143000") - mg("meeting",  "step4000")
        dt = mg("topology", "step143000") - mg("topology", "step4000")
        ratio = dm / dt if (not np.isnan(dt) and abs(dt) > 1e-6) else _NAN
        print(f"  {sz:8s}  {dm:16.3f}  {dt:16.3f}  {ratio:8.3f}")

    # ── Prediction verdicts ────────────────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("PREDICTION VERDICTS")
    print()

    def ds(size, step, text="meeting"):
        return results.get(size, {}).get(step, {}).get(text, {}).get("day", {})

    d160_4k  = ds("160m", "step4000")
    d160_143 = ds("160m", "step143000")
    d70_1k   = ds("70m",  "step1000")
    d70_4k   = ds("70m",  "step4000")
    d70_143  = ds("70m",  "step143000")

    # H1: 160M meeting step4000 — deadlock_frac_day > 0.6
    h1_val = d160_4k.get("deadlock_frac", _NAN)
    verdict(h1_val > 0.6,
            "H1  160M meeting step4000: deadlock_frac_day > 0.6",
            detail=f"deadlock={h1_val:.3f}")

    # H2: 160M meeting step143000 — deadlock_frac_day < 0.4
    h2_val = d160_143.get("deadlock_frac", _NAN)
    verdict(h2_val < 0.4,
            "H2  160M meeting step143000: deadlock_frac_day < 0.4",
            detail=f"deadlock={h2_val:.3f}")

    # H3: 160M meeting — margin_mean_day increases step4000→step143000
    h3a = d160_4k.get("margin_mean", _NAN)
    h3b = d160_143.get("margin_mean", _NAN)
    verdict(h3b > h3a,
            "H3  160M meeting: margin_mean_day increases step4000→step143000",
            detail=f"step4000={h3a:.3f}  step143000={h3b:.3f}")

    # H4: 160M meeting — T2_frac_day increases step4000→step143000
    h4a = d160_4k.get("T2_frac", _NAN)
    h4b = d160_143.get("T2_frac", _NAN)
    verdict(h4b > h4a,
            "H4  160M meeting: T2_frac_day increases step4000→step143000",
            detail=f"step4000={h4a:.3f}  step143000={h4b:.3f}")

    # H5: 70M meeting — deadlock_frac_day > 0.5 at all steps
    dead_70 = {st: ds("70m", st).get("deadlock_frac", _NAN)
               for st in ["step1000", "step4000", "step143000"]}
    h5 = all(v > 0.5 for v in dead_70.values() if not np.isnan(v))
    verdict(h5,
            "H5  70M meeting: deadlock_frac_day > 0.5 at all checkpoints",
            detail="  ".join(f"{st}={v:.3f}" for st, v in dead_70.items()))

    # H6: content-specificity ratio > 1.5 for 160M, ≈1 for 70M
    r160 = results.get("160m", {})
    r70  = results.get("70m",  {})
    def _ratio(r):
        dm = (r.get("step143000", {}).get("meeting",  {}).get("day", {}).get("margin_mean", _NAN)
            - r.get("step4000",   {}).get("meeting",  {}).get("day", {}).get("margin_mean", _NAN))
        dt = (r.get("step143000", {}).get("topology", {}).get("day", {}).get("margin_mean", _NAN)
            - r.get("step4000",   {}).get("topology", {}).get("day", {}).get("margin_mean", _NAN))
        return dm / dt if (not np.isnan(dt) and abs(dt) > 1e-6) else _NAN
    ratio160 = _ratio(r160)
    ratio70  = _ratio(r70)
    verdict(ratio160 > 1.5 and (np.isnan(ratio70) or ratio70 < 1.3),
            "H6  content-specificity ratio > 1.5 for 160M, ≈1 for 70M",
            detail=f"160M={ratio160:.3f}  70M={ratio70:.3f}")

    # ── Save ──────────────────────────────────────────────────────────────────

    if not args.no_save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        def _serial(obj):
            if isinstance(obj, dict):         return {str(k): _serial(v) for k, v in obj.items()}
            if isinstance(obj, list):         return [_serial(v) for v in obj]
            if isinstance(obj, np.integer):   return int(obj)
            if isinstance(obj, np.floating):  return float(obj)
            if isinstance(obj, np.ndarray):   return obj.tolist()
            return obj

        payload = dict(
            results=results,
            meta=dict(
                sizes=args.sizes,
                steps=args.steps,
                texts=args.texts,
                THETA_GATE=float(THETA_GATE),
                THETA_PROM=float(THETA_PROM),
                THETA_LOW=float(THETA_LOW),
                THETA_HIGH=float(THETA_HIGH),
            ),
        )
        out_path = OUT_DIR / "gate_character.json"
        with open(out_path, "w") as f:
            json.dump(_serial(payload), f, indent=2)
        print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
