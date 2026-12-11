#!/usr/bin/env python3
"""
probe_sweep.py — Exp 41c: diagnostic probe sweep across training checkpoints.

Four probes × 4 model sizes × 9 training checkpoints. Each probe tests a different
kind of pattern: arithmetic rule, symbolic encoding, factual retrieval, reasoning chain.

Probes
------
skip7    : Same template as seqA/seqB but +7 increments (rule harder than +1).
           "State is 0. Incrementing to 7. State is 7. Incrementing to 14. ..."
           Hard positions: result number tokens (7, 14, ..., 105).

roman    : Same template, Roman numeral values.
           "State is I. Incrementing to II. ... State is XIV. Incrementing to XV."
           Hard positions: numeral tokens (II, III, IV, ..., XV).
           First subtractive notation at III→IV = analogue of depth-1 carry.

capitals : Fixed factual template, variable difficulty city tokens.
           "The capital of France is Paris. ..."
           Hard positions: city name tokens (Paris, Berlin, ..., Dublin).
           Difficulty gradient: Paris < Stockholm < Copenhagen.

topology : Free-form reasoning text, enumerated structure.
           "The shape of a ball differs from a donut in the following aspects:
            1. Topology ... 2. Euler characteristic ... 3. Genus ..."
           Hard positions: key content tokens (2, 0, 1, genus, trivial, etc.).
           Tests rule-free, memorisation-dependent percolation.

Key question: do all four show the same two-stage percolation structure as the
counting sequences? Or does the character of the pattern (rule vs. memory) change
the timing, sharpness, or size-threshold of the transition?

Usage (from 41_percolation/):
    python3 probe_sweep.py --device cuda
    python3 probe_sweep.py --device cuda --sizes 70m 160m
    python3 probe_sweep.py --device cuda --sizes 70m --steps step1000 step4000 step143000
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
EXP_DIR = HERE.parent
OUT_DIR = HERE / "results"

sys.path.insert(0, str(EXP_DIR / "31_tooling_overhaul"))
from lib32 import detect_gates, span_stats, THETA_GATE, THETA_PROM

CKPT_BASE = EXP_DIR / "32_strata_gates" / "checkpoints"

MODEL_SIZES = {
    "14m":  "pythia-14m",
    "31m":  "pythia-31m",
    "70m":  "pythia-70m",
    "160m": "pythia-160m",
}

CHECKPOINTS = [
    "step0", "step64", "step128", "step256", "step512",
    "step1000", "step2000", "step4000", "step143000",
]

TRACE_STEPS = ["step512", "step1000", "step4000", "step143000"]

# ── Probe definitions ─────────────────────────────────────────────────────────

PROBES = {
    "skip7": {
        "label": "Skip-count +7  (same template, harder rule)",
        "text": (
            "State is 0. Incrementing to 7.\n"
            "State is 7. Incrementing to 14.\n"
            "State is 14. Incrementing to 21.\n"
            "State is 21. Incrementing to 28.\n"
            "State is 28. Incrementing to 35.\n"
            "State is 35. Incrementing to 42.\n"
            "State is 42. Incrementing to 49.\n"
            "State is 49. Incrementing to 56.\n"
            "State is 56. Incrementing to 63.\n"
            "State is 63. Incrementing to 70.\n"
            "State is 70. Incrementing to 77.\n"
            "State is 77. Incrementing to 84.\n"
            "State is 84. Incrementing to 91.\n"
            "State is 91. Incrementing to 98.\n"
            "State is 98. Incrementing to 105."
        ),
        # Hard tokens: result numbers after each "Incrementing to"
        # These are the tokens where the model needs the +7 arithmetic rule.
        # 98→105 is the only digit-width change (2→3 digits) — the "structural carry".
        "hard_substrings": [" 7", " 14", " 21", " 28", " 35", " 42", " 49",
                            " 56", " 63", " 70", " 77", " 84", " 91", " 98", " 105"],
        "structural_hard": [" 105"],   # the 2→3 digit transition
    },

    "roman": {
        "label": "Roman numerals  (same template, symbolic encoding)",
        "text": (
            "State is I. Incrementing to II.\n"
            "State is II. Incrementing to III.\n"
            "State is III. Incrementing to IV.\n"
            "State is IV. Incrementing to V.\n"
            "State is V. Incrementing to VI.\n"
            "State is VI. Incrementing to VII.\n"
            "State is VII. Incrementing to VIII.\n"
            "State is VIII. Incrementing to IX.\n"
            "State is IX. Incrementing to X.\n"
            "State is X. Incrementing to XI.\n"
            "State is XI. Incrementing to XII.\n"
            "State is XII. Incrementing to XIII.\n"
            "State is XIII. Incrementing to XIV.\n"
            "State is XIV. Incrementing to XV."
        ),
        # Hard tokens: Roman numeral tokens after "Incrementing to"
        # First subtractive notation: III→IV (i.e., " IV" is the analogue of the depth-1 carry)
        # Also IX, XIV (IX-type)
        "hard_substrings": [" II", " III", " IV", " V", " VI", " VII", " VIII",
                            " IX", " X", " XI", " XII", " XIII", " XIV", " XV"],
        "structural_hard": [" IV", " IX", " XIV"],  # subtractive notation positions
    },

    "capitals": {
        "label": "Capitals  (factual retrieval, variable difficulty)",
        "text": (
            "The capital of France is Paris.\n"
            "The capital of Germany is Berlin.\n"
            "The capital of Italy is Rome.\n"
            "The capital of Japan is Tokyo.\n"
            "The capital of Spain is Madrid.\n"
            "The capital of Portugal is Lisbon.\n"
            "The capital of Greece is Athens.\n"
            "The capital of Poland is Warsaw.\n"
            "The capital of Sweden is Stockholm.\n"
            "The capital of Norway is Oslo.\n"
            "The capital of Finland is Helsinki.\n"
            "The capital of Denmark is Copenhagen.\n"
            "The capital of Austria is Vienna.\n"
            "The capital of Switzerland is Bern.\n"
            "The capital of Ireland is Dublin."
        ),
        # Hard tokens: city name tokens — difficulty increases toward end of list.
        # The template ("The capital of X is Y.") should become transparent;
        # the city tokens retain residual uncertainty proportional to training frequency.
        "hard_substrings": [" Paris", " Berlin", " Rome", " Tokyo", " Madrid",
                            " Lisbon", " Athens", " Warsaw", " Stockholm", " Oslo",
                            " Helsinki", " Copenhagen", " Vienna", " Bern", " Dublin"],
        "structural_hard": [" Copenhagen", " Helsinki", " Bern"],  # less common
    },

    "topology": {
        "label": "Topology  (free-form reasoning, memory-dependent)",
        "text": (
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
        ),
        # Hard tokens: numeric claims and key content words.
        # Template tokens ("differs from", "in the following aspects") should compress;
        # content tokens (2, 0, genus, trivial) depend on memorisation of topology text.
        "hard_substrings": [" 2", " 0", " 1", " genus", " trivial", " connected",
                            " Euler", " torus", " sphere", " holes", " hole"],
        "structural_hard": [" 2", " 0", " 1", " trivial"],  # numeric claims
    },
}


# ── Teacher-forced H trace ────────────────────────────────────────────────────

@torch.no_grad()
def teacher_forced_h(text: str, model, tokenizer, device) -> tuple:
    """
    Compute per-token surprisal H[t] = -log P(token_t+1 | tokens_0..t).
    Returns (H_array, token_ids, token_strings).
    """
    ids = tokenizer(text)["input_ids"]
    id_tensor = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    logits = model(id_tensor).logits[0].float()
    lp = F.log_softmax(logits, dim=-1)
    n = len(ids)
    H = np.zeros(n)
    for t in range(n - 1):
        H[t] = float(-lp[t, ids[t + 1]])
    tokens = tokenizer.convert_ids_to_tokens(ids)
    return H, ids, tokens


# ── Hard position finder ──────────────────────────────────────────────────────

def find_hard_positions(tokens: list, hard_substrings: list) -> list:
    """
    Return token indices where the decoded token matches any hard substring.
    Matches on the cleaned token (Ġ→space, case-insensitive prefix match).
    Each hard substring should match at most one position per occurrence.
    """
    positions = []
    for i, tok in enumerate(tokens):
        clean = tok.replace('Ġ', ' ').replace('Ċ', '\n').replace('▁', ' ')
        for hs in hard_substrings:
            if clean == hs or clean.startswith(hs):
                positions.append(i - 1)   # H[i-1] = surprisal AT token i
                break
    return positions


# ── Token trace display ───────────────────────────────────────────────────────

def print_token_trace(probe_name: str, probe: dict,
                      trace_records: list,   # [(step, H, tokens)]
                      n_show: int = 60):
    """Print token-level H comparison for the first n_show tokens."""
    if not trace_records:
        return

    steps   = [s for s, _, _ in trace_records]
    _, _, tokens = trace_records[0]
    text = probe["text"]
    hard_subs = set(probe["hard_substrings"])
    struct_subs = set(probe.get("structural_hard", []))

    col_w = 11
    print(f"\n  Token trace — {probe['label']}")
    print(f"  (● = H ≥ {THETA_GATE}, ★ = structural hard position)")
    hdr = f"  {'t':>4}  {'token':>14}  " + "  ".join(f"{s:>{col_w}}" for s in steps)
    print(hdr)
    print(f"  {'-'*4}  {'-'*14}  " + "  ".join('-'*col_w for _ in steps))

    for t in range(min(n_show, len(tokens) - 1)):
        tok = tokens[t + 1]  # H[t] = surprisal at token[t+1]
        clean = tok.replace('Ġ', ' ').replace('Ċ', '↵').replace('▁', ' ')
        is_hard   = any(clean == hs or clean.startswith(hs) for hs in hard_subs)
        is_struct = any(clean == hs or clean.startswith(hs) for hs in struct_subs)
        marker = "★" if is_struct else ("·" if is_hard else " ")
        row = f"  {t:>4}  {repr(clean):>14}  "
        for _, H, _ in trace_records:
            h = float(H[t]) if t < len(H) else float('nan')
            gate = "●" if h >= THETA_GATE else " "
            row += f"{gate}{h:8.3f}   "
        print(row + marker)


# ── Per-probe analysis ────────────────────────────────────────────────────────

def analyse_probe(probe: dict, H: np.ndarray, tokens: list) -> dict:
    """Compute gate stats, span stats, and H at hard positions."""
    n = len(H)
    gates = detect_gates(H, margin=None, varentropy=None,
                         theta_gate=THETA_GATE, theta_prom=THETA_PROM)
    sp = span_stats(gates, n)

    hard_pos = find_hard_positions(tokens, probe["hard_substrings"])
    struct_pos = find_hard_positions(tokens, probe.get("structural_hard", []))

    h_hard   = [float(H[p]) for p in hard_pos   if 0 <= p < n]
    h_struct = [float(H[p]) for p in struct_pos if 0 <= p < n]

    return {
        "n_tokens": n,
        "n_gates": len(gates),
        "gate_density": sp["gate_density"],
        "span_median": sp["median"],
        "long_span_frac": sp["long_span_frac"],
        "token_clock_frac": sp["token_clock_frac"],
        "h_hard_mean":   float(np.mean(h_hard))   if h_hard   else float('nan'),
        "h_hard_max":    float(np.max(h_hard))     if h_hard   else float('nan'),
        "h_struct_mean": float(np.mean(h_struct)) if h_struct else float('nan'),
        "h_struct_max":  float(np.max(h_struct))  if h_struct else float('nan'),
        "n_hard": len(hard_pos),
        "n_struct": len(struct_pos),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',  default=None)
    parser.add_argument('--sizes',   nargs='+', default=['70m'],
                        choices=list(MODEL_SIZES.keys()))
    parser.add_argument('--steps',   nargs='+', default=None)
    parser.add_argument('--probes',  nargs='+', default=list(PROBES.keys()),
                        choices=list(PROBES.keys()))
    parser.add_argument('--no-save', action='store_true')
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    steps_to_run = args.steps if args.steps else CHECKPOINTS
    probes_to_run = {k: PROBES[k] for k in args.probes}

    print(f"Device: {device}  sizes={args.sizes}  probes={list(probes_to_run)}", flush=True)

    # Results: {size: {step: {probe: analysis_dict}}}
    all_results = {}
    # Traces for token-level display: {size: {probe: [(step, H, tokens)]}}
    all_traces  = {sz: {p: [] for p in probes_to_run} for sz in args.sizes}

    for size in args.sizes:
        ckpt_root = CKPT_BASE / MODEL_SIZES[size]
        all_results[size] = {}
        print(f"\n{'#'*60}", flush=True)
        print(f"Model: {MODEL_SIZES[size]}", flush=True)

        for step in steps_to_run:
            ckpt_path = ckpt_root / step
            if not ckpt_path.exists():
                print(f"  Skipping {step} — not on disk", flush=True)
                continue

            print(f"\n  {step}", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
            dtype = torch.float16 if device.type == 'cuda' else torch.float32
            model = GPTNeoXForCausalLM.from_pretrained(
                str(ckpt_path), torch_dtype=dtype
            ).eval().to(device)

            all_results[size][step] = {}

            for probe_name, probe in probes_to_run.items():
                H, ids, tokens = teacher_forced_h(probe["text"], model, tokenizer, device)
                rec = analyse_probe(probe, H, tokens)
                all_results[size][step][probe_name] = rec

                # Store trace for display
                if step in TRACE_STEPS:
                    all_traces[size][probe_name].append((step, H.copy(), tokens))

                print(f"    {probe_name:10s}  gd={rec['gate_density']:5.2f}/100t  "
                      f"lf={rec['long_span_frac']:.3f}  "
                      f"h_hard={rec['h_hard_mean']:6.3f}  "
                      f"h_struct={rec['h_struct_mean']:6.3f}", flush=True)

            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    # ── Summary tables ────────────────────────────────────────────────────────

    for probe_name, probe in probes_to_run.items():
        print(f"\n{'='*80}")
        print(f"PROBE: {probe['label']}")
        print(f"\n  gate_density × step × size:")
        print(f"  {'step':12s}" + "".join(f"  {sz:>8s}" for sz in args.sizes))
        print(f"  {'-'*12}" + "  " + "  ".join("-"*8 for _ in args.sizes))
        for step in steps_to_run:
            row = f"  {step:12s}"
            for sz in args.sizes:
                gd = all_results.get(sz, {}).get(step, {}).get(probe_name, {}).get('gate_density', float('nan'))
                row += f"  {gd:8.2f}"
            print(row)

        print(f"\n  h_struct_mean (hard content tokens) × step × size:")
        print(f"  {'step':12s}" + "".join(f"  {sz:>8s}" for sz in args.sizes))
        print(f"  {'-'*12}" + "  " + "  ".join("-"*8 for _ in args.sizes))
        for step in steps_to_run:
            row = f"  {step:12s}"
            for sz in args.sizes:
                h = all_results.get(sz, {}).get(step, {}).get(probe_name, {}).get('h_struct_mean', float('nan'))
                row += f"  {h:8.3f}"
            print(row)

    # ── Token traces ──────────────────────────────────────────────────────────

    for sz in args.sizes:
        print(f"\n{'='*80}")
        print(f"TOKEN TRACES — {MODEL_SIZES[sz]}")
        for probe_name, probe in probes_to_run.items():
            traces = all_traces[sz][probe_name]
            if traces:
                print_token_trace(probe_name, probe, traces)

    # ── Save ──────────────────────────────────────────────────────────────────

    if not args.no_save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        def clean(obj):
            if isinstance(obj, dict):  return {k: clean(v) for k, v in obj.items()}
            if isinstance(obj, list):  return [clean(v) for v in obj]
            if isinstance(obj, (np.integer,)): return int(obj)
            if isinstance(obj, (np.floating,)): return float(obj)
            if isinstance(obj, np.ndarray): return obj.tolist()
            return obj

        out = OUT_DIR / "probe_sweep.json"
        with open(out, 'w') as f:
            json.dump(clean(all_results), f, indent=2)
        print(f"\nSaved → {out}", flush=True)


if __name__ == '__main__':
    main()
