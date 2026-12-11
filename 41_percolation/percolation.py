#!/usr/bin/env python3
"""
percolation.py — Experiment 41: span structure × training checkpoint.

The original conjecture ("coherent spans dense enough for the full arc of reasoning")
turned out to have the causality inverted. The experiment revealed two distinct
percolation events, not one:

  SEMANTIC percolation (step512→1000): the model discovers solutions via induction
  circuit formation. Template tokens go near-zero H; committed_run activates for
  depth-1/2 carries; clock_frac begins dropping. Solutions become accessible, but
  without geometric shortcuts. This is the "brute-force" onset.

  GEOMETRIC/SPAN percolation (step2000→4000): the model builds efficient geometry
  around solutions it already found — the L0 crease completes (Exp 35: largest LID
  drop window), gate density collapses, long spans emerge. Dense coherent spans are
  a CONSEQUENCE of solved patterns being efficiently encoded, not a prerequisite for
  finding them. The fold is optimisation toward already-identified solutions.

The original conjecture described the geometric percolation but attributed causal
priority to it. The actual causal order: semantic first, geometric follows.

H_first at 999→1000 is non-monotone: peaks at step1000 (10.57 > step0's 10.06).
As the template is learned, the unsolved carry stands out harder — more knowledge
of the neighbourhood, more visible the gap. Direct fingerprint of partial semantic
percolation: context has percolated, the carry itself has not.

Depth-3 at 70M never semantically percolates (H_first stays ~5 at step143000). Only
patterns that semantically percolated can geometrically percolate — depth-3 contributes
no long spans because no solution exists to encode.

Instrument: lib32 detect_gates + span_stats across 9 Pythia-70M checkpoints.
Sequences: seqA (depth-1/2, 0→150) and seqB (depth-3, 900→1020).

Pre-registered predictions (all falsified — the two-stage picture was the finding):
  P41_1: gate_density on seqB drops sharply in step512→1000 window
  P41_2: long_span_frac on seqB rises sharply in step512→1000 window
  P41_3: seqB span transition co-localised with Exp 35 induction rise (step512→1000)
  P41_4: seqA transition precedes seqB (depth-1/2 percolates earlier than depth-3)
  P41_5: At step0, token_clock_frac ≈ 1.0 (random-noise H, all spans at floor)
  P41_6: H_first at 999→1000 drops in same window as span transition

Exp 35 reference (Pythia-70M induction score):
  step64:   +0.0003  (no induction)
  step128:  +0.0011  (no induction)
  step256:  +0.0153  (no induction)
  step512:  +0.0763  (no induction, <1 nat threshold)
  step1000: +9.450   (induction present — abrupt jump) ← semantic percolation
  step1000→4000:     L0 LID cliff ← geometric percolation follows

Usage (from 41_percolation/, CUDA required):
    python3 percolation.py --device cuda
    python3 percolation.py --device cuda --ckpt-dir <path>  # override checkpoint root
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

# ── Path setup ────────────────────────────────────────────────────────────────

HERE     = Path(__file__).parent
EXP_DIR  = HERE.parent
OUT_DIR  = HERE / "results"

sys.path.insert(0, str(EXP_DIR / "31_tooling_overhaul"))
sys.path.insert(0, str(EXP_DIR / "36_carry_tree"))
sys.path.insert(0, str(EXP_DIR / "40_burst_order"))

from lib32 import detect_gates, span_stats, detect_bursts, burst_summary
from lib32 import THETA_GATE, THETA_PROM, BURST_WINDOW
from carry_tree import run_teacher_forced, SEQUENCES, build_positions, count_text, fmt
from burst_order import find_carry_pos, analyse_window

CKPT_BASE = EXP_DIR / "32_strata_gates" / "checkpoints"
CKPT_ROOT = CKPT_BASE / "pythia-70m"   # default; overridden by --sizes / --ckpt-dir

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

# Induction scores from Exp 35 (for P41_3 verdict)
EXP35_INDUCTION = {
    "step0":      -0.0001,
    "step64":     +0.0003,
    "step128":    +0.0011,
    "step256":    +0.0153,
    "step512":    +0.0763,
    "step1000":   +9.450,
    "step2000":   +10.862,
    "step4000":   +10.554,
    "step143000": +5.751,
}
INDUCTION_THRESHOLD = 1.0   # nats — Exp 35 threshold for "induction present"

# Checkpoints for which we keep the full seqB H trace (for token-level comparison)
# Ordered: before-semantic, after-semantic, after-geometric, fully-trained
TRACE_STEPS = ["step512", "step1000", "step4000", "step143000"]


# ── Per-checkpoint analysis ───────────────────────────────────────────────────

@torch.no_grad()
def analyse_checkpoint(ckpt_path: Path, device: torch.device) -> dict:
    """
    Load model from ckpt_path, run teacher-forced on seqA and seqB,
    compute span statistics and behavioral signals.
    Returns a dict with all measurements for this checkpoint.
    """
    step = ckpt_path.name
    print(f"\n{'='*60}", flush=True)
    print(f"Checkpoint: {step}  ({ckpt_path})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
    dtype = torch.float16 if device.type == 'cuda' else torch.float32
    model = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt_path), torch_dtype=dtype
    ).eval().to(device)

    result = {'step': step, 'sequences': {}}

    for seq_cfg in SEQUENCES:
        name = seq_cfg['name']
        print(f"\n  {name}  ({seq_cfg['start']}→{seq_cfg['end']})", flush=True)

        tf = run_teacher_forced(seq_cfg, model, tokenizer, device)
        H = np.array(tf['H'], dtype=float)
        n_tokens = len(H)

        # ── Global span structure ──────────────────────────────────────────
        gates = detect_gates(H, margin=None, varentropy=None,
                             theta_gate=THETA_GATE, theta_prom=THETA_PROM)
        sp = span_stats(gates, n_tokens)
        bursts = detect_bursts(gates, H)
        bsum = burst_summary(bursts, len(gates))

        print(f"    gates={len(gates)}  gate_density={sp['gate_density']:.2f}/100t"
              f"  span_median={sp['median']:.1f}  long_frac={sp['long_span_frac']:.3f}"
              f"  clock_frac={sp['token_clock_frac']:.3f}", flush=True)

        # ── Behavioral: structural carry signals ───────────────────────────
        structural = [c for c in tf['carry_details'] if c['type'] == 'structural']
        carry_records = []
        for carry in structural:
            depth    = carry['depth']
            h_first  = carry['H_first']
            n_val    = carry['n']
            comm_run = carry['committed_run']
            app_w    = carry['approach_width']

            # Burst structure at carry (only if gate is detectable)
            burst_rec = None
            if h_first >= THETA_GATE:
                carry_pos = find_carry_pos(H, h_first)
                burst_rec = analyse_window(H, carry_pos)

            carry_records.append({
                'n': n_val, 'depth': depth,
                'H_first': h_first,
                'committed_run': comm_run,
                'approach_width': app_w,
                'burst': burst_rec,
            })
            print(f"    carry n={n_val} depth={depth}  H_first={h_first:.4f}"
                  f"  committed={comm_run}  approach={app_w}", flush=True)

        seq_rec = {
            'n_tokens': n_tokens,
            'n_gates': len(gates),
            'gate_density': sp['gate_density'],
            'span_median': sp['median'],
            'span_mean': sp['mean'],
            'span_p95': sp['p95'],
            'long_span_frac': sp['long_span_frac'],
            'token_clock_frac': sp['token_clock_frac'],
            'burst_gate_frac': bsum['burst_gate_frac'],
            'mean_intra_gap': bsum['mean_intra_gap'],
            'carries': carry_records,
        }
        # Keep full H trace for token-level comparison (not written to JSON)
        if name == 'seqB' and step in set(TRACE_STEPS):
            seq_rec['_H_trace'] = H
        result['sequences'][name] = seq_rec

    # Unload model
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return result


# ── Token-level H trace comparison ───────────────────────────────────────────

def token_trace_comparison(ckpt_root: Path, trace_steps: list,
                           seq_cfg: dict, all_results: list):
    """
    Print token-level H traces around two anchor positions in seqB:
      1. Minor carry n=949→950: a gate that VANISHES after geometric percolation
      2. Structural carry n=999→1000: a gate that PERSISTS at all stages

    The token surface is identical across checkpoints. The H profile shows what
    the geometric percolation actually does: makes plain template tokens transparent
    (H → 0), leaving only structurally unresolved events as gates.

    trace_steps: list of step names to compare, e.g. ['step512','step1000','step4000','step143000']
    all_results: the full results list from main() (used to retrieve saved H traces)
    """
    # Load tokenizer once — same across all Pythia checkpoints
    tok_path = ckpt_root / "step143000"
    if not tok_path.exists():
        print("  token_trace: step143000 not found, skipping")
        return
    tokenizer = AutoTokenizer.from_pretrained(str(tok_path))

    # Tokenise the full seqB sequence and build carry map
    full_ids, carry_map = build_positions(seq_cfg['start'], seq_cfg['end'], tokenizer)

    # Collect H traces for the requested steps (in order)
    step_to_H = {}
    for rec in all_results:
        step = rec['step']
        if step in trace_steps:
            H = rec['sequences'].get('seqB', {}).get('_H_trace')
            if H is not None:
                step_to_H[step] = np.asarray(H, dtype=float)

    available = [s for s in trace_steps if s in step_to_H]
    if not available:
        print("  token_trace: no H traces available (run with trace steps included)")
        return

    # Locate anchor carries
    minor_pos  = next((p for p, cm in sorted(carry_map.items()) if cm['n'] == 949),  None)
    struct_pos = next((p for p, cm in sorted(carry_map.items()) if cm['n'] == 999),  None)

    def tok_display(tid):
        """Convert token id to readable string."""
        s = tokenizer.convert_ids_to_tokens([tid])[0]
        return (s.replace('Ġ', '·')   # word-initial space → ·
                 .replace('Ċ', '↵')   # newline
                 .replace('▁', '·'))  # SentencePiece space variant

    def print_window(focus_pos, label, pre=6, post=20):
        if focus_pos is None:
            print(f"  (carry position not found: {label})")
            return
        win_start = max(0, focus_pos - pre)
        win_end   = min(len(full_ids) - 1, focus_pos + post)

        col_w = 11
        print(f"\n  {label}")
        print(f"  (● = H ≥ {THETA_GATE} nats, ← = carry token predicted here)")
        header = f"  {'pos':>4}  {'token':>12}  "
        header += "  ".join(f"{s:>{col_w}}" for s in available)
        print(header)
        print(f"  {'':>4}  {'':>12}  " + "  ".join('-' * col_w for _ in available))

        for t in range(win_start, win_end):
            if t + 1 >= len(full_ids):
                break
            td = tok_display(full_ids[t + 1])
            suffix = "  ←" if t == focus_pos else ""
            row = f"  {t:>4}  {td:>12}  "
            for step in available:
                H = step_to_H[step]
                h = float(H[t]) if t < len(H) else float('nan')
                gate = "●" if h >= THETA_GATE else " "
                row += f"{gate}{h:8.3f}   "
            print(row + suffix)

    print(f"\n{'='*80}")
    print("TOKEN-LEVEL H TRACE COMPARISON — seqB")
    print(f"  Same token surface; different H landscape at each training stage.")
    print(f"  Semantic percolation (step1000): solutions found, many plain tokens still gates.")
    print(f"  Geometric percolation (step4000): fold built, plain-text gates collapse to ~0.")

    if minor_pos is not None:
        print_window(
            minor_pos,
            "MINOR CARRY n=949→950",
            pre=4, post=22,
        )
        print(f"\n  Reading: TEMPLATE tokens (·Incre, ing, ·to, State, ·is, ., ↵) collapse")
        print(f"  to near-zero by step4000. NUMBER tokens (·950, 51) remain gates throughout,")
        print(f"  with H decreasing but not disappearing. The geometric percolation makes")
        print(f"  the TEMPLATE transparent; number tokens retain uncertainty from training freq.")

    if struct_pos is not None:
        print_window(
            struct_pos,
            "STRUCTURAL CARRY n=999→1000  — same template collapse, but carry token stays HIGH",
            pre=4, post=14,
        )
        print(f"\n  Reading: Template tokens collapse identically to the minor carry case.")
        print(f"  ·1000 at step1000 is HIGHER than step512 (non-monotone: more template context")
        print(f"  = more surprise at the unresolved carry). Remains ~5 nats at step143000.")
        print(f"  ·1001 tokens (·100, 1) also stay elevated — the carry propagates uncertainty.")
        print(f"  The fold cannot build a shortcut here because no solution was ever found.")


# ── Cross-size comparison ─────────────────────────────────────────────────────

def cross_size_table(size_results: dict):
    """
    Print and return a cross-size comparison table: gate_density and long_span_frac
    for seqB at each checkpoint, for all sizes that have results.

    size_results: {size_tag: list_of_checkpoint_result_dicts}
    """
    sizes = list(size_results.keys())
    # Collect the union of steps across all sizes
    all_steps = []
    seen = set()
    for recs in size_results.values():
        for r in recs:
            if r['step'] not in seen:
                all_steps.append(r['step'])
                seen.add(r['step'])

    # Build index: (size, step) → result
    idx = {}
    for size, recs in size_results.items():
        for r in recs:
            idx[(size, r['step'])] = r

    print(f"\n{'='*80}")
    print("CROSS-SIZE PERCOLATION TABLE — seqB gate_density / long_span_frac%")
    print(f"  (geometric percolation = gate_density collapses, long_span_frac rises)")

    col_w = 12
    header = f"  {'step':12s}"
    for sz in sizes:
        header += f"  {sz:>{col_w}}"
    print(f"\n{header}")
    print(f"  {'':12s}" + "  " + "  ".join(f"{'gd / lf%':>{col_w}}" for _ in sizes))
    print(f"  {'-'*12}" + "  " + "  ".join('-'*col_w for _ in sizes))

    transition_steps = {}   # size → step where gate_density first drops >50% of max
    for step in all_steps:
        row = f"  {step:12s}"
        for sz in sizes:
            r = idx.get((sz, step))
            if r is None:
                row += f"  {'—':>{col_w}}"
                continue
            sb = r['sequences'].get('seqB', {})
            gd = sb.get('gate_density', float('nan'))
            lf = sb.get('long_span_frac', float('nan')) * 100
            row += f"  {gd:5.1f}/{lf:5.1f}%"
        print(row)

    # Find transition windows per size
    print(f"\n  Largest gate_density drop (geometric percolation window) per size:")
    combined = {}
    for sz in sizes:
        recs = size_results[sz]
        steps = [r['step'] for r in recs]
        gd_vals = [r['sequences'].get('seqB', {}).get('gate_density', float('nan'))
                   for r in recs]
        best_i, best_d = 0, 0
        for i in range(len(gd_vals) - 1):
            if np.isfinite(gd_vals[i]) and np.isfinite(gd_vals[i+1]):
                d = gd_vals[i] - gd_vals[i+1]
                if d > best_d:
                    best_d = d
                    best_i = i
        window = f"{steps[best_i]}→{steps[best_i+1]}" if gd_vals else "n/a"
        gd_final = gd_vals[-1] if gd_vals else float('nan')
        print(f"    {sz:6s}: {window}  (Δ={best_d:.2f})  "
              f"step143000 gd={gd_final:.2f}")
        combined[sz] = {'transition_window': window, 'delta': best_d,
                        'gd_final': gd_final}

    # P41x verdicts
    print(f"\n  P41x_1: gate_density at step143000 decreases with size?")
    gd_finals = [(sz, combined[sz]['gd_final']) for sz in sizes
                 if np.isfinite(combined[sz]['gd_final'])]
    if len(gd_finals) >= 2:
        order_ok = all(gd_finals[i][1] >= gd_finals[i+1][1]
                       for i in range(len(gd_finals)-1)
                       if MODEL_SIZES.get(gd_finals[i][0], '') <
                          MODEL_SIZES.get(gd_finals[i+1][0], ''))
        for sz, gd in gd_finals:
            print(f"    {sz}: {gd:.2f}")
        # Check ordering by param count
        size_order = ['14m', '31m', '70m', '160m']
        ordered = [(sz, gd) for sz in size_order for s2, gd in gd_finals if s2 == sz]
        monotone = all(ordered[i][1] >= ordered[i+1][1]
                       for i in range(len(ordered)-1))
        print(f"  {'CONFIRMED' if monotone else 'NOT CONFIRMED'} "
              f"(monotone decrease with size)")

    return combined


# ── Transition detection ──────────────────────────────────────────────────────

def find_transition_window(steps: list, values: list, threshold: float,
                           rising: bool = True) -> str:
    """
    Find the checkpoint window where values first cross threshold.
    Returns a string like "step512→step1000".
    """
    for i in range(len(values) - 1):
        if rising and values[i] < threshold <= values[i + 1]:
            return f"{steps[i]}→{steps[i+1]}"
        if not rising and values[i] >= threshold > values[i + 1]:
            return f"{steps[i]}→{steps[i+1]}"
    return "not_crossed"


# ── Main ──────────────────────────────────────────────────────────────────────

def run_one_size(ckpt_root: Path, steps_to_run: list,
                 device: torch.device) -> list:
    """Run the full checkpoint sweep for one model size. Returns list of result dicts."""
    all_results = []
    for step in steps_to_run:
        ckpt_path = ckpt_root / step
        if not ckpt_path.exists():
            print(f"  Skipping {step} — not on disk", flush=True)
            continue
        rec = analyse_checkpoint(ckpt_path, device)
        all_results.append(rec)
    return all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',   default=None)
    parser.add_argument('--ckpt-dir', default=None,
                        help='Override checkpoint root (single-size mode)')
    parser.add_argument('--sizes',    nargs='+', default=['70m'],
                        choices=list(MODEL_SIZES.keys()),
                        help='Model sizes to run (default: 70m)')
    parser.add_argument('--steps',    nargs='+', default=None,
                        help='Training steps to run (default: all 9)')
    parser.add_argument('--no-save',  action='store_true')
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    print(f"Device: {device}  sizes={args.sizes}", flush=True)

    steps_to_run = args.steps if args.steps else CHECKPOINTS

    # ── Run each requested size ────────────────────────────────────────────────
    size_results = {}   # size_tag → list of result dicts

    for size in args.sizes:
        if args.ckpt_dir and len(args.sizes) == 1:
            ckpt_root = Path(args.ckpt_dir)
        else:
            ckpt_root = CKPT_BASE / MODEL_SIZES[size]

        print(f"\n{'#'*60}", flush=True)
        print(f"Model: {MODEL_SIZES[size]}  ({ckpt_root})", flush=True)

        # Try to load existing results for this size to avoid re-running
        saved_path = OUT_DIR / f"percolation_{size}.json"
        if saved_path.exists() and not steps_to_run != CHECKPOINTS:
            # Only skip re-run if full default checkpoint set was requested
            pass  # always re-run if explicitly called with --sizes

        results = run_one_size(ckpt_root, steps_to_run, device)
        if not results:
            print(f"  No results for {size} — skipping", flush=True)
            continue
        size_results[size] = results

        steps_run = [r['step'] for r in results]

        # ── Per-size percolation table ─────────────────────────────────────────
        print(f"\n\n{'='*90}")
        print(f"PERCOLATION TABLE — {MODEL_SIZES[size]} — span structure × training step")
        print(f"\n{'step':12s}  {'gd_A':>6s}  {'lf_A':>6s}  {'cf_A':>6s}  {'Hd1':>6s}  "
              f"{'Hd2':>6s}  ||  {'gd_B':>6s}  {'lf_B':>6s}  {'cf_B':>6s}  {'Hd3':>6s}  "
              f"{'IND':>7s}")
        print(f"{'':12s}  {'dens':>6s}  {'lng%':>6s}  {'clk%':>6s}  {'H_d1':>6s}  "
              f"{'H_d2':>6s}  ||  {'dens':>6s}  {'lng%':>6s}  {'clk%':>6s}  {'H_d3':>6s}  "
              f"{'score':>7s}")
        print('-' * 90)

        for rec in results:
            step = rec['step']
            ind = EXP35_INDUCTION.get(step, float('nan'))
            ind_marker = '*' if ind >= INDUCTION_THRESHOLD else ' '
            sa = rec['sequences'].get('seqA', {})
            sb = rec['sequences'].get('seqB', {})
            h_d1 = h_d2 = h_d3 = float('nan')
            for c in sa.get('carries', []):
                if c['depth'] == 1: h_d1 = c['H_first']
                if c['depth'] == 2: h_d2 = c['H_first']
            for c in sb.get('carries', []):
                if c['depth'] == 3: h_d3 = c['H_first']
            gd_a = sa.get('gate_density', float('nan'))
            lf_a = sa.get('long_span_frac', float('nan')) * 100
            cf_a = sa.get('token_clock_frac', float('nan')) * 100
            gd_b = sb.get('gate_density', float('nan'))
            lf_b = sb.get('long_span_frac', float('nan')) * 100
            cf_b = sb.get('token_clock_frac', float('nan')) * 100
            print(f"{step:12s}  {gd_a:6.2f}  {lf_a:5.1f}%  {cf_a:5.1f}%  {h_d1:6.3f}  "
                  f"{h_d2:6.3f}  ||  {gd_b:6.2f}  {lf_b:5.1f}%  {cf_b:5.1f}%  {h_d3:6.3f}  "
                  f"{ind:6.3f}{ind_marker}", flush=True)

        # ── Token-level trace for this size ────────────────────────────────────
        seqB_cfg = next(s for s in SEQUENCES if s['name'] == 'seqB')
        token_trace_comparison(
            ckpt_root,
            trace_steps=[s for s in TRACE_STEPS if s in set(steps_run)],
            seq_cfg=seqB_cfg,
            all_results=results,
        )

        # ── Save per-size results ──────────────────────────────────────────────
        if not args.no_save:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            out = OUT_DIR / f"percolation_{size}.json"

            def clean(obj):
                if isinstance(obj, dict):
                    return {k: clean(v) for k, v in obj.items()
                            if not k.startswith('_')}
                if isinstance(obj, list):  return [clean(v) for v in obj]
                if isinstance(obj, (np.integer,)): return int(obj)
                if isinstance(obj, (np.floating,)): return float(obj)
                if isinstance(obj, np.ndarray): return obj.tolist()
                return obj

            saved = clean({
                'size': size, 'model': MODEL_SIZES[size],
                'results': results,
                'meta': {
                    'checkpoints': steps_to_run,
                    'THETA_GATE': THETA_GATE, 'THETA_PROM': THETA_PROM,
                    'BURST_WINDOW': BURST_WINDOW,
                    'induction_threshold': INDUCTION_THRESHOLD,
                    'exp35_induction': EXP35_INDUCTION,
                }
            })
            with open(out, 'w') as f:
                json.dump(saved, f, indent=2)
            print(f"\n  Saved → {out}", flush=True)

    if not size_results:
        print("No results — check checkpoint paths.")
        return

    # ── Cross-size comparison (when multiple sizes were run) ──────────────────
    if len(size_results) > 1:
        cross_size_table(size_results)
        if not args.no_save:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            cs_out = OUT_DIR / "percolation_all_sizes.json"

            def _clean(obj):
                if isinstance(obj, dict):
                    return {k: _clean(v) for k, v in obj.items()
                            if not k.startswith('_')}
                if isinstance(obj, list): return [_clean(v) for v in obj]
                if isinstance(obj, (np.integer,)): return int(obj)
                if isinstance(obj, (np.floating,)): return float(obj)
                if isinstance(obj, np.ndarray): return obj.tolist()
                return obj

            with open(cs_out, 'w') as f:
                json.dump(_clean({'sizes': {sz: r for sz, r in size_results.items()}}),
                          f, indent=2)
            print(f"\nCross-size summary → {cs_out}", flush=True)

    # Use the first (or only) size for the single-size P41 verdicts
    primary_size = args.sizes[0]
    all_results = size_results.get(primary_size, [])
    steps_run = [r['step'] for r in all_results]

    # ── Transition windows (primary size) ────────────────────────────────────

    print(f"\n{'='*90}")
    print("TRANSITION WINDOWS")

    steps_run = [r['step'] for r in all_results]

    for seq_name, seq_label, depth_key in [('seqA', 'seqA (depth-1/2)', 1),
                                            ('seqB', 'seqB (depth-3)',   3)]:
        seq_results = [r['sequences'].get(seq_name, {}) for r in all_results]
        lf_vals = [s.get('long_span_frac', float('nan')) for s in seq_results]
        gd_vals = [s.get('gate_density', float('nan')) for s in seq_results]

        lf_finite = [v for v in lf_vals if not np.isnan(v)]
        gd_finite = [v for v in gd_vals if not np.isnan(v)]

        lf_window = find_transition_window(steps_run, lf_vals, 0.05, rising=True)
        gd_window = find_transition_window(steps_run, gd_vals,
                                           np.nanmax(gd_finite) * 0.5 if gd_finite else 1,
                                           rising=False)

        h_vals = []
        for r in all_results:
            carries = r['sequences'].get(seq_name, {}).get('carries', [])
            match = [c['H_first'] for c in carries if c['depth'] == depth_key]
            h_vals.append(match[0] if match else float('nan'))
        h_finite = [v for v in h_vals if not np.isnan(v)]
        h_window = find_transition_window(steps_run, h_vals,
                                          np.nanmax(h_finite) * 0.5 if h_finite else 1,
                                          rising=False)

        print(f"\n  {seq_label}:")
        print(f"    long_span_frac >5% first at:     {lf_window}")
        print(f"    gate_density drops >50% at:      {gd_window}")
        print(f"    H_first drops >50% at:           {h_window}")

    print(f"\n  Exp 35 induction onset:              step512→step1000")

    # ── P41 verdicts ──────────────────────────────────────────────────────────

    print(f"\n{'='*90}")
    print("PREDICTION VERDICTS")

    def seq_vals(seq_name, key, depth=None):
        out = []
        for r in all_results:
            seq = r['sequences'].get(seq_name, {})
            if depth is None:
                out.append(seq.get(key, float('nan')))
            else:
                carries = seq.get('carries', [])
                match = [c[key] for c in carries if c['depth'] == depth]
                out.append(match[0] if match else float('nan'))
        return out

    def window_of_max_change(steps, vals):
        """Return the step window with the largest absolute change."""
        best_i, best_delta = 0, 0
        for i in range(len(vals) - 1):
            if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]):
                delta = abs(vals[i + 1] - vals[i])
                if delta > best_delta:
                    best_delta = delta
                    best_i = i
        return f"{steps[best_i]}→{steps[best_i+1]}", best_delta

    # P41_1: gate_density on seqB drops sharply in step512→1000
    gd_b_vals = seq_vals('seqB', 'gate_density')
    gd_b_window, gd_b_delta = window_of_max_change(steps_run, gd_b_vals)
    conf_1 = gd_b_window in ('step512→step1000', 'step256→step512')
    print(f"\nP41_1: gate_density on seqB drops sharply in step512→1000 window")
    for s, v in zip(steps_run, gd_b_vals): print(f"  {s}: {v:.2f}")
    print(f"  Largest drop: {gd_b_window} (Δ={gd_b_delta:.2f})")
    print(f"  {'CONFIRMED' if conf_1 else 'NOT CONFIRMED'}")

    # P41_2: long_span_frac on seqB rises sharply in step512→1000
    lf_b_vals = seq_vals('seqB', 'long_span_frac')
    lf_b_window, lf_b_delta = window_of_max_change(steps_run, lf_b_vals)
    conf_2 = lf_b_window in ('step512→step1000', 'step256→step512')
    print(f"\nP41_2: long_span_frac on seqB rises sharply in step512→1000 window")
    for s, v in zip(steps_run, lf_b_vals): print(f"  {s}: {v:.4f}")
    print(f"  Largest rise: {lf_b_window} (Δ={lf_b_delta:.4f})")
    print(f"  {'CONFIRMED' if conf_2 else 'NOT CONFIRMED'}")

    # P41_3: seqB transition co-localised with induction rise (step512→step1000)
    conf_3 = conf_1 and conf_2
    print(f"\nP41_3: seqB span transition co-localised with Exp 35 induction rise")
    print(f"  gate_density largest drop: {gd_b_window}")
    print(f"  long_span_frac largest rise: {lf_b_window}")
    print(f"  Induction onset (Exp 35):  step512→step1000")
    print(f"  {'CONFIRMED' if conf_3 else 'NOT CONFIRMED'}")

    # P41_4: seqA transition precedes seqB
    lf_a_vals = seq_vals('seqA', 'long_span_frac')
    lf_a_window, _ = window_of_max_change(steps_run, lf_a_vals)
    conf_4 = (lf_a_window != lf_b_window and
              steps_run.index(lf_a_window.split('→')[0]) <
              steps_run.index(lf_b_window.split('→')[0]))
    print(f"\nP41_4: seqA transition precedes seqB (depth-1/2 percolates earlier)")
    print(f"  seqA long_span_frac largest rise: {lf_a_window}")
    print(f"  seqB long_span_frac largest rise: {lf_b_window}")
    print(f"  {'CONFIRMED' if conf_4 else 'NOT CONFIRMED'}")

    # P41_5: step0 token_clock_frac ≈ 1.0
    cf_b_step0 = seq_vals('seqB', 'token_clock_frac')[0] if all_results else float('nan')
    conf_5 = np.isfinite(cf_b_step0) and cf_b_step0 > 0.8
    print(f"\nP41_5: At step0, token_clock_frac ≈ 1.0 (random-noise H, no long spans)")
    print(f"  step0 token_clock_frac (seqB): {cf_b_step0:.3f}")
    print(f"  {'CONFIRMED' if conf_5 else 'NOT CONFIRMED'}")

    # P41_6: H_first at 999→1000 drops in same window as span transition
    h_d3_vals = seq_vals('seqB', 'H_first', depth=3)
    h_d3_window, _ = window_of_max_change(steps_run, h_d3_vals)
    conf_6 = h_d3_window == lf_b_window or h_d3_window == gd_b_window
    print(f"\nP41_6: H_first at 999→1000 drops in same window as span transition")
    for s, v in zip(steps_run, h_d3_vals): print(f"  {s}: {v:.4f}")
    print(f"  H_first largest drop: {h_d3_window}")
    print(f"  Span transition: gd={gd_b_window}  lf={lf_b_window}")
    print(f"  {'CONFIRMED' if conf_6 else 'NOT CONFIRMED'}")



if __name__ == '__main__':
    main()
