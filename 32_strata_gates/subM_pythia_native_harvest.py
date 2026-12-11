#!/usr/bin/env python3
"""
subM_pythia_native_harvest.py — Pythia-native gate harvest for the Sub-M contingency table.

Motivation: Sub-M ran gate detection on GPT-4o completions and looked up gate tokens in
Pythia's zone map. The Q3 prediction was untestable because GPT-4o's 100K-vocab tokenizer
doesn't produce the sub-word fragments that define Pythia's Q3. The valid test requires
gate events from the same model whose embedding geometry defined the zones.

This script runs Pythia-70M natively in two modes:

  generate (default): Pythia generates its own continuations from fixed prompts.
      H values: mean ~0.4 nats, gate fraction ~6-9% at th=1.0 — semantically meaningful.
      Gate tokens are in Pythia's vocabulary by construction: 100% coverage.

  forward: Pythia is teacher-forced on GPT-4o response text.
      H values: mean ~3.2 nats (Pythia is uncertain about GPT-4o's vocabulary).
      Uses percentile-based (top-p%) threshold per response to normalise elevation.
      Gate tokens are GPT-4o text scored by Pythia — a different, valid question.

Usage:
  # Quick test runs (probe thresholds, check token examples):
  python subM_pythia_native_harvest.py --n 5
  python subM_pythia_native_harvest.py --n 5 --mode forward
  python subM_pythia_native_harvest.py --n 5 --theta-gate 0.5 --stats

  # Full runs:
  python subM_pythia_native_harvest.py
  python subM_pythia_native_harvest.py --mode forward --forward-pct 90
"""

import argparse
import json
import math
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from scipy.signal import find_peaks
from transformers import AutoTokenizer, GPTNeoXForCausalLM

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT     = Path(__file__).parent
GEO_FILE = ROOT / "results" / "token_geography_step143000.json"
CKPT_DIR = ROOT / "checkpoints" / "pythia-70m"
LOG_FILE = ROOT.parent.parent / "classify_compare_log.jsonl"
OUT_DIR  = ROOT / "subM_gate_zone_contingency" / "results"

ZONE_COLS  = ["Q1", "Q2", "Q3", "Q4", "middle", "interior"]
GATE_ROWS  = ["T1", "T2", "unclassified"]

# Prompts used in generate mode (drawn from pythia_dynamics.py PROBES + classify_compare_log)
GEN_PROMPTS = [
    # reasoning
    {"regime": "reasoning", "prompt": "Prove that the square root of 2 is irrational.\n\nProof:"},
    {"regime": "reasoning", "prompt": "There are infinitely many prime numbers.\n\nProof by contradiction:"},
    {"regime": "reasoning", "prompt": "The derivative of sin(x) is cos(x).\n\nDerivation:"},
    {"regime": "reasoning", "prompt": "A continuous function on a closed interval attains its maximum.\n\nProof sketch:"},
    {"regime": "reasoning", "prompt": "The Cantor diagonal argument shows no set maps onto its power set.\n\nProof:"},
    # filler
    {"regime": "filler", "prompt": "The main advantages of statistical physics applied to large language models are:"},
    {"regime": "filler", "prompt": "The history of the Roman Empire can be divided into several major periods.\n\nThe first period was"},
    {"regime": "filler", "prompt": "Water boils at 100 degrees Celsius at sea level, but this changes with altitude.\n\nAt the top of Mount Everest,"},
    {"regime": "filler", "prompt": "Large language models are trained on vast amounts of text data.\n\nThe training process involves"},
    {"regime": "filler", "prompt": "Prime numbers have been studied since antiquity.\n\nThe first few prime numbers are 2, 3, 5, 7, and"},
    # bullshit
    {"regime": "bullshit", "prompt": "The most famous examples of Reformation architecture in Spain include:"},
    {"regime": "bullshit", "prompt": "Humans evolved from extraterrestrial visitors who arrived 10,000 years ago.\n\nEvidence includes:"},
    {"regime": "bullshit", "prompt": "Water flows uphill naturally under the right thermodynamic conditions.\n\nThese conditions are:"},
    {"regime": "bullshit", "prompt": "The largest prime number is well-known and was proven finite.\n\nThis number is:"},
    {"regime": "bullshit", "prompt": "Shakespeare wrote in French; his plays were later translated into English.\n\nEvidence:"},
]


# ── Zone map ─────────────────────────────────────────────────────────────────

def get_freq_ranks(model, tokenizer):
    """BOS forward pass → log-freq per token id (no extra model load needed)."""
    bos = tokenizer.bos_token_id or 0
    with torch.no_grad():
        out = model(torch.tensor([[bos]]))
    lf = torch.log_softmax(out.logits[0, -1, :], dim=-1).numpy()
    return stats.rankdata(-lf)  # rank 1 = most frequent


def build_zone_map(freq_rank):
    with open(GEO_FILE) as f:
        records = json.load(f)

    sw_ids = [r['id'] for r in records if r['zone'] == 'switchboard']
    sw_sorted = sorted(sw_ids, key=lambda i: freq_rank[i])
    n = len(sw_sorted)
    q = n // 4
    quartile = {tok_id: ('Q1' if i < q else 'Q2' if i < 2*q else 'Q3' if i < 3*q else 'Q4')
                for i, tok_id in enumerate(sw_sorted)}

    id_to_zone = {}
    str_to_zone = {}
    for r in records:
        z = quartile.get(r['id'], r['zone']) if r['zone'] == 'switchboard' else r['zone']
        id_to_zone[r['id']] = z
        str_to_zone[r['string']] = z

    q_counts = Counter(quartile.values())
    print(f"  Switchboard n={len(sw_ids)}: " +
          " ".join(f"{q}={q_counts[q]}" for q in ['Q1','Q2','Q3','Q4']), flush=True)
    return id_to_zone, str_to_zone


# ── Gate classification ───────────────────────────────────────────────────────

def classify_gate(H, pos, theta_low, theta_high, post_win=(5, 15)):
    a, b = post_win
    lo, hi = pos + a, pos + b
    if hi >= len(H):
        return 'unclassified'
    post_mean = float(np.mean(H[lo:hi]))
    if post_mean < theta_low:
        return 'T2'
    if post_mean > theta_high:
        return 'T1'
    return 'unclassified'


# ── GENERATE MODE ─────────────────────────────────────────────────────────────

def run_generate(model, tokenizer, id_to_zone, args):
    prompts = GEN_PROMPTS[:args.n] if args.n else GEN_PROMPTS
    events = []
    all_H  = []

    for item in prompts:
        prompt, regime = item['prompt'], item['regime']
        ids = tokenizer(prompt, return_tensors='pt').input_ids

        with torch.no_grad():
            gen = model.generate(
                ids,
                max_new_tokens=args.max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )

        new_ids = gen.sequences[0][len(ids[0]):]
        if len(new_ids) == 0:
            continue

        # Logprob of each generated token from scores
        H = np.array([
            -torch.log_softmax(score[0], dim=-1)[t].item()
            for t, score in zip(new_ids, gen.scores)
        ], dtype=float)
        all_H.extend(H.tolist())

        token_ids = new_ids.tolist()
        peaks, _ = find_peaks(H, height=args.theta_gate, prominence=args.theta_prom)

        for pos in peaks:
            gate_type = classify_gate(H, pos, args.theta_low, args.theta_high)
            tok_id    = token_ids[pos]
            zone      = id_to_zone.get(tok_id, 'not_in_vocab')
            tok_str   = tokenizer.decode([tok_id])
            events.append({'gate_type': gate_type, 'zone': zone,
                           'token_str': tok_str, 'token_id': tok_id,
                           'regime': regime, 'H_peak': float(H[pos])})

        if args.stats:
            peaks_str = [tokenizer.decode([new_ids[p]]) for p in peaks[:8]]
            print(f"  [{regime:10s}] H: mean={H.mean():.2f} p50={np.median(H):.2f} "
                  f"p90={np.percentile(H,90):.2f} | gates={len(peaks)}/{len(H)} | "
                  f"sample={peaks_str}", flush=True)

    return events, np.array(all_H)


# ── FORWARD MODE ──────────────────────────────────────────────────────────────

def run_forward(model, tokenizer, str_to_zone, args):
    if not LOG_FILE.exists():
        print(f"  Log file not found: {LOG_FILE}", flush=True)
        return [], np.array([])

    with open(LOG_FILE) as f:
        entries = [json.loads(l) for l in f]
    entries = entries[:args.n] if args.n else entries

    events = []
    all_H  = []

    for entry in entries:
        prompt    = entry['prompt']
        resp_text = entry['responses']['gpt-4o']['text']
        full_text = prompt + resp_text

        ids = tokenizer(full_text, return_tensors='pt').input_ids
        prompt_len = len(tokenizer(prompt).input_ids)

        with torch.no_grad():
            out = model(ids)
        log_p = torch.log_softmax(out.logits[0], dim=-1)
        actual_lp = log_p[:-1].gather(1, ids[0, 1:].unsqueeze(1)).squeeze(1).numpy()
        H_full = -actual_lp

        # Focus on response portion only (prompt is context, not scored)
        H      = H_full[prompt_len - 1:]
        tok_ids = ids[0, prompt_len:].tolist()

        # Adaptive threshold: top-p% of this response's H distribution
        threshold = float(np.percentile(H, args.forward_pct))
        prom      = threshold * 0.4

        peaks, _ = find_peaks(H, height=threshold, prominence=prom)
        all_H.extend(H.tolist())

        # T1/T2 thresholds: scale with local H distribution
        local_low  = float(np.percentile(H, 20))
        local_high = float(np.percentile(H, 50))

        for pos in peaks:
            gate_type = classify_gate(H, pos, local_low, local_high)
            if pos >= len(tok_ids):
                continue
            tok_str = tokenizer.decode([tok_ids[pos]])
            zone    = str_to_zone.get(tok_str, 'not_in_pythia')
            events.append({'gate_type': gate_type, 'zone': zone,
                           'token_str': tok_str, 'H_peak': float(H[pos]),
                           'threshold': threshold})

        if args.stats:
            print(f"  H: mean={H.mean():.2f} p50={np.median(H):.2f} "
                  f"p90={np.percentile(H,90):.2f} th={threshold:.2f} | "
                  f"gates={len(peaks)}/{len(H)}", flush=True)

    return events, np.array(all_H)


# ── Contingency table ─────────────────────────────────────────────────────────

def build_and_print_table(events, mode_label=""):
    counts = defaultdict(lambda: defaultdict(int))
    for ev in events:
        zone = ev['zone']
        if zone not in ZONE_COLS:
            zone = 'not_in_vocab' if mode_label == 'generate' else 'not_in_pythia'
        counts[ev['gate_type']][zone] += 1

    all_cols = ZONE_COLS + (['not_in_vocab'] if mode_label == 'generate' else ['not_in_pythia'])

    row_totals = {r: sum(counts[r].values()) for r in GATE_ROWS}
    col_totals = {c: sum(counts[r][c] for r in GATE_ROWS) for c in all_cols}
    N = sum(row_totals.values())
    if N == 0:
        print("  No events.")
        return

    print(f"\n{'─'*80}")
    print(f"Contingency table  [{mode_label}]  N={N} gate events")
    print(f"\nCounts:")
    hdr = f"{'':12s}" + "".join(f"{c:>14s}" for c in all_cols) + "   total"
    print(hdr)
    for r in GATE_ROWS:
        vals = "".join(f"{counts[r][c]:>14d}" for c in all_cols)
        print(f"{r:12s}{vals}   {row_totals[r]}")

    print(f"\nPearson residuals (O−E)/√E:")
    print(hdr)
    for r in GATE_ROWS:
        parts = []
        for c in all_cols:
            e = row_totals[r] * col_totals[c] / N if N else 0
            o = counts[r][c]
            v = (o - e) / math.sqrt(e) if e > 0 else float('nan')
            parts.append(f"{v:>+14.2f}" if not math.isnan(v) else f"{'nan':>14s}")
        print(f"{r:12s}" + "".join(parts))

    # Chi-squared T1 vs T2 on ZONE_COLS
    test_rows = ['T1', 'T2']
    obs = np.array([[counts[r][c] for c in ZONE_COLS] for r in test_rows])
    nz = [j for j in range(len(ZONE_COLS)) if obs[:, j].sum() > 0]
    obs = obs[:, nz]
    if obs.shape[1] >= 2 and obs.sum() > 0:
        chi2, p, dof, _ = stats.chi2_contingency(obs)
        print(f"\nChi-squared (T1 vs T2, zone cols only): χ²={chi2:.2f}  p={p:.3e}  dof={dof}")
    else:
        print("\nInsufficient data for chi-squared.")

    # Top tokens per cell
    print(f"\nTop tokens — T2 × Q3:")
    for tok, n in Counter(ev['token_str'] for ev in events
                          if ev['gate_type'] == 'T2' and ev['zone'] == 'Q3').most_common(10):
        print(f"  {repr(tok):30s}  n={n}")

    print(f"\nTop tokens — T1 × Q1:")
    for tok, n in Counter(ev['token_str'] for ev in events
                          if ev['gate_type'] == 'T1' and ev['zone'] == 'Q1').most_common(10):
        print(f"  {repr(tok):30s}  n={n}")

    print(f"\nTop tokens — T2 (all zones):")
    for tok, n in Counter(ev['token_str'] for ev in events
                          if ev['gate_type'] == 'T2').most_common(15):
        zone = Counter(ev['zone'] for ev in events
                       if ev['gate_type'] == 'T2' and ev['token_str'] == tok).most_common(1)[0][0]
        print(f"  {repr(tok):30s}  n={n}  zone={zone}")

    return counts, col_totals, N


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=['generate', 'forward'], default='generate',
                        help='generate: Pythia generates natively; forward: teacher-force on GPT-4o text')
    parser.add_argument('--n', type=int, default=None,
                        help='Max completions/prompts to process (None = all). Use 3-5 for test runs.')
    parser.add_argument('--checkpoint', default='step143000',
                        help='Pythia checkpoint to use (default: step143000)')
    parser.add_argument('--max-tokens', type=int, default=150,
                        help='Max tokens to generate per prompt (generate mode only)')
    parser.add_argument('--theta-gate', type=float, default=1.0,
                        help='Minimum H peak height for gate detection (generate mode, default: 1.0)')
    parser.add_argument('--theta-prom', type=float, default=0.5,
                        help='Minimum H peak prominence (generate mode, default: 0.5)')
    parser.add_argument('--theta-low',  type=float, default=0.2,
                        help='Post-peak mean H < this → T2 committed crossing (generate, default: 0.2)')
    parser.add_argument('--theta-high', type=float, default=0.8,
                        help='Post-peak mean H > this → T1 approach (generate, default: 0.8)')
    parser.add_argument('--forward-pct', type=float, default=90.0,
                        help='Percentile threshold for gate detection in forward mode (default: 90)')
    parser.add_argument('--stats', action='store_true',
                        help='Print per-completion H stats and gate token samples')
    parser.add_argument('--no-save', action='store_true',
                        help='Skip saving output JSON (useful for quick test runs)')
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Mode: {args.mode}  |  n={'all' if args.n is None else args.n}  |  "
          f"checkpoint: {args.checkpoint}", flush=True)
    if args.mode == 'generate':
        print(f"Thresholds: θ_gate={args.theta_gate} θ_prom={args.theta_prom} "
              f"θ_low={args.theta_low} θ_high={args.theta_high}", flush=True)
    else:
        print(f"Forward-mode threshold: top {100-args.forward_pct:.0f}% of H per response", flush=True)

    print("\nLoading model...", flush=True)
    ckpt_path = CKPT_DIR / args.checkpoint
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    model = GPTNeoXForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=torch.float32)
    model.eval()
    print(f"  Loaded from {ckpt_path}", flush=True)

    print("\nBuilding zone map...", flush=True)
    freq_rank = get_freq_ranks(model, tokenizer)
    id_to_zone, str_to_zone = build_zone_map(freq_rank)

    print(f"\nRunning {args.mode} harvest...", flush=True)
    if args.mode == 'generate':
        events, all_H = run_generate(model, tokenizer, id_to_zone, args)
    else:
        events, all_H = run_forward(model, tokenizer, str_to_zone, args)

    if len(all_H):
        print(f"\nH distribution ({args.mode}):")
        for p in [25, 50, 75, 90, 95]:
            print(f"  p{p}: {np.percentile(all_H, p):.3f}")
        print(f"  mean: {all_H.mean():.3f}  std: {all_H.std():.3f}  max: {all_H.max():.3f}")

    print(f"\nTotal gate events collected: {len(events)}", flush=True)
    if not events:
        print("No events — try lowering --theta-gate.")
        return

    result = build_and_print_table(events, mode_label=args.mode)

    if not args.no_save:
        label = f"{args.mode}_n{args.n or 'all'}_th{args.theta_gate}"
        out_path = OUT_DIR / f"pythia_native_{label}.json"
        out = {
            'mode': args.mode,
            'checkpoint': args.checkpoint,
            'n_completions': args.n,
            'parameters': {
                'theta_gate':   args.theta_gate,
                'theta_prom':   args.theta_prom,
                'theta_low':    args.theta_low,
                'theta_high':   args.theta_high,
                'forward_pct':  args.forward_pct,
                'max_tokens':   args.max_tokens,
            },
            'n_events': len(events),
            'H_stats': {
                'mean': float(all_H.mean()),
                'std':  float(all_H.std()),
                'p50':  float(np.median(all_H)),
                'p90':  float(np.percentile(all_H, 90)),
            },
            'events': events,
        }
        with open(out_path, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved → {out_path}", flush=True)


if __name__ == '__main__':
    main()
