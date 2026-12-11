#!/usr/bin/env python3
"""
varentropy_gate.py — Experiment 37: (H, varentropy) plane at gate vs. span-interior positions

Tests whether the full logit distribution discriminates gate events from span-interior
positions beyond what H_top5 alone provides.

Key measurements per position:
  H_top5      — entropy from top-5 logprobs (matches all prior experiments)
  H_full      — full Shannon entropy over 50257 tokens
  varentropy  — Var(surprise) = Σ p_k (log p_k)² − H_full²
  top2_margin — log P(rank-1) − log P(rank-2)
  H_50        — entropy over top-50 tokens
  eff_K       — exp(H_full) = effective number of competitors

Gate detection: find_peaks on H_top5, height≥0.5, prominence≥0.3 (same as Sub-M).
Zone map: Sub-I token_geography_step143000.json (same as Sub-M/Sub-S/Sub-T).

Usage (from 37_varentropy/):
    python varentropy_gate.py --device cuda
    python varentropy_gate.py --device cuda --n 20   # quick test
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from scipy.signal import find_peaks
from transformers import AutoTokenizer, GPTNeoXForCausalLM

ROOT      = Path(__file__).parent
CKPT      = ROOT.parent / "32_strata_gates" / "checkpoints" / "pythia-70m" / "step143000"
GEO_FILE  = ROOT.parent / "32_strata_gates" / "results" / "token_geography_step143000.json"
LOG_FILES = [
    ROOT.parent.parent / "classify_compare_log.jsonl",
    ROOT.parent.parent / "classify_compare_flash_log.jsonl",
]
OUT_DIR   = ROOT / "results"

THETA_GATE = 0.5
THETA_PROM = 0.3
TOP5_K     = 5
TOP50_K    = 50
N_SAMPLE   = 500   # max positions stored per category (gate/nongate × zone) to keep JSON small


def pick_device(req):
    if req: return torch.device(req)
    if torch.cuda.is_available(): return torch.device('cuda')
    return torch.device('cpu')


# ── Zone map ──────────────────────────────────────────────────────────────────

def load_zone_map(model_cpu, tokenizer):
    bos = tokenizer.bos_token_id or 0
    with torch.no_grad():
        lp = F.log_softmax(
            model_cpu(torch.tensor([[bos]])).logits[0, -1, :], dim=-1
        ).numpy()
    freq_rank = stats.rankdata(-lp)
    with open(GEO_FILE) as f:
        records = json.load(f)
    sw = [r for r in records if r['zone'] == 'switchboard']
    sw_sorted = sorted(sw, key=lambda r: freq_rank[r['id']])
    n = len(sw_sorted); q = n // 4
    quartile = {r['id']: ('Q1' if i < q else 'Q2' if i < 2*q else 'Q3' if i < 3*q else 'Q4')
                for i, r in enumerate(sw_sorted)}
    id_to_zone = {}
    for r in records:
        z = quartile.get(r['id'], r['zone']) if r['zone'] == 'switchboard' else r['zone']
        id_to_zone[r['id']] = z
    return id_to_zone


# ── Per-position measurements ─────────────────────────────────────────────────

def measure_position(logits_t: torch.Tensor, top5_ids, top5_lps):
    """
    logits_t: (V,) float32 on CPU
    Returns dict of scalar measurements.
    """
    # Full distribution
    lp_full = F.log_softmax(logits_t, dim=-1)          # (V,)
    p_full  = lp_full.exp()                             # (V,)

    # H_full
    H_full = float(-(p_full * lp_full).sum())

    # varentropy = E[log²p] - H²  (= Var(surprise))
    log2p  = (lp_full * lp_full * p_full).sum()         # E[(log p)²]  (negative, since log p < 0)
    varent = float(log2p - H_full * H_full)              # E[log²p] - H² = Var(-log p)
    # note: varent = E[(log p)²] - (E[log p])² = E[(log p + H)²] since E[log p] = -H
    # This should be ≥ 0; numerical noise may give tiny negatives
    varent = max(0.0, varent)

    # top-2 margin
    top2 = torch.topk(lp_full, 2)
    top2_margin = float(top2.values[0] - top2.values[1])

    # H_50: entropy over top-50
    top50_lp = torch.topk(lp_full, TOP50_K).values
    top50_lp = top50_lp - torch.logsumexp(top50_lp, 0)   # re-normalise
    p50 = top50_lp.exp()
    H_50 = float(-(p50 * top50_lp).sum())

    # H_top5 (for comparability)
    top5_lp_arr = torch.tensor(top5_lps, dtype=torch.float32)
    top5_lp_arr = top5_lp_arr - torch.logsumexp(top5_lp_arr, 0)
    p5 = top5_lp_arr.exp()
    H_top5 = float(-(p5 * top5_lp_arr).sum())

    # eff_K
    eff_K = float(np.exp(H_full))

    return {
        'H_top5': H_top5,
        'H_full': H_full,
        'H_50':   H_50,
        'varentropy': varent,
        'top2_margin': top2_margin,
        'eff_K': eff_K,
        'H_gap': H_full - H_top5,   # how much top-5 misses
    }


# ── Forward pass ──────────────────────────────────────────────────────────────

@torch.no_grad()
def process_text(text, model, tokenizer, id_to_zone, device):
    enc = tokenizer(text, return_tensors='pt', max_length=1024, truncation=True)
    ids = enc.input_ids.to(device)
    out = model(ids)
    logits = out.logits[0]          # (T, V) on device
    T = ids.shape[1]
    token_ids = ids[0].cpu().tolist()

    # H_top5 trace for gate detection
    lp_all = F.log_softmax(logits.float(), dim=-1).cpu()
    H_top5_trace = np.zeros(T)
    for t in range(T - 1):
        top5_lp = torch.topk(lp_all[t], TOP5_K).values
        top5_lp = top5_lp - torch.logsumexp(top5_lp, 0)
        p5 = top5_lp.exp()
        H_top5_trace[t] = float(-(p5 * top5_lp).sum())

    # Gate detection
    peaks, _ = find_peaks(H_top5_trace, height=THETA_GATE, prominence=THETA_PROM)
    gate_set  = set(peaks.tolist())

    # Collect measurements at each position
    records = []
    for t in range(T - 1):
        tok_id = token_ids[t]
        zone   = id_to_zone.get(tok_id)
        if zone is None:
            continue

        top5_vals = torch.topk(lp_all[t], TOP5_K)
        top5_lp   = top5_vals.values.tolist()

        m = measure_position(lp_all[t], top5_vals.indices.tolist(), top5_lp)
        m['is_gate'] = t in gate_set
        m['zone']    = zone
        m['H_top5_raw'] = H_top5_trace[t]   # unsmoothed, for reference
        records.append(m)

    return records


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',  default=None)
    parser.add_argument('--n',       type=int, default=None, help='Max texts')
    parser.add_argument('--no-save', action='store_true')
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"Device: {device}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load tokenizer + model
    tokenizer = AutoTokenizer.from_pretrained(str(CKPT))
    dtype     = torch.float16 if 'cuda' in str(device) else torch.float32
    model     = GPTNeoXForCausalLM.from_pretrained(
        str(CKPT), torch_dtype=dtype
    ).eval().to(device)
    print(f"Model loaded. Vocab size: {model.config.vocab_size}", flush=True)

    # Zone map (CPU pass with step143000)
    print("Building zone map...", flush=True)
    model_cpu = GPTNeoXForCausalLM.from_pretrained(
        str(CKPT), torch_dtype=torch.float32
    ).eval()
    id_to_zone = load_zone_map(model_cpu, tokenizer)
    del model_cpu

    # Load texts
    texts = []
    for p in LOG_FILES:
        if not p.exists():
            print(f"  WARNING: {p} not found")
            continue
        with open(p) as f:
            for line in f:
                e = json.loads(line)
                r = e['responses'].get('gpt-4o')
                if r:
                    texts.append(e['prompt'] + r['text'])
    if args.n:
        texts = texts[:args.n]
    print(f"Texts: {len(texts)}", flush=True)

    # Collect all records
    all_records = []
    t0 = time.perf_counter()
    for i, text in enumerate(texts):
        recs = process_text(text, model, tokenizer, id_to_zone, device)
        all_records.extend(recs)
        if (i + 1) % 20 == 0 or (i + 1) == len(texts):
            print(f"  {i+1}/{len(texts)}  records={len(all_records)}"
                  f"  ({time.perf_counter()-t0:.1f}s)", flush=True)

    # ── Analysis ──────────────────────────────────────────────────────────────

    gate    = [r for r in all_records if r['is_gate']]
    nongate = [r for r in all_records if not r['is_gate']]
    print(f"\nGate: {len(gate)}   Non-gate: {len(nongate)}", flush=True)

    def stats_of(recs, key):
        vals = [r[key] for r in recs if np.isfinite(r[key])]
        if not vals: return {}
        return {'mean': np.mean(vals), 'median': np.median(vals),
                'p25': np.percentile(vals, 25), 'p75': np.percentile(vals, 75),
                'n': len(vals)}

    metrics = ['H_top5', 'H_full', 'H_50', 'varentropy', 'top2_margin', 'eff_K', 'H_gap']

    print(f"\n{'='*70}")
    print(f"{'Metric':15s}  {'gate mean':>12s}  {'nongate mean':>12s}  {'ratio':>8s}  {'MW p':>8s}")
    print(f"{'-'*15}  {'-'*12}  {'-'*12}  {'-'*8}  {'-'*8}")

    summary = {}
    for m in metrics:
        sg = stats_of(gate,    m)
        sn = stats_of(nongate, m)
        gv = [r[m] for r in gate    if np.isfinite(r[m])]
        nv = [r[m] for r in nongate if np.isfinite(r[m])]
        if gv and nv:
            _, p = stats.mannwhitneyu(gv, nv, alternative='two-sided')
        else:
            p = float('nan')
        ratio = sg['mean'] / sn['mean'] if sn.get('mean', 0) else float('nan')
        print(f"  {m:15s}  {sg.get('mean', float('nan')):>12.4f}  "
              f"{sn.get('mean', float('nan')):>12.4f}  {ratio:>8.3f}  {p:>8.4f}")
        summary[m] = {'gate': sg, 'nongate': sn, 'mw_p': float(p)}

    # ── P37_1: varentropy within H bins ────────────────────────────────────────
    print(f"\n\nP37_1: varentropy at gate vs non-gate, within H_top5 bins")
    print(f"  {'H_bin':12s}  {'gate_var':>10s}  {'ng_var':>10s}  {'n_gate':>8s}  {'n_ng':>8s}  {'p':>8s}")
    h_bins = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 10.0)]
    p371_results = []
    for lo, hi in h_bins:
        g_bin = [r['varentropy'] for r in gate    if lo <= r['H_top5'] < hi]
        n_bin = [r['varentropy'] for r in nongate if lo <= r['H_top5'] < hi]
        if len(g_bin) < 5 or len(n_bin) < 5:
            continue
        _, p = stats.mannwhitneyu(g_bin, n_bin, alternative='greater')
        label = f"[{lo:.1f},{hi:.1f})"
        print(f"  {label:12s}  {np.mean(g_bin):>10.4f}  {np.mean(n_bin):>10.4f}"
              f"  {len(g_bin):>8d}  {len(n_bin):>8d}  {p:>8.4f}")
        p371_results.append({'H_bin': label, 'gate_mean': np.mean(g_bin),
                              'ng_mean': np.mean(n_bin), 'p': float(p)})

    # ── P37_2: H_gap (H_full - H_top5) ────────────────────────────────────────
    print(f"\nP37_2: H_full − H_top5 gap")
    g_gap = [r['H_gap'] for r in gate]
    n_gap = [r['H_gap'] for r in nongate]
    _, p372 = stats.mannwhitneyu(g_gap, n_gap, alternative='greater')
    print(f"  gate:    mean={np.mean(g_gap):.4f}  median={np.median(g_gap):.4f}")
    print(f"  nongate: mean={np.mean(n_gap):.4f}  median={np.median(n_gap):.4f}")
    print(f"  MW p (gate > nongate): {p372:.4f}")

    # ── P37_3: top2_margin ─────────────────────────────────────────────────────
    print(f"\nP37_3: top2_margin (smaller = more equal competition)")
    g_m = [r['top2_margin'] for r in gate]
    n_m = [r['top2_margin'] for r in nongate]
    _, p373 = stats.mannwhitneyu(g_m, n_m, alternative='less')
    print(f"  gate:    mean={np.mean(g_m):.4f}  median={np.median(g_m):.4f}")
    print(f"  nongate: mean={np.mean(n_m):.4f}  median={np.median(n_m):.4f}")
    print(f"  MW p (gate < nongate): {p373:.4f}")

    # ── P37_4: zone stratification ─────────────────────────────────────────────
    print(f"\nP37_4: varentropy at gate positions by zone")
    ZONES = ['Q1', 'Q2', 'Q3', 'Q4', 'middle', 'interior']
    print(f"  {'zone':10s}  {'gate_var':>10s}  {'ng_var':>10s}  {'n_gate':>8s}")
    zone_results = {}
    for z in ZONES:
        g_z = [r['varentropy'] for r in gate    if r['zone'] == z]
        n_z = [r['varentropy'] for r in nongate if r['zone'] == z]
        if not g_z: continue
        print(f"  {z:10s}  {np.mean(g_z):>10.4f}  "
              f"{np.mean(n_z) if n_z else float('nan'):>10.4f}  {len(g_z):>8d}")
        zone_results[z] = {'gate_mean': np.mean(g_z),
                            'nongate_mean': np.mean(n_z) if n_z else float('nan'),
                            'n_gate': len(g_z)}

    # ── Prediction verdicts ────────────────────────────────────────────────────
    print(f"\n\n{'='*50}")
    print("PREDICTION VERDICTS")
    p371_confirmed = any(r['p'] < 0.05 and r['gate_mean'] > r['ng_mean']
                         for r in p371_results if r['H_bin'].startswith('[0.5') or
                         float(r['H_bin'].split(',')[0][1:]) >= 0.5)
    print(f"\nP37_1 (varentropy gate>nongate within H bins): "
          f"{'CONFIRMED' if p371_confirmed else 'NOT CONFIRMED'}")
    print(f"P37_2 (H_gap gate>nongate): "
          f"{'CONFIRMED' if p372 < 0.05 else 'NOT CONFIRMED'}  p={p372:.4f}")
    print(f"P37_3 (top2_margin gate<nongate): "
          f"{'CONFIRMED' if p373 < 0.05 else 'NOT CONFIRMED'}  p={p373:.4f}")
    sw_var  = zone_results.get('Q1', {}).get('gate_mean', float('nan'))
    int_var = zone_results.get('interior', {}).get('gate_mean', float('nan'))
    p374_confirmed = sw_var > int_var if np.isfinite(sw_var) and np.isfinite(int_var) else False
    print(f"P37_4 (SW varentropy > interior at gates): "
          f"{'CONFIRMED' if p374_confirmed else 'NOT CONFIRMED'}"
          f"  SW={sw_var:.4f}  interior={int_var:.4f}")

    if not args.no_save:
        out = OUT_DIR / "summary.json"
        with open(out, 'w') as f:
            json.dump({
                'n_gate': len(gate), 'n_nongate': len(nongate),
                'metrics': summary,
                'p371_by_bin': p371_results,
                'p372_H_gap_p': float(p372),
                'p373_margin_p': float(p373),
                'zone_varentropy': zone_results,
            }, f, indent=2)
        print(f"\nSaved → {out}")

        # Save a sample of records (not all — could be huge)
        rng = np.random.default_rng(42)
        sample = rng.choice(len(all_records),
                            min(N_SAMPLE * 10, len(all_records)), replace=False)
        sampled = [all_records[i] for i in sample]
        out2 = OUT_DIR / "varentropy_sample.json"
        with open(out2, 'w') as f:
            json.dump(sampled, f, indent=2)
        print(f"Sample ({len(sampled)} records) → {out2}")


if __name__ == '__main__':
    main()
