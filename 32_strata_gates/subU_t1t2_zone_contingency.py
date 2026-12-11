#!/usr/bin/env python3
"""
subU_t1t2_zone_contingency.py
T1/T2 gate type × switchboard zone contingency — Pythia-70M, consistent tokenizer.

Sub-M ran this on GPT-4o gate events cross-referenced with Pythia zone assignments.
The tokenizer mismatch killed Q3: GPT-4o never produces Pythia's word-prefix fragments
('icrosoft', 'gorithm') as separate tokens, so T2×Q3 was untestable.

This script runs Pythia-70M forward passes on the same corpus — consistent tokenization.
Q3 tokens (word-prefix fragments whose domain is completion-determined) will appear
whenever the corpus contains "Microsoft", "algorithm", "research", etc.

Pre-registered predictions (Fable audit + framework):
  PU1: T1 concentrates on Q1 (Pearson residual > 0) — empty wildcards are neutral
       approach points; the model can linger at commas/'the' without committing.
  PU2: T2 concentrates on Q3 (Pearson residual > 0) — loaded wildcards force
       commitment; when a word-prefix fragment appears, the domain is resolved by
       the completion, producing a sharp committed run.
  PU3: Both T1 and T2 under-represent interior (Pearson residuals < 0) — gates
       are at stratum boundaries, not inside domain buckets.

Wang et al. 2506.01939 connection: their "forking tokens" (top-20% H, ~logical
connectors: "however", "thus", "wait") should map to T1 (approach without crossing),
not T2. If T1 concentrates on Q1 and middle (neutral/boundary tokens), and T2 on
Q3, the Wang forking-token class overlaps T1-Q1, not T2.

Usage (from 32_strata_gates/ directory):
    python subU_t1t2_zone_contingency.py
    python subU_t1t2_zone_contingency.py --device cuda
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

ROOT     = Path(__file__).parent
GEO_FILE = ROOT / "results" / "token_geography_step143000.json"
CKPT_DIR = ROOT / "checkpoints" / "pythia-70m" / "step143000"
OUT_DIR  = ROOT / "subU_t1t2_zone_contingency" / "results"
LOG_FILES = [
    ROOT.parent.parent / "classify_compare_log.jsonl",
    ROOT.parent.parent / "classify_compare_flash_log.jsonl",
]

ZONES      = ["Q1", "Q2", "Q3", "Q4", "middle", "interior"]
GATE_TYPES = ["T1", "T2", "unclassified"]

THETA_GATE = 0.5;  THETA_PROM = 0.3
THETA_LOW  = 0.15; THETA_HIGH = 0.40
POST_WIN   = (5, 15); MIN_POST = 5


def build_zone_map(model, tokenizer):
    bos = tokenizer.bos_token_id or 0
    with torch.no_grad():
        lp = F.log_softmax(model(torch.tensor([[bos]])).logits[0, -1, :], dim=-1).numpy()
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
    counts = {z: sum(1 for v in id_to_zone.values() if v == z) for z in ZONES}
    print("  Zone map: " + "  ".join(f"{z}={counts[z]}" for z in ZONES), flush=True)
    return id_to_zone


def detect_gates(H):
    peaks, _ = find_peaks(H, height=THETA_GATE, prominence=THETA_PROM)
    result = {}
    a, b = POST_WIN
    for pos in peaks:
        lo, hi = pos + a, pos + b
        if hi >= len(H) or (hi - lo) < MIN_POST:
            gtype = 'unclassified'
        else:
            pm = float(np.mean(H[lo:hi]))
            gtype = 'T2' if pm < THETA_LOW else 'T1' if pm > THETA_HIGH else 'unclassified'
        result[int(pos)] = gtype
    return result


@torch.no_grad()
def process_text(model, tokenizer, text, id_to_zone, device):
    ids = tokenizer(text, return_tensors='pt', max_length=1024,
                    truncation=True).input_ids.to(device)
    out    = model(ids)
    logits = out.logits[0].float()
    lp     = F.log_softmax(logits, dim=-1)
    toks   = ids[0].cpu().tolist()
    T      = len(toks)
    H      = np.zeros(T)
    for t in range(T - 1):
        H[t] = float(-lp[t, toks[t + 1]])
    gate_map = detect_gates(H)
    events = []
    for pos, gtype in gate_map.items():
        zone = id_to_zone.get(toks[pos])
        if zone in ZONES:
            events.append((gtype, zone, toks[pos]))
    return events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',  default=None)
    parser.add_argument('--n',       type=int, default=None)
    parser.add_argument('--no-save', action='store_true')
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    print(f"Device: {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR))
    model = GPTNeoXForCausalLM.from_pretrained(
        str(CKPT_DIR),
        torch_dtype=torch.float16 if 'cuda' in str(device) else torch.float32,
        output_hidden_states=False,
    ).eval()

    print("Building zone map (CPU)...", flush=True)
    id_to_zone = build_zone_map(model, tokenizer)

    if 'cuda' in str(device):
        dtype = torch.float16
        model = GPTNeoXForCausalLM.from_pretrained(
            str(CKPT_DIR), torch_dtype=dtype, output_hidden_states=False
        ).eval().to(device)

    texts = []
    for lf in LOG_FILES:
        if not lf.exists():
            continue
        with open(lf) as f:
            for line in f:
                e = json.loads(line)
                r = e['responses'].get('gpt-4o')
                if r:
                    texts.append(e['prompt'] + r['text'])
    if args.n:
        texts = texts[:args.n]
    print(f"Texts: {len(texts)}", flush=True)

    # Collect gate events: (gate_type, zone)
    all_events = []
    t0 = time.perf_counter()
    for i, text in enumerate(texts):
        all_events.extend(process_text(model, tokenizer, text, id_to_zone, device))
        if (i + 1) % 20 == 0 or (i + 1) == len(texts):
            print(f"  {i+1}/{len(texts)}  ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"\nTotal gate events in Pythia-vocab zones: {len(all_events)}", flush=True)

    # ── Contingency table ─────────────────────────────────────────────────────
    # rows = T1/T2/unclassified, cols = Q1/Q2/Q3/Q4/middle/interior
    table = np.zeros((len(GATE_TYPES), len(ZONES)), dtype=int)
    gt_idx = {g: i for i, g in enumerate(GATE_TYPES)}
    z_idx  = {z: i for i, z in enumerate(ZONES)}
    for gtype, zone, _ in all_events:
        if gtype in gt_idx and zone in z_idx:
            table[gt_idx[gtype], z_idx[zone]] += 1

    print("\n\nContingency table (raw counts):")
    hdr = f"{'':12s}" + "".join(f"{z:>10s}" for z in ZONES) + f"{'total':>10s}"
    print(hdr)
    for gi, gt in enumerate(GATE_TYPES):
        row  = table[gi]
        print(f"{gt:12s}" + "".join(f"{v:>10d}" for v in row) + f"{row.sum():>10d}")
    totals = table.sum(axis=0)
    print(f"{'total':12s}" + "".join(f"{v:>10d}" for v in totals) +
          f"{table.sum():>10d}")

    # Filter rows/cols with sufficient counts for chi-squared
    row_mask = table.sum(axis=1) >= 5
    col_mask = table.sum(axis=0) >= 5
    sub = table[np.ix_(row_mask, col_mask)]
    sub_gt = [GATE_TYPES[i] for i, m in enumerate(row_mask) if m]
    sub_z  = [ZONES[i]      for i, m in enumerate(col_mask)  if m]

    chi2, p, dof, expected = stats.chi2_contingency(sub)
    print(f"\nChi-squared (rows={sub_gt}, usable cols={sub_z}):")
    print(f"  χ²={chi2:.2f}  df={dof}  p={p:.4e}")

    # Pearson residuals: (O - E) / sqrt(E)
    residuals = (sub - expected) / np.sqrt(expected)
    print("\nPearson residuals (O-E)/√E  [>+2 = over-represented  <-2 = under]:")
    hdr2 = f"{'':12s}" + "".join(f"{z:>10s}" for z in sub_z)
    print(hdr2)
    for i, gt in enumerate(sub_gt):
        row_r = residuals[i]
        cells = []
        for v in row_r:
            flag = " **" if abs(v) > 2 else "   "
            cells.append(f"{v:>+7.2f}{flag}")
        print(f"{gt:12s}" + "".join(cells))

    # Prediction verdicts
    print("\nPrediction verdicts:")
    def resid(gtype, zone):
        if gtype not in sub_gt or zone not in sub_z:
            return float('nan')
        return float(residuals[sub_gt.index(gtype), sub_z.index(zone)])

    r_T1_Q1  = resid('T1', 'Q1');   r_T2_Q3  = resid('T2', 'Q3')
    r_T1_int = resid('T1', 'interior'); r_T2_int = resid('T2', 'interior')
    print(f"  PU1 (T1 × Q1 residual > 0):       "
          f"{'CONFIRMED' if r_T1_Q1 > 0 else 'NOT CONFIRMED':20s}  r={r_T1_Q1:+.2f}")
    if r_T2_Q3 == r_T2_Q3:
        print(f"  PU2 (T2 × Q3 residual > 0):       "
              f"{'CONFIRMED' if r_T2_Q3 > 0 else 'NOT CONFIRMED':20s}  r={r_T2_Q3:+.2f}")
    else:
        print(f"  PU2 (T2 × Q3): UNTESTABLE (T2 or Q3 count too low)")
    print(f"  PU3a (T1 × interior residual < 0): "
          f"{'CONFIRMED' if r_T1_int < 0 else 'NOT CONFIRMED':20s}  r={r_T1_int:+.2f}")
    if r_T2_int == r_T2_int:
        print(f"  PU3b (T2 × interior residual < 0): "
              f"{'CONFIRMED' if r_T2_int < 0 else 'NOT CONFIRMED':20s}  r={r_T2_int:+.2f}")

    # Token samples at T2 × Q3 if any
    t2_q3 = [(gtype, zone, tok_id) for gtype, zone, tok_id in all_events
             if gtype == 'T2' and zone == 'Q3']
    if t2_q3:
        sample_toks = [tokenizer.decode([tid]) for _, _, tid in t2_q3[:20]]
        print(f"\nT2 × Q3 tokens (n={len(t2_q3)}): {sample_toks}")
    else:
        print(f"\nT2 × Q3: 0 events")

    t2_q1 = [(gtype, zone, tok_id) for gtype, zone, tok_id in all_events
             if gtype == 'T2' and zone == 'Q1']
    if t2_q1:
        sample_toks = [tokenizer.decode([tid]) for _, _, tid in t2_q1[:20]]
        print(f"T2 × Q1 tokens (n={len(t2_q1)}): {sample_toks}")

    result = {
        'n_texts': len(texts),
        'n_gate_events': len(all_events),
        'gate_type_counts': {gt: int(table[i].sum()) for i, gt in enumerate(GATE_TYPES)},
        'zone_counts': {z: int(table[:, j].sum()) for j, z in enumerate(ZONES)},
        'table': {gt: {z: int(table[i, j]) for j, z in enumerate(ZONES)}
                  for i, gt in enumerate(GATE_TYPES)},
        'chi2': float(chi2), 'p': float(p), 'dof': int(dof),
        'residuals': {gt: {z: float(residuals[i, j])
                           for j, z in enumerate(sub_z) if i < len(sub_gt)}
                     for i, gt in enumerate(sub_gt)},
        'predictions': {'PU1_T1_Q1': float(r_T1_Q1),
                        'PU2_T2_Q3': float(r_T2_Q3),
                        'PU3a_T1_int': float(r_T1_int)},
    }

    if not args.no_save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / "subU_contingency.json"
        with open(out, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved → {out}")


if __name__ == '__main__':
    main()
