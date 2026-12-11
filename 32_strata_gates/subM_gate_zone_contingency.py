#!/usr/bin/env python3
"""
subM_gate_zone_contingency.py

Gate type (T1/T2) × switchboard zone (Q1/Q2/Q3/Q4/middle/interior) contingency table.

Pre-registered predictions (register before running):
  T2 × Q3   : positive Pearson residual (loaded wildcards precede domain commitment)
  T1 × Q1   : positive Pearson residual (empty wildcards: model dwells without committing)
  T2 × Q1   : negative (empty wildcards don't force a domain choice)
  T1 × Q3   : negative (anti-persistent fragments demand resolution — T2 or skip)
  both × interior : negative (gate token is at the boundary, not inside a stratum)

Falsification condition: T2 × Q3 residual ≤ 0.

Parameters (pre-registered):
  θ_gate  = 0.5  nats  (minimum peak height for gate detection)
  θ_prom  = 0.3  nats  (minimum peak prominence)
  θ_low   = 0.15 nats  (post-peak mean H < this → T2, committed run)
  θ_high  = 0.40 nats  (post-peak mean H > this → T1, approach without commitment)
  post-peak window: [+5, +15] tokens relative to peak
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import tiktoken
import torch
from scipy import stats
from scipy.signal import find_peaks
from transformers import AutoTokenizer, GPTNeoXForCausalLM

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT      = Path(__file__).parent
GEO_FILE  = ROOT / "results" / "token_geography_step143000.json"
CKPT_DIR  = ROOT / "checkpoints" / "pythia-70m" / "step143000"
LOG_FILES = [
    Path(__file__).parent.parent.parent / "classify_compare_log.jsonl",
    Path(__file__).parent.parent.parent / "classify_compare_flash_log.jsonl",
]
OUT_DIR   = ROOT / "subM_gate_zone_contingency" / "results"

# ── Parameters (pre-registered) ───────────────────────────────────────────────

THETA_GATE = 0.5    # minimum peak height (nats)
THETA_PROM = 0.3    # minimum prominence
THETA_LOW  = 0.15   # post-peak mean H < this → T2
THETA_HIGH = 0.40   # post-peak mean H > this → T1
POST_WIN   = (5, 15)  # [+5, +15] post-peak window

SENSITIVITY_THETA_LOW = [0.10, 0.15, 0.20]  # sensitivity sweep

# Columns in the contingency table
ZONE_COLS = ["Q1", "Q2", "Q3", "Q4", "middle", "interior", "not_in_pythia"]
GATE_ROWS = ["T1", "T2", "unclassified"]


# ── Step 1: Build Pythia vocab map ────────────────────────────────────────────

def get_freq_ranks():
    """BOS forward pass on Pythia-70M step143000 → frequency rank per token id."""
    print("Loading Pythia-70M for frequency ranks...", flush=True)
    m   = GPTNeoXForCausalLM.from_pretrained(str(CKPT_DIR), torch_dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    bos = tok.bos_token_id if tok.bos_token_id is not None else 0
    inp = torch.tensor([[bos]])
    m.eval()
    with torch.no_grad():
        out = m(inp)
    logits   = out.logits[0, -1, :]
    log_freq = torch.log_softmax(logits, dim=-1).numpy()
    del m
    # rank 1 = most frequent (highest log_freq)
    freq_rank = stats.rankdata(-log_freq)
    print(f"  Vocab size: {len(freq_rank)}", flush=True)
    return freq_rank


def build_zone_map(freq_rank):
    """
    Returns string_to_zone: dict[str → str]
    zone values: 'Q1', 'Q2', 'Q3', 'Q4', 'middle', 'interior'
    """
    with open(GEO_FILE) as f:
        records = json.load(f)

    # Identify switchboard tokens and sort by frequency rank (Q1 = most frequent)
    sw_ids = [r['id'] for r in records if r['zone'] == 'switchboard']
    sw_ids_sorted = sorted(sw_ids, key=lambda i: freq_rank[i])  # ascending freq_rank = most frequent first
    n = len(sw_ids_sorted)
    q_size = n // 4
    quartile = {}
    for rank_idx, tok_id in enumerate(sw_ids_sorted):
        if rank_idx < q_size:
            quartile[tok_id] = 'Q1'
        elif rank_idx < 2 * q_size:
            quartile[tok_id] = 'Q2'
        elif rank_idx < 3 * q_size:
            quartile[tok_id] = 'Q3'
        else:
            quartile[tok_id] = 'Q4'

    string_to_zone = {}
    for r in records:
        zone = r['zone']
        if zone == 'switchboard':
            zone = quartile.get(r['id'], 'Q4')
        string_to_zone[r['string']] = zone

    sw_zone_counts = defaultdict(int)
    for i in sw_ids:
        sw_zone_counts[quartile.get(i, 'Q4')] += 1
    print(f"  Switchboard n={len(sw_ids)}: " +
          " ".join(f"{q}={sw_zone_counts[q]}" for q in ['Q1','Q2','Q3','Q4']),
          flush=True)
    return string_to_zone


# ── Step 2 & 3: Process completions and detect gates ─────────────────────────

def classify_gate(H, pos, theta_low):
    """Returns 'T1', 'T2', or 'unclassified' for a gate peak at `pos`."""
    a, b = POST_WIN
    lo, hi = pos + a, pos + b
    if hi >= len(H):
        return 'unclassified'
    post_mean = float(np.mean(H[lo:hi]))
    if post_mean < theta_low:
        return 'T2'
    if post_mean > THETA_HIGH:
        return 'T1'
    return 'unclassified'


def process_logs(string_to_zone, theta_low=THETA_LOW):
    """
    Iterate over all log files, all gpt-4o completions.
    Returns list of dicts: {gate_type, zone, token_str, source}
    """
    enc = tiktoken.encoding_for_model("gpt-4o")
    events = []
    n_total = n_matched = n_mismatch = 0

    for log_path in LOG_FILES:
        if not log_path.exists():
            print(f"  Skipping missing: {log_path}", flush=True)
            continue
        with open(log_path) as f:
            entries = [json.loads(l) for l in f]
        print(f"  {log_path.name}: {len(entries)} completions", flush=True)

        for entry in entries:
            resp = entry['responses'].get('gpt-4o')
            if resp is None:
                continue

            text     = resp['text']
            logprobs = resp['logprobs']

            token_ids = enc.encode(text)
            if len(token_ids) != len(logprobs):
                n_mismatch += 1
                continue

            token_strs = [enc.decode([t]) for t in token_ids]
            # logprobs are log P(token | context), so H = -logprob
            H = np.array([-lp for lp in logprobs], dtype=float)

            peaks, _ = find_peaks(H, height=THETA_GATE, prominence=THETA_PROM)

            for pos in peaks:
                n_total += 1
                gate_type = classify_gate(H, pos, theta_low)
                tok_str   = token_strs[pos]
                zone      = string_to_zone.get(tok_str, 'not_in_pythia')
                n_matched += (zone != 'not_in_pythia')
                events.append({
                    'gate_type': gate_type,
                    'zone':      zone,
                    'token_str': tok_str,
                    'source':    log_path.name,
                })

    coverage = n_matched / n_total if n_total else 0
    print(f"  Total gate events: {n_total}  |  "
          f"Pythia-matched: {n_matched} ({100*coverage:.1f}%)  |  "
          f"Skipped (len mismatch): {n_mismatch}", flush=True)
    return events


# ── Step 4: Contingency table ─────────────────────────────────────────────────

def build_table(events):
    """Returns (counts dict, expected dict, residuals dict, chi2, p)."""
    counts = defaultdict(lambda: defaultdict(int))
    for ev in events:
        counts[ev['gate_type']][ev['zone']] += 1

    # Fill zeros
    table = {r: {c: counts[r][c] for c in ZONE_COLS} for r in GATE_ROWS}

    # Row/col totals
    row_totals = {r: sum(table[r].values()) for r in GATE_ROWS}
    col_totals = {c: sum(table[r][c] for r in GATE_ROWS) for c in ZONE_COLS}
    N = sum(row_totals.values())

    if N == 0:
        return table, {}, {}, float('nan'), float('nan')

    expected = {r: {c: row_totals[r] * col_totals[c] / N for c in ZONE_COLS} for r in GATE_ROWS}
    residuals = {}
    for r in GATE_ROWS:
        residuals[r] = {}
        for c in ZONE_COLS:
            e = expected[r][c]
            o = table[r][c]
            residuals[r][c] = (o - e) / math.sqrt(e) if e > 0 else float('nan')

    # Chi-squared on T1 vs T2 rows only (drop unclassified, drop not_in_pythia col for cleanliness)
    test_rows = ['T1', 'T2']
    test_cols = [c for c in ZONE_COLS if c != 'not_in_pythia']
    obs = np.array([[table[r][c] for c in test_cols] for r in test_rows])
    # Drop columns where both rows are zero
    nonzero_cols = [j for j in range(len(test_cols)) if obs[:, j].sum() > 0]
    obs = obs[:, nonzero_cols]
    if obs.shape[1] >= 2 and obs.sum() > 0:
        chi2, p, dof, _ = stats.chi2_contingency(obs)
    else:
        chi2, p = float('nan'), float('nan')

    return table, expected, residuals, chi2, p


def print_table(table, expected, residuals, chi2, p, label=""):
    hdr = f"{'':12s}" + "".join(f"{c:>16s}" for c in ZONE_COLS)
    print(f"\n{'─'*len(hdr)}")
    if label:
        print(f"  {label}")
    print("\nCounts:")
    print(hdr)
    for r in GATE_ROWS:
        row_total = sum(table[r].values())
        row = f"{r:12s}" + "".join(f"{table[r][c]:>16d}" for c in ZONE_COLS) + f"  | n={row_total}"
        print(row)
    print("\nPearson residuals (O−E)/√E  [> +2 or < −2 noteworthy]:")
    print(hdr)
    for r in GATE_ROWS:
        vals = []
        for c in ZONE_COLS:
            v = residuals.get(r, {}).get(c, float('nan'))
            vals.append(f"{v:>+16.2f}" if not math.isnan(v) else f"{'nan':>16s}")
        print(f"{r:12s}" + "".join(vals))
    if not math.isnan(chi2):
        print(f"\nChi-squared (T1 vs T2, dropping not_in_pythia): χ²={chi2:.2f}  p={p:.3e}")


def top_tokens_by_cell(events, gate_type, zone, n=15):
    from collections import Counter
    strs = [ev['token_str'] for ev in events
            if ev['gate_type'] == gate_type and ev['zone'] == zone]
    return Counter(strs).most_common(n)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Step 1: Building Pythia zone map...", flush=True)
    freq_rank     = get_freq_ranks()
    string_to_zone = build_zone_map(freq_rank)

    print("\nStep 2/3: Processing completions and detecting gates...", flush=True)
    events = process_logs(string_to_zone, theta_low=THETA_LOW)

    print("\nStep 4: Contingency table (primary — θ_low=0.15)...", flush=True)
    table, expected, residuals, chi2, p = build_table(events)
    print_table(table, expected, residuals, chi2, p, label="Primary (θ_low=0.15)")

    print("\nTop tokens — T2 × Q3:")
    for tok, cnt in top_tokens_by_cell(events, 'T2', 'Q3'):
        print(f"  {repr(tok):30s}  n={cnt}")

    print("\nTop tokens — T1 × Q1:")
    for tok, cnt in top_tokens_by_cell(events, 'T1', 'Q1'):
        print(f"  {repr(tok):30s}  n={cnt}")

    print("\nTop tokens — T2 × interior:")
    for tok, cnt in top_tokens_by_cell(events, 'T2', 'interior'):
        print(f"  {repr(tok):30s}  n={cnt}")

    # ── Sensitivity sweep ──────────────────────────────────────────────────────
    print("\nSensitivity sweep over θ_low:", flush=True)
    sweep_results = []
    for th in SENSITIVITY_THETA_LOW:
        ev2 = process_logs(string_to_zone, theta_low=th)
        t2, e2, r2, c2, p2 = build_table(ev2)
        t2_q3 = r2.get('T2', {}).get('Q3', float('nan'))
        t1_q1 = r2.get('T1', {}).get('Q1', float('nan'))
        n_t2  = sum(t2['T2'].values())
        n_t1  = sum(t2['T1'].values())
        sweep_results.append({'theta_low': th, 'T2_Q3_residual': t2_q3,
                              'T1_Q1_residual': t1_q1, 'n_T2': n_t2, 'n_T1': n_t1,
                              'chi2': c2, 'p': p2})
        sign = "+" if t2_q3 > 0 else "-"
        print(f"  θ_low={th:.2f}  T2×Q3={t2_q3:+.2f}  T1×Q1={t1_q1:+.2f}"
              f"  n_T1={n_t1}  n_T2={n_t2}  χ²={c2:.1f}  p={p2:.3e}  sign(T2×Q3)={sign}")

    # ── Save ──────────────────────────────────────────────────────────────────
    out = {
        'parameters': {
            'theta_gate': THETA_GATE,
            'theta_prom': THETA_PROM,
            'theta_low':  THETA_LOW,
            'theta_high': THETA_HIGH,
            'post_window': list(POST_WIN),
        },
        'primary': {
            'counts':    {r: dict(table[r]) for r in GATE_ROWS},
            'expected':  {r: {c: expected[r][c] for c in ZONE_COLS} for r in GATE_ROWS},
            'residuals': {r: {c: (residuals[r][c] if not math.isnan(residuals[r][c]) else None)
                              for c in ZONE_COLS} for r in GATE_ROWS},
            'chi2': chi2 if not math.isnan(chi2) else None,
            'p':    p    if not math.isnan(p)    else None,
        },
        'sensitivity_sweep': sweep_results,
        'predictions': {
            'T2_Q3': 'positive residual (loaded wildcards precede domain commitment)',
            'T1_Q1': 'positive residual (empty wildcards: dwell without commitment)',
            'T2_Q1': 'negative residual',
            'T1_Q3': 'negative residual',
            'both_interior': 'negative residual (gate token is at boundary, not interior)',
        },
    }
    out_path = OUT_DIR / "contingency.json"
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {out_path}", flush=True)


if __name__ == "__main__":
    main()
