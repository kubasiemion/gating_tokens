"""
run.py — h_start gap audit
classifier/experiments/06_h_start_audit/

Tests whether the published h_start gap (~0.201) between reasoning and bullshit
regimes is a stable population-level invariant or a small-sample artifact of two
hand-picked prompts (perpetuity vs forecasting, N=3 each).

Uses only existing labeled records from responses_consolidated.jsonl — no new
API calls required.

Usage:
    cd classifier
    python experiments/06_h_start_audit/run.py
"""

import json, sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.stats import mannwhitneyu
from collections import defaultdict

ROOT = Path(__file__).parents[2]
HERE = Path(__file__).parent
DATA = ROOT / 'data/responses_consolidated.jsonl'
RES  = HERE / 'results.jsonl'

SIGMA_H    = 12     # matches model_comparison.py definition of h_start
H_START_N  = 20     # tokens averaged for h_start
N_BOOT     = 10000
RNG        = np.random.default_rng(42)


def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())


def h_start(top_lps):
    H_raw = np.array([token_entropy(t) for t in top_lps])
    H_s   = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    return float(H_s[:H_START_N].mean())


def bootstrap_gap(a, b, n=N_BOOT):
    """Bootstrap CI on mean(b) - mean(a). Returns (gap, lo95, hi95)."""
    a, b = np.array(a), np.array(b)
    diffs = np.array([
        RNG.choice(b, len(b), replace=True).mean() -
        RNG.choice(a, len(a), replace=True).mean()
        for _ in range(n)
    ])
    return float(b.mean() - a.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# ── load labeled records ──────────────────────────────────────────────────────
print('Loading data...')
records = []
with open(DATA) as f:
    for line in f:
        d = json.loads(line)
        regime = d.get('regime')
        if regime not in ('reasoning', 'bullshit'):
            continue
        top_lps = d.get('top_logprobs')
        if not top_lps or len(top_lps) < H_START_N:
            continue
        hs = h_start(top_lps)
        records.append({
            'uid':        d.get('uid', ''),
            'model':      d.get('model', ''),
            'regime':     regime,
            'originator': d.get('originator', 'unknown'),
            'h_start':    hs,
            'n_tokens':   len(top_lps),
        })

with open(RES, 'w') as f:
    for r in records:
        f.write(json.dumps(r) + '\n')
print(f'Written: {RES}  ({len(records)} records)\n')

# ── model × regime summary ────────────────────────────────────────────────────
by_model_regime = defaultdict(list)
for r in records:
    by_model_regime[(r['model'], r['regime'])].append(r['h_start'])

print('── h_start by model × regime ────────────────────────────────────────────')
print(f'{"model":<25}  {"regime":<10}  {"n":>4}  {"mean":>7}  {"SD":>7}  {"min":>7}  {"max":>7}')
print('-' * 72)
for (model, regime) in sorted(by_model_regime.keys()):
    vals = np.array(by_model_regime[(model, regime)])
    print(f'{model:<25}  {regime:<10}  {len(vals):>4}  {vals.mean():>7.4f}  {vals.std():>7.4f}  {vals.min():>7.4f}  {vals.max():>7.4f}')

# ── gap + bootstrap CI per model ──────────────────────────────────────────────
print()
print('── Gap (bullshit − reasoning) with 95% bootstrap CI ─────────────────────')
print(f'{"model":<25}  {"n_R":>4}  {"n_B":>4}  {"gap":>7}  {"CI_lo":>7}  {"CI_hi":>7}  {"contains 0.201?"}')
print('-' * 80)

REFERENCE = 0.201
for model in ['gpt-4o', 'gemini-2.5-flash']:
    r_vals = by_model_regime.get((model, 'reasoning'), [])
    b_vals = by_model_regime.get((model, 'bullshit'),  [])
    if len(r_vals) < 5 or len(b_vals) < 5:
        print(f'{model:<25}  insufficient data')
        continue
    gap, lo, hi = bootstrap_gap(r_vals, b_vals)
    contains = 'YES' if lo <= REFERENCE <= hi else 'NO'
    print(f'{model:<25}  {len(r_vals):>4}  {len(b_vals):>4}  {gap:>7.4f}  {lo:>7.4f}  {hi:>7.4f}  {contains}')

# ── CI overlap between models ─────────────────────────────────────────────────
print()
print('── Cross-model CI comparison ────────────────────────────────────────────')
gaps = {}
for model in ['gpt-4o', 'gemini-2.5-flash']:
    r_vals = by_model_regime.get((model, 'reasoning'), [])
    b_vals = by_model_regime.get((model, 'bullshit'),  [])
    if len(r_vals) >= 5 and len(b_vals) >= 5:
        gaps[model] = bootstrap_gap(r_vals, b_vals)

if len(gaps) == 2:
    g1, lo1, hi1 = gaps['gpt-4o']
    g2, lo2, hi2 = gaps['gemini-2.5-flash']
    overlap = lo1 <= hi2 and lo2 <= hi1
    print(f'  GPT-4o:       gap={g1:.4f}  [{lo1:.4f}, {hi1:.4f}]')
    print(f'  Flash:        gap={g2:.4f}  [{lo2:.4f}, {hi2:.4f}]')
    print(f'  CIs overlap:  {"YES" if overlap else "NO"}')

# ── MW test ───────────────────────────────────────────────────────────────────
print()
print('── Mann-Whitney (reasoning vs bullshit, per model) ──────────────────────')
print(f'{"model":<25}  {"U":>10}  {"p":>10}')
print('-' * 50)
for model in ['gpt-4o', 'gemini-2.5-flash']:
    r_vals = by_model_regime.get((model, 'reasoning'), [])
    b_vals = by_model_regime.get((model, 'bullshit'),  [])
    if len(r_vals) < 5 or len(b_vals) < 5:
        continue
    U, p = mannwhitneyu(r_vals, b_vals, alternative='two-sided')
    print(f'{model:<25}  {U:>10.1f}  {p:>10.4f}')

# ── Münchhausen probe: gap by originator (GPT-4o only) ───────────────────────
print()
print('── Münchhausen probe: gap by originator (GPT-4o) ────────────────────────')
print(f'{"originator":<20}  {"n_R":>4}  {"n_B":>4}  {"gap":>7}  {"CI_lo":>7}  {"CI_hi":>7}')
print('-' * 65)

gpt_records = [r for r in records if r['model'] == 'gpt-4o']
by_orig = defaultdict(lambda: defaultdict(list))
for r in gpt_records:
    by_orig[r['originator']][r['regime']].append(r['h_start'])

for orig in sorted(by_orig.keys()):
    r_vals = by_orig[orig].get('reasoning', [])
    b_vals = by_orig[orig].get('bullshit',  [])
    if len(r_vals) < 5 or len(b_vals) < 5:
        print(f'{orig:<20}  {len(r_vals):>4}  {len(b_vals):>4}  (too few)')
        continue
    gap, lo, hi = bootstrap_gap(r_vals, b_vals)
    print(f'{orig:<20}  {len(r_vals):>4}  {len(b_vals):>4}  {gap:>7.4f}  {lo:>7.4f}  {hi:>7.4f}')

# ── within-regime variance check ─────────────────────────────────────────────
print()
print('── Within-regime variance vs gap (GPT-4o) ───────────────────────────────')
for model in ['gpt-4o', 'gemini-2.5-flash']:
    r_vals = np.array(by_model_regime.get((model, 'reasoning'), []))
    b_vals = np.array(by_model_regime.get((model, 'bullshit'),  []))
    if len(r_vals) < 5 or len(b_vals) < 5:
        continue
    gap = b_vals.mean() - r_vals.mean()
    pooled_sd = np.sqrt((r_vals.var() + b_vals.var()) / 2)
    d = gap / pooled_sd if pooled_sd > 0 else float('nan')
    print(f'  {model:<25}  gap={gap:.4f}  pooled_SD={pooled_sd:.4f}  d={d:.2f}')

print()
print('Reference: published gap = 0.201 (N=3 per cell, perpetuity vs forecasting)')
