"""
run.py — original vs continuation suppression profile comparison
classifier/experiments/continuation/

For each response pair (original, continuation):
  1. Runs trajectory classifier on both.
  2. Computes loops/100t and tail mass per section per condition.
  3. Compares state distribution and suppression profiles.

Primary question: does wired_tight occupancy and loops/100t differ
between original generation and continuation of own output?

Usage:
    cd classifier
    python experiments/continuation/run.py
"""

import json, sys, numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import mannwhitneyu
from collections import defaultdict

ROOT = Path(__file__).parents[2]
HERE = Path(__file__).parent
DATA = HERE / 'responses.jsonl'
CONS = ROOT / 'data/responses_consolidated.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from trajectory_clf import TrajectoryClassifier
import torch

SIGMA        = 4
PROMINENCE   = 0.05
CLF_TEMP     = 2.0
SKIP_TOKENS  = 30    # exclude from start of generated conditions (transition zone)
STATE_ORDER  = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']
CONDITIONS   = ['original', 'continuation', 'control']
# 'fresh' records in responses.jsonl are control prefixes, not analysed directly

# NOTE: The trajectory classifier was trained on original generation dynamics.
# Its state assignments may not transfer to continuation/control regimes.
# H and tail mass are raw per-token statistics and are the PRIMARY observables.
# Classifier state is SECONDARY — reported for reference, not as primary evidence.


def load_nn():
    nn = CombinedPrototypeClassifier(2, temperature=CLF_TEMP)
    nn.load_state_dict(torch.load(
        ROOT / 'model/checkpoints_binary/best.pt', map_location='cpu'))
    nn.eval()
    return nn


def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())


def tail_mass(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(1.0 - ps[0])


def section_loops(top_lps_section):
    n = len(top_lps_section)
    if n < 10:
        return float('nan')
    H = gaussian_filter1d([token_entropy(t) for t in top_lps_section], sigma=SIGMA)
    peaks, _ = find_peaks(H, prominence=PROMINENCE)
    return len(peaks) / n * 100


def process_response(lps, top_lps, nn_model, traj_clf, skip=0):
    """Returns list of section records. skip: ignore first N tokens."""
    if not top_lps or len(top_lps) < 20:
        return []
    if skip:
        lps     = lps[skip:]
        top_lps = top_lps[skip:]
    if len(top_lps) < 20:
        return []
    clf      = traj_clf.classify(lps, top_lps, nn_model=nn_model)
    sections = clf['sections']
    records  = []
    for sec in sections:
        s, e = sec['start'], sec['end']
        lpt  = section_loops(top_lps[s:e])
        tm   = np.mean([tail_mass(t) for t in top_lps[s:e]]) if e > s else float('nan')
        records.append({
            'state':        sec['state_name'],
            'duration':     e - s,
            'loops_per100': lpt,
            'tail_mass':    float(tm),
            'mean_H':       sec['mean_H'],
        })
    return records


print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

# ── load original logprobs from consolidated corpus ────────────────────────────
orig_by_uid = {}
with open(CONS) as f:
    for line in f:
        d = json.loads(line)
        if d.get('model') == 'gpt-4o' and d.get('top_logprobs'):
            orig_by_uid[d['uid']] = d

# ── load generated conditions (continuation + control) ────────────────────────
generated = defaultdict(dict)   # origin_uid -> {condition: record}
if DATA.exists():
    with open(DATA) as f:
        for line in f:
            d = json.loads(line)
            rt = d.get('record_type', d.get('condition'))
            if rt in ('continuation', 'control'):
                generated[d['origin_uid']][rt] = d

# ── process all three conditions ───────────────────────────────────────────────
sections = defaultdict(lambda: defaultdict(list))  # condition -> state -> [recs]
n_triplets = 0

for origin_uid, cond_dict in generated.items():
    if origin_uid not in orig_by_uid:
        continue
    orig = orig_by_uid[origin_uid]

    orig_recs = process_response(
        orig['logprobs'], orig['top_logprobs'], nn_model, traj_clf, skip=0)
    for r in orig_recs:
        sections['original'][r['state']].append(r)

    for cond in ('continuation', 'control'):
        if cond not in cond_dict:
            continue
        d = cond_dict[cond]
        recs = process_response(
            d['logprobs'], d['top_logprobs'], nn_model, traj_clf,
            skip=SKIP_TOKENS)
        for r in recs:
            sections[cond][r['state']].append(r)

    n_triplets += 1

print(f'{n_triplets} triplets processed\n')

# ── write results ──────────────────────────────────────────────────────────────
out_recs = []
for cond in CONDITIONS:
    for state, recs in sections[cond].items():
        for r in recs:
            out_recs.append({'condition': cond, **r})

out = HERE / 'results.jsonl'
with open(out, 'w') as f:
    for r in out_recs:
        f.write(json.dumps(r) + '\n')
print(f'Written: {out}\n')

def med(recs, key):
    v = [r[key] for r in recs if not np.isnan(r[key])]
    return np.median(v) if v else float('nan')

def vals(recs, key):
    return [r[key] for r in recs if not np.isnan(r[key])]

# ── Table 1 (PRIMARY): H by state × condition ─────────────────────────────────
print('── [PRIMARY] mean_H by state × condition ────────────────────────')
print(f'{"state":<20}' + ''.join(f'  {c:>13}' for c in CONDITIONS) +
      '  cont-orig  ctrl-orig')
print('-' * 80)
for st in STATE_ORDER:
    row = f'{st:<20}'
    medians = {}
    for cond in CONDITIONS:
        recs = sections[cond].get(st, [])
        m = med(recs, 'mean_H')
        medians[cond] = m
        row += f'  {m:13.4f}' if not np.isnan(m) else f'  {"—":>13}'
    d_cont = medians.get('continuation', float('nan')) - medians.get('original', float('nan'))
    d_ctrl = medians.get('control',      float('nan')) - medians.get('original', float('nan'))
    row += f'  {d_cont:9.4f}  {d_ctrl:9.4f}'
    print(row)

# ── Table 2 (PRIMARY): tail mass by state × condition ────────────────────────
print()
print('── [PRIMARY] tail mass by state × condition ─────────────────────')
print(f'{"state":<20}' + ''.join(f'  {c:>13}' for c in CONDITIONS) +
      '  cont-orig  ctrl-orig')
print('-' * 80)
for st in STATE_ORDER:
    row = f'{st:<20}'
    medians = {}
    for cond in CONDITIONS:
        recs = sections[cond].get(st, [])
        m = med(recs, 'tail_mass')
        medians[cond] = m
        row += f'  {m:13.4f}' if not np.isnan(m) else f'  {"—":>13}'
    d_cont = medians.get('continuation', float('nan')) - medians.get('original', float('nan'))
    d_ctrl = medians.get('control',      float('nan')) - medians.get('original', float('nan'))
    row += f'  {d_cont:9.4f}  {d_ctrl:9.4f}'
    print(row)

# ── Table 3 (PRIMARY): loops/100t by state × condition ───────────────────────
print()
print('── [PRIMARY] loops/100t by state × condition ────────────────────')
print(f'{"state":<20}' + ''.join(f'  {c:>13}' for c in CONDITIONS) +
      '  cont-orig  ctrl-orig  p(C vs O)  p(C vs K)')
print('-' * 100)
for st in STATE_ORDER:
    row = f'{st:<20}'
    medians = {}; all_vals = {}
    for cond in CONDITIONS:
        recs = sections[cond].get(st, [])
        v = vals(recs, 'loops_per100')
        all_vals[cond] = v
        m = np.median(v) if v else float('nan')
        medians[cond] = m
        row += f'  {m:13.3f}' if not np.isnan(m) else f'  {"—":>13}'
    d_cont = medians.get('continuation', float('nan')) - medians.get('original', float('nan'))
    d_ctrl = medians.get('control',      float('nan')) - medians.get('original', float('nan'))
    row += f'  {d_cont:9.3f}  {d_ctrl:9.3f}'
    o_v = all_vals.get('original', [])
    c_v = all_vals.get('continuation', [])
    k_v = all_vals.get('control', [])
    if o_v and c_v:
        _, p_co = mannwhitneyu(o_v, c_v, alternative='two-sided')
        row += f'  {p_co:9.4f}'
    else:
        row += f'  {"—":>9}'
    if c_v and k_v:
        _, p_ck = mannwhitneyu(c_v, k_v, alternative='two-sided')
        sig = '*' if p_ck < 0.05 else ''
        row += f'  {p_ck:9.4f}{sig}'
    print(row)

# ── Table 4 (SECONDARY): state mix by condition ───────────────────────────────
print()
print('── [SECONDARY — classifier calibration uncertain] State mix ──────')
print(f'{"state":<20}' + ''.join(f'  {c:>13}' for c in CONDITIONS))
print('-' * 62)
n_by_cond = {c: sum(len(v) for v in sections[c].values()) for c in CONDITIONS}
for st in STATE_ORDER:
    row = f'{st:<20}'
    for cond in CONDITIONS:
        n   = len(sections[cond].get(st, []))
        tot = n_by_cond.get(cond, 0)
        row += f'  {n/tot*100:12.1f}%' if tot else f'  {"—":>13}'
    print(row)
print('  (State labels may not transfer to continuation/control regimes)')

print()
for cond in CONDITIONS:
    n = n_by_cond.get(cond, 0)
    print(f'  n_sections [{cond}] = {n}')
