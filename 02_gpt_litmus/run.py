"""
run.py — boundary-triggered regime switch analysis
classifier/experiments/gpt_litmus/

Reads responses.jsonl. For each response:
  1. Locates [S1][S2][S3] marker positions in token space.
  2. Computes H and tail mass per token.
  3. Runs trajectory classifier → section states.
  4. Aggregates boundary-triggered averages around [S2] and [S3].

Three independent observables: H, tail mass, classifier state.
Core window: tokens 25–85 after each marker.
Boundary window: ±40 tokens around each marker.

Usage:
    cd classifier
    python experiments/gpt_litmus/run.py
"""

import json, sys, numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from collections import defaultdict

ROOT = Path(__file__).parents[2]
HERE = Path(__file__).parent
DATA = HERE / 'responses.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from trajectory_clf import TrajectoryClassifier
import torch

SIGMA         = 4
CLF_TEMP      = 2.0
BOUNDARY_WIN  = 40    # tokens each side of marker for triggered average
TRANSITION    = 25    # tokens after marker: excluded from core
CORE_END      = 85    # tokens after marker: core window ends here
STATE_ORDER   = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']
STATE_IDX     = {s: i for i, s in enumerate(STATE_ORDER)}
TEMPLATES     = ['FIF', 'IFI', 'FCF']
MARKERS       = ['[S1]', '[S2]', '[S3]']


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


def find_marker_positions(tokens):
    """Return dict {marker: token_index} for each [S1][S2][S3] found."""
    positions = {}
    # markers may be split across tokens; search in reconstructed text windows
    text_so_far = ''
    cum_lengths = [0]
    for t in tokens:
        text_so_far += t
        cum_lengths.append(len(text_so_far))

    for marker in MARKERS:
        idx = text_so_far.find(marker)
        if idx == -1:
            continue
        # find the token index where this char position falls
        for ti in range(len(tokens)):
            if cum_lengths[ti] <= idx < cum_lengths[ti + 1]:
                positions[marker] = ti
                break
    return positions


def section_state_per_token(sections, n_tokens):
    """Return array of state indices, one per token."""
    states = np.full(n_tokens, -1, dtype=int)
    for sec in sections:
        s, e = sec['start'], sec['end']
        idx = STATE_IDX.get(sec['state_name'], -1)
        states[s:e] = idx
    return states


print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()

# ── per-response processing ────────────────────────────────────────────────────
# triggered_H[template][marker_key]  = list of arrays (len=2*BOUNDARY_WIN+1)
triggered_H   = defaultdict(lambda: defaultdict(list))
triggered_TM  = defaultdict(lambda: defaultdict(list))
triggered_ST  = defaultdict(lambda: defaultdict(list))

# core-window summaries per section per template
core_H   = defaultdict(lambda: defaultdict(list))   # [template][section_idx]
core_TM  = defaultdict(lambda: defaultdict(list))
core_ST  = defaultdict(lambda: defaultdict(list))

n_resp = 0; n_skipped = 0; marker_miss = 0

with open(DATA) as f:
    for line in f:
        d = json.loads(line)
        tokens  = d.get('tokens', [])
        lps     = d['logprobs']
        top_lps = d['top_logprobs']
        tmpl    = d['template']

        if not top_lps or len(top_lps) < 50:
            n_skipped += 1
            continue

        n_resp += 1
        n = len(top_lps)

        H_raw  = np.array([token_entropy(t) for t in top_lps])
        TM_raw = np.array([tail_mass(t)      for t in top_lps])
        H_sm   = gaussian_filter1d(H_raw,  sigma=SIGMA)
        TM_sm  = gaussian_filter1d(TM_raw, sigma=SIGMA)

        clf     = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        ST      = section_state_per_token(clf['sections'], n)

        marker_pos = find_marker_positions(tokens) if tokens else {}
        if len(marker_pos) < 3:
            marker_miss += 1

        # boundary-triggered averages around [S2] and [S3]
        for marker in ['[S2]', '[S3]']:
            if marker not in marker_pos:
                continue
            pos = marker_pos[marker]
            lo  = pos - BOUNDARY_WIN
            hi  = pos + BOUNDARY_WIN + 1
            if lo < 0 or hi > n:
                continue
            triggered_H[tmpl][marker].append(H_sm[lo:hi])
            triggered_TM[tmpl][marker].append(TM_sm[lo:hi])
            triggered_ST[tmpl][marker].append(ST[lo:hi].astype(float))

        # core-window summaries per section (S1=0, S2=1, S3=2)
        for sec_idx, marker in enumerate(MARKERS):
            if marker not in marker_pos:
                continue
            pos  = marker_pos[marker]
            core_s = pos + TRANSITION
            core_e = pos + CORE_END
            if core_e > n:
                continue
            core_H[tmpl][sec_idx].extend(H_sm[core_s:core_e].tolist())
            core_TM[tmpl][sec_idx].extend(TM_sm[core_s:core_e].tolist())
            valid_st = ST[core_s:core_e]
            valid_st = valid_st[valid_st >= 0]
            core_ST[tmpl][sec_idx].extend(valid_st.tolist())

print(f'{n_resp} responses processed  ({n_skipped} skipped, '
      f'{marker_miss} with missing markers)\n')

# ── write per-token results ────────────────────────────────────────────────────
out_recs = []
with open(DATA) as f:
    for line in f:
        d = json.loads(line)
        tokens  = d.get('tokens', [])
        lps     = d['logprobs']
        top_lps = d['top_logprobs']
        if not top_lps or len(top_lps) < 50:
            continue
        n = len(top_lps)
        H_sm   = gaussian_filter1d(
            [token_entropy(t) for t in top_lps], sigma=SIGMA)
        TM_sm  = gaussian_filter1d(
            [tail_mass(t)      for t in top_lps], sigma=SIGMA)
        clf    = traj_clf.classify(lps, top_lps, nn_model=nn_model)
        ST     = section_state_per_token(clf['sections'], n)
        mpos   = find_marker_positions(tokens) if tokens else {}
        out_recs.append({
            'uid':        d['uid'],
            'template':   d['template'],
            'run':        d['run'],
            'n_tokens':   n,
            'marker_pos': {k: int(v) for k, v in mpos.items()},
            'regime':     clf['label'],
            'H_sm':       H_sm.tolist(),
            'TM_sm':      TM_sm.tolist(),
            'states':     ST.tolist(),
        })

out = HERE / 'results.jsonl'
with open(out, 'w') as f:
    for r in out_recs:
        f.write(json.dumps(r) + '\n')
print(f'Written: {out}\n')

# ── Table 1: core-window H and tail mass by section × template ────────────────
print('── Core-window H by section × template ─────────────────────────')
print(f'{"template":<8}' + ''.join(f'  {"S"+str(i+1):>8}' for i in range(3)))
print('-' * 32)
for tmpl in TEMPLATES:
    row = f'{tmpl:<8}'
    for si in range(3):
        vals = core_H[tmpl].get(si, [])
        row += f'  {np.mean(vals):8.4f}' if vals else f'  {"—":>8}'
    print(row)

print()
print('── Core-window tail mass by section × template ──────────────────')
print(f'{"template":<8}' + ''.join(f'  {"S"+str(i+1):>8}' for i in range(3)))
print('-' * 32)
for tmpl in TEMPLATES:
    row = f'{tmpl:<8}'
    for si in range(3):
        vals = core_TM[tmpl].get(si, [])
        row += f'  {np.mean(vals):8.4f}' if vals else f'  {"—":>8}'
    print(row)

# ── Table 2: dominant state per section × template ────────────────────────────
print()
print('── Dominant classifier state per section × template ─────────────')
for tmpl in TEMPLATES:
    print(f'  {tmpl}:')
    for si in range(3):
        vals = core_ST[tmpl].get(si, [])
        if not vals:
            print(f'    S{si+1}: no data')
            continue
        counts = np.bincount(np.array(vals, dtype=int), minlength=4)
        total  = counts.sum()
        dist   = '  '.join(f'{STATE_ORDER[j][:8]}={counts[j]/total*100:.0f}%'
                           for j in range(4) if counts[j] > 0)
        print(f'    S{si+1}: {dist}')

# ── Table 3: boundary-triggered average summary ───────────────────────────────
print()
print('── Boundary-triggered average: mean H in pre/post window ────────')
print(f'{"template":<8}  {"marker":<6}  {"pre(-40:-5)":>12}  '
      f'{"post(+5:+40)":>13}  {"delta":>8}')
print('-' * 56)
for tmpl in TEMPLATES:
    for marker in ['[S2]', '[S3]']:
        arrays = triggered_H[tmpl].get(marker, [])
        if not arrays:
            continue
        avg = np.mean(np.stack(arrays), axis=0)
        mid = BOUNDARY_WIN
        pre  = avg[mid-40:mid-5].mean()
        post = avg[mid+5:mid+40].mean()
        delta = post - pre
        print(f'{tmpl:<8}  {marker:<6}  {pre:12.4f}  {post:13.4f}  {delta:8.4f}')
