"""
sentence_phase/run.py
carrier_freq/sentence_phase/

Tests whether carrier-frequency H minima are phase-locked to sentence boundaries,
and how that relationship changes across committed/uncommitted states.

Three questions:
  1. Do H troughs coincide with full stops? (phase-locking)
  2. Do longer sentences have higher H peaks? (amplitude ~ sentence length)
  3. How do (1) and (2) vary across wired_tight / wired_prose / shallow_vacuum / deep_vacuum?

Uses EN responses from the crosslingual corpus.
Token strings recovered via tiktoken (verified 1:1 alignment with logprob array).

Usage:
    cd classifier
    python experiments/01_carrier_freq/08_sentence_phase/run.py
"""

import json, sys
import numpy as np
import tiktoken
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, kruskal
from collections import defaultdict

ROOT  = Path(__file__).parents[3]
HERE  = Path(__file__).parent
CROSS = ROOT / 'experiments/01_carrier_freq/02_crosslingual/responses_crosslingual.jsonl'

sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from trajectory_clf import TrajectoryClassifier
import torch

SIGMA_H     = 4
T_C         = 33.3
PROMINENCE  = 0.05
CLF_TEMP    = 2.0
LANG        = 'en'
STATE_ORDER = ['wired_tight', 'wired_prose', 'shallow_vacuum', 'deep_vacuum']

def load_nn():
    nn = CombinedPrototypeClassifier(2, temperature=CLF_TEMP)
    nn.load_state_dict(torch.load(ROOT / 'model/checkpoints_binary/best.pt', map_location='cpu'))
    nn.eval()
    return nn

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def is_sentence_end(tok):
    t = tok.strip()
    if not t: return False
    if t in {'.', '?', '!', '."', '?"', '!"', '.)'}:
        return True
    if t[-1] in {'.', '?', '!'} and len(t) >= 2:
        if len(t) == 2 and t[0].isupper(): return False
        if t.lower().rstrip('.') in {'e.g', 'i.e', 'fig', 'eq', 'vs', 'approx',
                                      'cf', 'et al', 'no', 'vol', 'pp', 'dr',
                                      'mr', 'ms', 'prof', 'inc', 'ltd', 'jan',
                                      'feb', 'mar', 'apr', 'jun', 'jul', 'aug',
                                      'sep', 'oct', 'nov', 'dec'}: return False
        return True
    return False

print('Loading classifiers...')
nn_model = load_nn()
traj_clf = TrajectoryClassifier()
enc      = tiktoken.encoding_for_model('gpt-4o')

# ── per-response analysis ────────────────────────────────────────────────────
# keyed by state
stop_cycle_pos  = defaultdict(list)   # phase of full stop in carrier cycle
sentence_data   = defaultdict(list)   # (length, h_range, h_peak)
stop_h_vals     = defaultdict(list)
nonstop_h_vals  = defaultdict(list)
trough_depths   = defaultdict(list)

ALL = '__all__'
n_responses = 0

with open(CROSS) as f:
    for line in f:
        d = json.loads(line)
        if d.get('language') != LANG: continue
        top_lps = d.get('top_logprobs')
        lps     = d.get('logprobs')
        if not top_lps or len(top_lps) < 40: continue

        tok_ids  = enc.encode(d['text'])
        if len(tok_ids) != len(top_lps): continue
        tok_strs = [enc.decode([t]) for t in tok_ids]

        # classify into sections
        clf = traj_clf.classify(lps, top_lps, nn_model=nn_model)

        # build token → state map
        n = len(top_lps)
        tok_state = ['unknown'] * n
        for sec in clf['sections']:
            for i in range(sec['start'], min(sec['end'], n)):
                tok_state[i] = sec['state_name']

        # H signal and carrier troughs
        H_raw = np.array([token_entropy(t) for t in top_lps])
        H_s   = gaussian_filter1d(H_raw, sigma=SIGMA_H)
        troughs, _ = find_peaks(-H_s, prominence=PROMINENCE)
        if len(troughs) < 2: continue

        stops = np.array([i for i, t in enumerate(tok_strs) if is_sentence_end(t)])
        if len(stops) < 3: continue

        n_responses += 1
        trough_arr = np.array(troughs)

        # ── full stop phase within carrier cycle ──
        for sp in stops:
            before = trough_arr[trough_arr <= sp]
            after  = trough_arr[trough_arr >  sp]
            if len(before) == 0 or len(after) == 0: continue
            t0, t1 = before[-1], after[0]
            phase  = (sp - t0) / (t1 - t0)
            st     = tok_state[sp]
            stop_cycle_pos[ALL].append(float(phase))
            stop_cycle_pos[st].append(float(phase))

        # ── H at stop vs non-stop, per state ──
        stop_set = set(stops.tolist())
        for i, h in enumerate(H_s):
            st = tok_state[i]
            if i in stop_set:
                stop_h_vals[ALL].append(h)
                stop_h_vals[st].append(h)
            else:
                nonstop_h_vals[ALL].append(h)
                nonstop_h_vals[st].append(h)

        # ── sentence length vs H range, majority state per sentence ──
        boundaries = np.concatenate([[0], stops, [len(tok_strs)-1]])
        for k in range(len(boundaries)-1):
            s, e = int(boundaries[k]), int(boundaries[k+1])
            if e - s < 3: continue
            seg_H  = H_s[s:e]
            # majority state in sentence
            states_in_seg = [tok_state[i] for i in range(s, e) if tok_state[i] != 'unknown']
            if not states_in_seg: continue
            majority = max(set(states_in_seg), key=states_in_seg.count)
            rec = {'length':  e - s,
                   'h_peak':  float(np.max(seg_H)),
                   'h_range': float(np.max(seg_H) - np.min(seg_H))}
            sentence_data[ALL].append(rec)
            sentence_data[majority].append(rec)

        # ── trough depths per state ──
        for tr in troughs:
            st = tok_state[tr]
            trough_depths[ALL].append(float(H_s[tr]))
            trough_depths[st].append(float(H_s[tr]))

print(f'Responses analysed: {n_responses}\n')

# ── helpers ──────────────────────────────────────────────────────────────────
def phase_excess(pos_list):
    """fraction in [0.75, 1.0] relative to expected 0.25"""
    arr = np.array(pos_list)
    if len(arr) == 0: return float('nan'), 0
    frac = (arr >= 0.75).mean()
    return frac, len(arr)

def corr_length_range(recs):
    if len(recs) < 10: return float('nan'), float('nan'), float('nan')
    L = np.array([r['length'] for r in recs])
    R = np.array([r['h_range'] for r in recs])
    r, p = pearsonr(L, R)
    return r, p, len(recs)

def stop_vs_nonstop(stop_h, nstop_h):
    if len(stop_h) < 5 or len(nstop_h) < 5: return float('nan'), float('nan'), float('nan'), float('nan')
    stat, p = mannwhitneyu(stop_h, nstop_h, alternative='less')
    return float(np.mean(stop_h)), float(np.mean(nstop_h)), stat, p

# ── Report ────────────────────────────────────────────────────────────────────
states_report = [ALL] + STATE_ORDER

print('── Q1: H at full stops vs other tokens ─────────────────────────────────')
print(f'{"state":<20}  {"H_stop":>7}  {"H_other":>7}  {"p(stop<other)":>14}')
print('-' * 58)
for st in states_report:
    sh  = np.array(stop_h_vals.get(st, []))
    nsh = np.array(nonstop_h_vals.get(st, []))
    m_s, m_n, _, p = stop_vs_nonstop(sh, nsh)
    p_str = f'{p:.3e}' if not np.isnan(p) else '—'
    print(f'{st:<20}  {m_s:7.4f}  {m_n:7.4f}  {p_str:>14}')
print()

print('── Q1b: full stop phase clustering (fraction in [0.75–1.0]) ────────────')
print(f'{"state":<20}  {"frac[0.75-1]":>12}  {"expected":>8}  {"n_stops":>7}')
print('-' * 54)
for st in states_report:
    frac, n = phase_excess(stop_cycle_pos.get(st, []))
    f_str = f'{frac:.3f}' if not np.isnan(frac) else '—'
    print(f'{st:<20}  {f_str:>12}  {"0.250":>8}  {n:>7}')
print()

print('── Q1b detail: phase histogram by state ────────────────────────────────')
bins = np.linspace(0, 1, 6)
for st in states_report:
    pos = np.array(stop_cycle_pos.get(st, []))
    if len(pos) < 5: continue
    counts, _ = np.histogram(pos, bins=bins)
    bar_max = max(counts)
    print(f'  {st}  (n={len(pos)})')
    for i, c in enumerate(counts):
        bar = '#' * int(c / bar_max * 24 + 0.5)
        mark = ' ←' if i == 4 else ''
        print(f'    [{bins[i]:.1f}-{bins[i+1]:.1f}]  {c:4d}  {bar}{mark}')
print()

print('── Q2: sentence length vs H range ─────────────────────────────────────')
print(f'{"state":<20}  {"r":>7}  {"p":>10}  {"n_sent":>7}  {"mean_len":>9}  {"mean_range":>10}')
print('-' * 70)
for st in states_report:
    recs = sentence_data.get(st, [])
    r, p, n = corr_length_range(recs)
    if n > 0:
        ml = np.mean([x['length'] for x in recs])
        mr = np.mean([x['h_range'] for x in recs])
    else:
        ml = mr = float('nan')
    r_s  = f'{r:.4f}'  if not np.isnan(r) else '—'
    p_s  = f'{p:.2e}'  if not np.isnan(p) else '—'
    ml_s = f'{ml:.1f}' if not np.isnan(ml) else '—'
    mr_s = f'{mr:.4f}' if not np.isnan(mr) else '—'
    print(f'{st:<20}  {r_s:>7}  {p_s:>10}  {n:>7}  {ml_s:>9}  {mr_s:>10}')
print()

print('── Q2b: sentence length quintiles by state ─────────────────────────────')
for st in STATE_ORDER:
    recs = sentence_data.get(st, [])
    if len(recs) < 20: continue
    L = np.array([r['length'] for r in recs])
    R = np.array([r['h_range'] for r in recs])
    quintiles = np.percentile(L, [0, 20, 40, 60, 80, 100])
    print(f'  {st}:')
    for i in range(5):
        mask = (L >= quintiles[i]) & (L < quintiles[i+1])
        if mask.sum() == 0: continue
        print(f'    Q{i+1} [{quintiles[i]:.0f}-{quintiles[i+1]:.0f} tok]'
              f'  n={mask.sum():4d}  h_range={R[mask].mean():.4f}')
print()

print('── Q3: trough H by state ───────────────────────────────────────────────')
print(f'{"state":<20}  {"mean_H_trough":>13}  {"mean_H_all":>10}  {"depth":>7}  {"n":>5}')
print('-' * 60)
for st in states_report:
    td  = np.array(trough_depths.get(st, []))
    nsh = np.array(nonstop_h_vals.get(st, []))
    if len(td) == 0: continue
    depth = nsh.mean() - td.mean() if len(nsh) > 0 else float('nan')
    print(f'{st:<20}  {td.mean():13.4f}  {nsh.mean():10.4f}  {depth:7.4f}  {len(td):5d}')
print()

# ── KW across states for sentence length and h_range ────────────────────────
print('── KW test: sentence metrics across states ─────────────────────────────')
for metric in ['length', 'h_range', 'h_peak']:
    groups = [[r[metric] for r in sentence_data.get(st, [])]
              for st in STATE_ORDER]
    non_empty = [g for g in groups if len(g) >= 5]
    if len(non_empty) >= 2:
        _, p = kruskal(*non_empty)
        print(f'  KW {metric:<12}  p = {p:.4e}')
