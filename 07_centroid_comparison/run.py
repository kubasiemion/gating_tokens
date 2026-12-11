"""
run.py — centroid comparison experiment
experiments/07_centroid_comparison/

Fits k=4 centroids independently to Flash sections and compares to
GPT-4o centroids. Tests whether the attractor pole positions are
model-invariant without assuming a shared state space.

Usage:
    cd classifier
    python experiments/07_centroid_comparison/run.py
"""

import json, sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parents[2]
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / 'sections'))

from fit_centroids import fit, compare, STATE_NAMES_BY_RANK

FLASH_SECTIONS   = ROOT / 'sections/sections_flash.jsonl'
GPT4O_ARTIFACTS  = ROOT / 'sections/trajectory_artifacts.json'
FLASH_ARTIFACTS  = ROOT / 'sections/trajectory_artifacts_flash_independent.json'
RESULTS          = HERE / 'results.json'

print('=' * 70)
print('Step 1: fit k=4 independently to Flash sections')
print('=' * 70)
flash_art = fit(
    sections_path = FLASH_SECTIONS,
    model_name    = 'gemini-2.5-flash',
    k             = 4,
    out_path      = FLASH_ARTIFACTS,
)

print()
print('=' * 70)
print('Step 2: compare GPT-4o vs independently-fit Flash centroids')
print('=' * 70)
compare(GPT4O_ARTIFACTS, FLASH_ARTIFACTS)

# ── structured results ────────────────────────────────────────────────────────
with open(GPT4O_ARTIFACTS) as f: gpt_art = json.load(f)
with open(FLASH_ARTIFACTS) as f: fl_art  = json.load(f)

features = gpt_art['features']

def unscale(art):
    centers = np.array(art['km_centers'])
    mu = np.array(art['scaler_mean'])
    sc = np.array(art['scaler_scale'])
    return centers * sc + mu, art['state_names']

orig_gpt, names_gpt = unscale(gpt_art)
orig_fl,  names_fl  = unscale(fl_art)

def centroid_for_state(orig, names, state):
    ci = next((int(k) for k, v in names.items() if v == state), None)
    return orig[ci] if ci is not None else None

results = {'gpt4o': {}, 'flash': {}, 'deltas': {}, 'inter_basin': {}}

for state in STATE_NAMES_BY_RANK:
    ca = centroid_for_state(orig_gpt, names_gpt, state)
    cb = centroid_for_state(orig_fl,  names_fl,  state)
    if ca is not None:
        results['gpt4o'][state] = {f: float(ca[i]) for i, f in enumerate(features)}
    if cb is not None:
        results['flash'][state] = {f: float(cb[i]) for i, f in enumerate(features)}
    if ca is not None and cb is not None:
        delta = cb - ca
        results['deltas'][state] = {f: float(delta[i]) for i, f in enumerate(features)}

for model_label, orig, names in [('gpt4o', orig_gpt, names_gpt), ('flash', orig_fl, names_fl)]:
    wt = centroid_for_state(orig, names, 'wired_tight')
    dv = centroid_for_state(orig, names, 'deep_vacuum')
    fi = features.index('mean_H')
    if wt is not None and dv is not None:
        results['inter_basin'][model_label] = float(dv[fi] - wt[fi])
    else:
        results['inter_basin'][model_label] = None

RESULTS.write_text(json.dumps(results, indent=2))
print(f'\nResults written: {RESULTS}')

# ── summary verdict ───────────────────────────────────────────────────────────
print()
print('=' * 70)
print('Summary: mean_H per state')
print('=' * 70)
print(f'  {"state":<20}  {"GPT-4o":>8}  {"Flash":>8}  {"delta":>8}  {"match?"}')
print('  ' + '-' * 58)
THRESHOLD = 0.05
for state in STATE_NAMES_BY_RANK:
    gv = results['gpt4o'].get(state, {}).get('mean_H')
    fv = results['flash'].get(state, {}).get('mean_H')
    if gv is None or fv is None:
        print(f'  {state:<20}  {"—":>8}  {"absent":>8}')
        continue
    delta = fv - gv
    match = 'YES' if abs(delta) < THRESHOLD else 'NO'
    print(f'  {state:<20}  {gv:>8.4f}  {fv:>8.4f}  {delta:>+8.4f}  {match}')

print()
print('Inter-basin distance WT↔DV (mean_H):')
for model, dist in results['inter_basin'].items():
    if dist is not None:
        print(f'  {model:<10}  {dist:.4f}')
    else:
        print(f'  {model:<10}  deep_vacuum absent')
