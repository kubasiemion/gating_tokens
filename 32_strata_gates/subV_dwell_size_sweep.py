#!/usr/bin/env python3
"""
subV_dwell_size_sweep.py
Gate dwell statistics across Pythia model sizes (14M / 31M / 70M / 160M).

Cache story prediction (Fable): below-threshold models (14M, 31M) never built the
fold geometry that amortises resync. At inference they must do synchronisation the
expensive way — belief-state uncertainty spread over more tokens. Gate events should
be SMEARED: wider approach windows, less committed run after crossing, more T1 events.
70M and 160M should show SHARP gates: tight approach, long committed run, more T2.

Same corpus (84 GPT-4o completions), teacher-forced through each model.
Same text → four H-traces → gate statistics per model.
Only the geometry (capacity) differs; the language is identical.

Statistics per gate event:
  approach_width  : tokens in [peak-10, peak) with H > THETA_GATE  (width of approach)
  committed_run   : consecutive tokens in [peak+1, peak+30) with H < THETA_LOW
  H_peak          : H at gate position
  prominence      : scipy find_peaks prominence

Per-model summary:
  gate_density    : gates per 100 tokens
  type_w_frac     : T1 / (T1 + T2 + unclassified)
  mean_approach_width, mean_committed_run, mean_H_peak, mean_prominence

Prediction:
  14M/31M : gate_density↑, type_w_frac↑, approach_width↑, committed_run↓
  70M/160M: gate_density↓, type_w_frac↓, approach_width↓, committed_run↑

Usage (from 32_strata_gates/ directory):
    python subV_dwell_size_sweep.py
    python subV_dwell_size_sweep.py --device cuda
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import find_peaks
from transformers import AutoTokenizer, GPTNeoXForCausalLM

ROOT    = Path(__file__).parent
OUT_DIR = ROOT / "subV_dwell_size_sweep" / "results"
LOG_FILES = [
    ROOT.parent.parent / "classify_compare_log.jsonl",
    ROOT.parent.parent / "classify_compare_flash_log.jsonl",
]

# All four models in ascending capacity order
MODELS = [
    {"name": "pythia-14m",  "ckpt": ROOT / "checkpoints" / "pythia-14m"  / "step143000"},
    {"name": "pythia-31m",  "ckpt": ROOT / "checkpoints" / "pythia-31m"  / "step143000"},
    {"name": "pythia-70m",  "ckpt": ROOT / "checkpoints" / "pythia-70m"  / "step143000"},
    {"name": "pythia-160m", "ckpt": ROOT / "pythia_160m" / "checkpoints" / "pythia-160m" / "step143000"},
]

THETA_GATE  = 0.5;   THETA_PROM  = 0.3
THETA_LOW   = 0.15;  THETA_HIGH  = 0.40
POST_WIN    = (5, 15); MIN_POST = 5
APPROACH_WINDOW = 10   # tokens before peak to measure approach width
COMMITTED_WINDOW = 30  # tokens after peak to measure committed run


def detect_gates(H):
    peaks, props = find_peaks(H, height=THETA_GATE, prominence=THETA_PROM)
    proms = props['prominences']
    result = {}
    a, b = POST_WIN
    for i, pos in enumerate(peaks):
        lo, hi = pos + a, pos + b
        if hi >= len(H) or (hi - lo) < MIN_POST:
            gtype = 'unclassified'
        else:
            pm = float(np.mean(H[lo:hi]))
            gtype = 'T2' if pm < THETA_LOW else 'T1' if pm > THETA_HIGH else 'unclassified'
        result[int(pos)] = (gtype, float(proms[i]))
    return result


def gate_stats(H, pos, gate_type):
    """Compute per-gate statistics."""
    T = len(H)
    # Approach width: how many of the 10 tokens before peak exceed THETA_GATE
    start = max(0, pos - APPROACH_WINDOW)
    approach_width = int(np.sum(H[start:pos] > THETA_GATE))

    # Committed run: consecutive tokens after peak with H < THETA_LOW
    committed_run = 0
    for k in range(pos + 1, min(T, pos + 1 + COMMITTED_WINDOW)):
        if H[k] < THETA_LOW:
            committed_run += 1
        else:
            break

    return approach_width, committed_run


@torch.no_grad()
def run_model(model_cfg, tokenizer, texts, device):
    name = model_cfg['name']
    ckpt = model_cfg['ckpt']

    if not (ckpt / 'model.safetensors').exists():
        print(f"  SKIP {name}: weights not found at {ckpt}", flush=True)
        return None

    print(f"\n{'='*55}", flush=True)
    print(f"Model: {name}", flush=True)

    dtype = torch.float16 if 'cuda' in str(device) else torch.float32
    model = GPTNeoXForCausalLM.from_pretrained(
        str(ckpt), torch_dtype=dtype, output_hidden_states=False
    ).eval().to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    d_model  = model.config.hidden_size
    n_layers = model.config.num_hidden_layers
    print(f"  Params: {n_params:.1f}M  |  d_model: {d_model}  |  "
          f"layers: {n_layers}", flush=True)

    all_gates = []   # list of dicts, one per gate event
    total_tokens = 0
    t0 = time.perf_counter()

    for i, text in enumerate(texts):
        ids = tokenizer(text, return_tensors='pt', max_length=1024,
                        truncation=True).input_ids.to(device)
        T = ids.shape[1]
        total_tokens += T

        out    = model(ids)
        logits = out.logits[0].float()
        lp     = F.log_softmax(logits, dim=-1)
        toks   = ids[0].cpu().tolist()
        H      = np.zeros(T)
        for t in range(T - 1):
            H[t] = float(-lp[t, toks[t + 1]])

        gate_map = detect_gates(H)
        for pos, (gtype, prom) in gate_map.items():
            aw, cr = gate_stats(H, pos, gtype)
            all_gates.append({
                'gate_type': gtype, 'H_peak': float(H[pos]),
                'prominence': prom,
                'approach_width': aw,
                'committed_run': cr,
            })

        if (i + 1) % 20 == 0 or (i + 1) == len(texts):
            print(f"  {i+1}/{len(texts)}  ({time.perf_counter()-t0:.1f}s)", flush=True)

    del model
    if 'cuda' in str(device):
        torch.cuda.empty_cache()

    # ── Compute summary statistics ─────────────────────────────────────────
    n_gates = len(all_gates)
    n_T1    = sum(1 for g in all_gates if g['gate_type'] == 'T1')
    n_T2    = sum(1 for g in all_gates if g['gate_type'] == 'T2')
    n_unc   = sum(1 for g in all_gates if g['gate_type'] == 'unclassified')

    gate_density    = 100 * n_gates / max(1, total_tokens)
    type_w_frac     = n_T1 / max(1, n_gates)
    mean_approach   = float(np.mean([g['approach_width'] for g in all_gates])) if all_gates else float('nan')
    mean_committed  = float(np.mean([g['committed_run']  for g in all_gates])) if all_gates else float('nan')
    mean_H_peak     = float(np.mean([g['H_peak']         for g in all_gates])) if all_gates else float('nan')
    mean_prom       = float(np.mean([g['prominence']     for g in all_gates])) if all_gates else float('nan')
    # T2-specific: committed run (should be higher for T2 by definition, but how long?)
    t2_committed    = float(np.mean([g['committed_run'] for g in all_gates
                                     if g['gate_type'] == 'T2'])) if n_T2 > 0 else float('nan')
    t1_committed    = float(np.mean([g['committed_run'] for g in all_gates
                                     if g['gate_type'] == 'T1'])) if n_T1 > 0 else float('nan')

    print(f"\n  Gates: {n_gates}  (T1={n_T1} T2={n_T2} unc={n_unc})", flush=True)
    print(f"  gate_density:   {gate_density:.2f} per 100 tokens", flush=True)
    print(f"  type_w_frac:    {type_w_frac:.3f}  (T1 fraction)", flush=True)
    print(f"  approach_width: {mean_approach:.2f}  (tokens entering approach zone)", flush=True)
    print(f"  committed_run:  {mean_committed:.2f}  (tokens in committed run post-peak)", flush=True)
    print(f"  T1 committed:   {t1_committed:.2f}  |  T2 committed: {t2_committed:.2f}", flush=True)
    print(f"  H_peak:         {mean_H_peak:.3f}  |  prominence: {mean_prom:.3f}", flush=True)

    return {
        'name': name,
        'n_params_M': n_params,
        'd_model': d_model,
        'total_tokens': total_tokens,
        'n_gates': n_gates, 'n_T1': n_T1, 'n_T2': n_T2, 'n_unclassified': n_unc,
        'gate_density': gate_density,
        'type_w_frac': type_w_frac,
        'mean_approach_width': mean_approach,
        'mean_committed_run': mean_committed,
        'mean_H_peak': mean_H_peak,
        'mean_prominence': mean_prom,
        'T1_mean_committed_run': t1_committed,
        'T2_mean_committed_run': t2_committed,
    }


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

    # All models share the same tokenizer (Pythia GPT-NeoX BPE)
    tok_path = MODELS[2]['ckpt']  # use 70M as canonical tokenizer source
    tokenizer = AutoTokenizer.from_pretrained(str(tok_path))

    texts = []
    for lf in LOG_FILES:
        if not lf.exists():
            print(f"  WARNING: {lf} not found")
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

    results = {}
    for model_cfg in MODELS:
        res = run_model(model_cfg, tokenizer, texts, device)
        if res:
            results[model_cfg['name']] = res

    # ── Summary table ──────────────────────────────────────────────────────
    print(f"\n\n{'='*75}")
    print("Gate dwell statistics by model size")
    print(f"\n  {'model':15s}  {'params':>7s}  {'density':>8s}  "
          f"{'tw_frac':>8s}  {'approach':>9s}  {'committed':>10s}  {'H_peak':>7s}")
    print(f"  {'-'*15}  {'-'*7}  {'-'*8}  {'-'*8}  {'-'*9}  {'-'*10}  {'-'*7}")
    for name, res in results.items():
        print(f"  {name:15s}  {res['n_params_M']:>6.0f}M  "
              f"{res['gate_density']:>8.2f}  "
              f"{res['type_w_frac']:>8.3f}  "
              f"{res['mean_approach_width']:>9.2f}  "
              f"{res['mean_committed_run']:>10.2f}  "
              f"{res['mean_H_peak']:>7.3f}")

    print(f"\nCache prediction: 14M/31M → higher density, higher tw_frac, wider approach, shorter committed run")
    print(f"                  70M/160M → lower density, lower tw_frac, narrower approach, longer committed run")

    if not args.no_save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / "subV_dwell_sweep.json"
        with open(out, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved → {out}")


if __name__ == '__main__':
    main()
