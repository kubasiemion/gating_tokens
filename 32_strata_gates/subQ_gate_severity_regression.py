#!/usr/bin/env python3
"""
subQ_gate_severity_regression.py
Gate severity vs semantic distance regression.

Fable 5 derived prediction: if the embedding space is a hyperbolic tree, gate severity
should scale with the semantic distance between the strata being crossed. Far transitions
(biology → code) produce harder gates (higher H, longer dwell); near transitions
(biology → medicine) produce milder gates. Hub-and-spoke geometry predicts no correlation.

For each gate event:
  - severity   = H peak value (surprisal at the gate token)
  - sem_dist   = cosine distance between mean Pythia embeddings of the W-token
                 context window BEFORE the gate and the W-token window AFTER it

Regression: severity ~ sem_dist (Pearson r, linear regression).
Secondary:  does sem_dist predict T1 vs T2 (approach vs commitment)?
Control:    severity ~ H_mean_before  (is the gate just high-H context?)

Gate detection reuses Sub-M parameters exactly (θ_gate=0.5, θ_prom=0.3).
Embeddings: Pythia-70M step143000 embedding matrix (no forward pass needed).
Context text decoded from GPT-4o tokens, re-encoded by Pythia tokenizer.

Usage:
  python subQ_gate_severity_regression.py            # full run
  python subQ_gate_severity_regression.py --window 10 --window 20  # sweep
  python subQ_gate_severity_regression.py --no-save  # skip JSON output
"""

import argparse
import json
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
    ROOT.parent.parent / "classify_compare_log.jsonl",
    ROOT.parent.parent / "classify_compare_flash_log.jsonl",
]
OUT_DIR   = ROOT / "subQ_gate_severity_regression" / "results"

# ── Gate detection parameters (identical to Sub-M) ────────────────────────────

THETA_GATE = 0.5
THETA_PROM = 0.3
THETA_LOW  = 0.15
THETA_HIGH = 0.40
POST_WIN   = (5, 15)

# OpenAI API clamps logprob at -9999 for near-zero probability tokens.
# These are not surprise events — they are API artifacts. Exclude.
MAX_H_PEAK = 20.0


# ── Helpers ───────────────────────────────────────────────────────────────────

def classify_gate(H, pos):
    a, b = POST_WIN
    lo, hi = pos + a, pos + b
    if hi >= len(H):
        return 'unclassified'
    post_mean = float(np.mean(H[lo:hi]))
    if post_mean < THETA_LOW:
        return 'T2'
    if post_mean > THETA_HIGH:
        return 'T1'
    return 'unclassified'


def cosine_dist(u, v):
    nu = np.linalg.norm(u); nv = np.linalg.norm(v)
    if nu < 1e-10 or nv < 1e-10:
        return float('nan')
    return float(1.0 - np.dot(u, v) / (nu * nv))


def embed_text(text, E, py_tok):
    """Mean Pythia embedding for `text` (re-tokenised by Pythia)."""
    ids = py_tok.encode(text)
    if not ids:
        return None
    return E[ids].mean(axis=0)


# ── Main collection ───────────────────────────────────────────────────────────

def collect_events(E, py_tok, gpt_enc, window):
    events = []
    n_skip_len = n_skip_short = 0

    for log_path in LOG_FILES:
        if not log_path.exists():
            continue
        with open(log_path) as f:
            entries = [json.loads(l) for l in f]
        print(f"  {log_path.name}: {len(entries)} entries", flush=True)

        for entry in entries:
            resp = entry['responses'].get('gpt-4o')
            if resp is None:
                continue

            text     = resp['text']
            logprobs = resp['logprobs']
            token_ids = gpt_enc.encode(text)

            if len(token_ids) != len(logprobs):
                n_skip_len += 1
                continue

            token_strs = [gpt_enc.decode([t]) for t in token_ids]
            H = np.array([-lp for lp in logprobs], dtype=float)

            peaks, _ = find_peaks(H, height=THETA_GATE, prominence=THETA_PROM)

            for pos in peaks:
                # Context windows in GPT-4o token space
                before_strs = token_strs[max(0, pos - window): pos]
                after_strs  = token_strs[pos + 1: min(len(token_strs), pos + 1 + window)]

                if len(before_strs) < 3 or len(after_strs) < 3:
                    n_skip_short += 1
                    continue

                before_text = ''.join(before_strs)
                after_text  = ''.join(after_strs)

                emb_before = embed_text(before_text, E, py_tok)
                emb_after  = embed_text(after_text,  E, py_tok)

                if emb_before is None or emb_after is None:
                    n_skip_short += 1
                    continue

                sd = cosine_dist(emb_before, emb_after)
                if sd != sd:   # nan
                    continue

                # Post-peak H mean and pre-gate H mean
                a, b = POST_WIN
                post_mean = float(np.mean(H[pos+a: pos+b])) if pos+b < len(H) else float('nan')
                pre_mean  = float(np.mean(H[max(0, pos-window): pos])) if pos > 0 else float('nan')

                h_peak = float(H[pos])
                if h_peak > MAX_H_PEAK:
                    n_skip_short += 1   # reuse counter for "degenerate API clamp"
                    continue

                events.append({
                    'H_peak':     h_peak,
                    'sem_dist':   sd,
                    'gate_type':  classify_gate(H, pos),
                    'token_str':  token_strs[pos],
                    'post_mean':  post_mean,
                    'pre_mean':   pre_mean,
                    'pos':        int(pos),
                    'n_before':   len(before_strs),
                    'n_after':    len(after_strs),
                })

    print(f"  Collected {len(events)} events  "
          f"(skipped: len_mismatch={n_skip_len}, short_window={n_skip_short})",
          flush=True)
    return events


# ── Analysis ──────────────────────────────────────────────────────────────────

def analyse(events, window, label=''):
    if not events:
        print("  No events to analyse.")
        return {}

    H   = np.array([e['H_peak']   for e in events])
    SD  = np.array([e['sem_dist'] for e in events])
    PM  = np.array([e['pre_mean'] for e in events])

    # Primary regression: H_peak ~ sem_dist
    r_main, p_main   = stats.pearsonr(SD, H)
    slope, intercept, *_ = stats.linregress(SD, H)

    # Control regression: H_peak ~ pre_mean_H
    r_ctrl, p_ctrl   = stats.pearsonr(PM[np.isfinite(PM)], H[np.isfinite(PM)])

    # T1 vs T2 split
    t1  = [e for e in events if e['gate_type'] == 'T1']
    t2  = [e for e in events if e['gate_type'] == 'T2']
    unc = [e for e in events if e['gate_type'] == 'unclassified']

    def group_stats(grp, name):
        if not grp:
            return {}
        h = [e['H_peak']   for e in grp]
        s = [e['sem_dist'] for e in grp]
        return {'n': len(grp), 'H_mean': np.mean(h), 'H_median': np.median(h),
                'sd_mean': np.mean(s), 'sd_median': np.median(s)}

    g_t1  = group_stats(t1,  'T1')
    g_t2  = group_stats(t2,  'T2')
    g_unc = group_stats(unc, 'unc')

    # T1 vs T2 sem_dist Mann-Whitney
    # Tree prediction: T1 (approach, stays uncertain) at LARGER sem_dist than T2 (resolved crossing)
    mw_stat = mw_p = float('nan')
    if t1 and t2:
        sd_t1 = [e['sem_dist'] for e in t1]
        sd_t2 = [e['sem_dist'] for e in t2]
        mw_stat, mw_p = stats.mannwhitneyu(sd_t1, sd_t2, alternative='greater')

    tag = f"[W={window}] " if label else f"[W={window}]"

    print(f"\n{tag} N={len(events)} gate events")
    print(f"  Primary   r(sem_dist, H_peak) = {r_main:+.3f}  p={p_main:.3e}  "
          f"slope={slope:+.3f}")
    print(f"  Control   r(pre_H,   H_peak) = {r_ctrl:+.3f}  p={p_ctrl:.3e}")
    print(f"  T1 n={len(t1):4d}  H_mean={g_t1.get('H_mean', float('nan')):.3f}  "
          f"sd_mean={g_t1.get('sd_mean', float('nan')):.4f}")
    print(f"  T2 n={len(t2):4d}  H_mean={g_t2.get('H_mean', float('nan')):.3f}  "
          f"sd_mean={g_t2.get('sd_mean', float('nan')):.4f}")
    print(f"  MW test T1_sd > T2_sd: U={mw_stat:.0f}  p={mw_p:.3e}")

    # Verdict
    tree_confirmed = r_main > 0.05 and p_main < 0.05
    t1_farther     = mw_p < 0.05
    print(f"\n  Tree prediction (r > 0, p < 0.05): "
          f"{'CONFIRMED' if tree_confirmed else 'NOT CONFIRMED'}  "
          f"(r={r_main:+.3f}, p={p_main:.3e})")
    print(f"  T1 farther than T2 (MW p<0.05):   "
          f"{'CONFIRMED' if t1_farther else 'NOT CONFIRMED'}  "
          f"(p={mw_p:.3e})")

    # H_peak decile vs median sem_dist
    deciles = np.percentile(H, np.arange(10, 100, 10))
    print(f"\n  sem_dist by H_peak decile:")
    for i, (lo, hi) in enumerate(zip([0] + list(deciles), list(deciles) + [999])):
        mask = (H >= lo) & (H < hi)
        if mask.sum() == 0:
            continue
        print(f"    D{i+1} H=[{lo:.2f},{hi:.2f})  n={mask.sum():5d}  "
              f"sd_median={np.median(SD[mask]):.4f}")

    # Top gates by H_peak with their sem_dist
    print(f"\n  Top 10 highest-H gates:")
    top = sorted(events, key=lambda e: -e['H_peak'])[:10]
    for e in top:
        print(f"    {e['H_peak']:5.2f}  sd={e['sem_dist']:.4f}  "
              f"{e['gate_type']:15s}  {repr(e['token_str'])[:30]}")

    # sem_dist distribution
    pcts = np.percentile(SD, [10, 25, 50, 75, 90])
    print(f"\n  sem_dist: p10={pcts[0]:.4f} p25={pcts[1]:.4f} p50={pcts[2]:.4f} "
          f"p75={pcts[3]:.4f} p90={pcts[4]:.4f}")
    print(f"  H_peak:   p10={np.percentile(H,10):.3f} p25={np.percentile(H,25):.3f} "
          f"p50={np.percentile(H,50):.3f} p75={np.percentile(H,75):.3f} "
          f"p90={np.percentile(H,90):.3f}")

    return {
        'n': len(events),
        'r_main': float(r_main), 'p_main': float(p_main), 'slope': float(slope),
        'r_ctrl': float(r_ctrl), 'p_ctrl': float(p_ctrl),
        'T1': g_t1, 'T2': g_t2, 'unclassified': g_unc,
        'mw_p': float(mw_p),
        'sd_percentiles': pcts.tolist(),
        'H_percentiles':  np.percentile(H, [10,25,50,75,90]).tolist(),
        'tree_confirmed': bool(tree_confirmed),
        't1_farther': bool(t1_farther),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--window',  nargs='+', type=int, default=[15],
                        help='Context window sizes to test (default: 15)')
    parser.add_argument('--no-save', action='store_true')
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load Pythia embedding matrix only (no forward pass needed)
    print("Loading Pythia-70M embedding matrix...", flush=True)
    py_tok  = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    model   = GPTNeoXForCausalLM.from_pretrained(str(CKPT_DIR), torch_dtype=torch.float32)
    E       = model.gpt_neox.embed_in.weight.detach().float().numpy()
    del model
    print(f"  Embedding matrix: {E.shape}", flush=True)

    gpt_enc = tiktoken.encoding_for_model("gpt-4o")

    all_results = {}
    for W in args.window:
        print(f"\nCollecting gate events (window={W})...", flush=True)
        events = collect_events(E, py_tok, gpt_enc, window=W)
        res    = analyse(events, window=W)
        all_results[W] = res

        if not args.no_save and events:
            out_path = OUT_DIR / f"gate_severity_regression_w{W}.json"
            payload  = {'window': W, 'analysis': res,
                        'events': events[:2000]}   # cap to first 2K for file size
            with open(out_path, 'w') as f:
                json.dump(payload, f, indent=2)
            print(f"  Saved → {out_path}", flush=True)

    # Multi-window summary
    if len(args.window) > 1:
        print("\n\nWindow sensitivity summary:")
        print(f"  {'W':>4}  {'N':>6}  {'r':>7}  {'p':>9}  {'T2_sd':>8}  {'T1_sd':>8}  "
              f"{'verdict'}")
        for W, res in all_results.items():
            if not res:
                continue
            t2s = res.get('T2', {}).get('sd_mean', float('nan'))
            t1s = res.get('T1', {}).get('sd_mean', float('nan'))
            v   = ('r_CONF' if res.get('tree_confirmed') else '—') + \
                  ('+T1>T2' if res.get('t1_farther') else '')
            print(f"  {W:>4}  {res['n']:>6}  {res['r_main']:>+7.3f}  "
                  f"{res['p_main']:>9.3e}  {t2s:>8.4f}  {t1s:>8.4f}  {v}")


if __name__ == '__main__':
    main()
