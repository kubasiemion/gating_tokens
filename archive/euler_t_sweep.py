"""
euler_t_sweep.py — temperature sweep on the Euler characteristic prompt
classifier/experiments/

Runs GPT-4o and Gemini 2.5 Flash at T = 0.2, 0.5, 0.7, 0.9, 1.2, 1.5
on the Euler characteristic of the torus prompt. Classifies each response
with the trajectory classifier and prints a summary table.

Usage:
    cd classifier
    python3 experiments/euler_t_sweep.py [--reps N]
"""

import argparse, json, os, sys, time
import numpy as np
import torch, torch.nn.functional as F
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'synthetic'))
sys.path.insert(0, str(ROOT / 'experiments' / 'sections'))

from classifier_combined import CombinedPrototypeClassifier
from preprocess import make_digest
from trajectory_clf import TrajectoryClassifier

GPT_API_KEY  = os.environ.get('OPENAI_API_KEY', '')
GPT_MODEL    = 'gpt-4o'
GEM_MODEL    = 'gemini-2.5-flash'
GEM_PROJECT  = 'vertex-trail-492121'
GEM_LOCATION = 'us-central1'
MAX_TOKENS   = 900          # slightly higher than default to reduce truncation
TOP_LOGPROBS = 5
WINDOW       = 50
STRIDE       = 10
CLF_TEMP     = 2.0

PROMPT = (
    "Compute the Euler characteristic of the torus T² using the "
    "definition χ = V − E + F applied to a CW decomposition. "
    "Show each step."
)

TEMPERATURES = [0.2, 0.5, 0.7, 0.9, 1.2, 1.5]

OUT_PATH = ROOT / 'experiments' / 'euler_t_sweep.jsonl'


def load_models():
    nn = CombinedPrototypeClassifier(2, temperature=CLF_TEMP)
    nn.load_state_dict(torch.load(ROOT / 'model/checkpoints_binary/best.pt',
                                  map_location='cpu'))
    nn.eval()
    traj = TrajectoryClassifier()
    return nn, traj


def make_gem_client():
    try:
        from google import genai
        return genai.Client(vertexai=True,
                            project=GEM_PROJECT, location=GEM_LOCATION)
    except Exception as e:
        print(f'Gemini unavailable: {e}')
        return None


def call_gpt4o(prompt, temperature):
    from openai import OpenAI
    resp = OpenAI(api_key=GPT_API_KEY).chat.completions.create(
        model=GPT_MODEL,
        messages=[{'role': 'user', 'content': prompt}],
        max_tokens=MAX_TOKENS,
        temperature=temperature,
        logprobs=True,
        top_logprobs=TOP_LOGPROBS,
    )
    ch = resp.choices[0]
    toks = ch.logprobs.content
    lps     = [t.logprob for t in toks]
    top_lps = [[c.logprob for c in t.top_logprobs] for t in toks]
    return {
        'text': ch.message.content,
        'finish_reason': ch.finish_reason,
        'logprobs': lps, 'top_logprobs': top_lps,
        'n_tokens': len(lps),
    }


def call_gemini(client, prompt, temperature):
    from google.genai import types
    resp = client.models.generate_content(
        model=GEM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            max_output_tokens=MAX_TOKENS,
            temperature=temperature,
            response_logprobs=True,
            logprobs=TOP_LOGPROBS,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    cand = resp.candidates[0]
    lp = cand.logprobs_result
    if lp is None:
        raise ValueError('logprobs_result is None')
    top_lps = [[c.log_probability for c in tc.candidates]
               for tc in lp.top_candidates]
    chosen  = [c.log_probability for c in lp.chosen_candidates]
    return {
        'text': resp.text or '',
        'finish_reason': str(cand.finish_reason),
        'logprobs': chosen, 'top_logprobs': top_lps,
        'n_tokens': len(chosen),
    }


def classify(raw, nn, traj_clf):
    n      = len(raw['logprobs'])
    starts = list(range(0, n - WINDOW + 1, STRIDE))
    if not starts:
        return None
    dig  = make_digest(raw['logprobs'], raw['top_logprobs'], max_len=n)
    wins = torch.stack([dig[:, s:s+WINDOW] for s in starts])
    with torch.no_grad():
        nn_p = F.softmax(nn(wins), dim=-1).numpy()[:, 1]
    traj = traj_clf.classify(raw['logprobs'], raw['top_logprobs'], nn)
    return {
        'nn_mean': float(nn_p.mean()),
        'traj': traj,
    }


def fmt_row(model, temp, raw, clf):
    if clf is None:
        return f'  {model:<22}  T={temp}  ERROR'
    traj = clf['traj']
    diag = traj.get('diagnostics', {})
    lls  = traj.get('log_likelihoods', {})
    seq  = ' → '.join(s[:2].upper() for s in diag.get('state_sequence', []))
    ll_r = lls.get('reasoning', 0)
    ll_b = lls.get('bullshit', 0)
    ll_f = lls.get('filler', 0)
    return (
        f"  T={temp}  n={raw['n_tokens']:3d} [{raw['finish_reason'][:4]}]"
        f"  NN={clf['nn_mean']:.3f}"
        f"  traj={traj['label'][:3].upper()}"
        f"  WT_loop={diag.get('wt_self_loop', 0):.3f}"
        f"  SV→W={diag.get('sv_to_wired', 0):.3f}"
        f"  fW={diag.get('frac_wired', 0):.2f}"
        f"  ll(R={ll_r:.1f} B={ll_b:.1f} F={ll_f:.1f})"
        f"  [{seq}]"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=1,
                    help='Repetitions per temperature (for stochasticity)')
    ap.add_argument('--gpt_only',  action='store_true')
    ap.add_argument('--gem_only',  action='store_true')
    args = ap.parse_args()

    print('Loading classifiers...')
    nn, traj_clf = load_models()
    gem_client   = None if args.gpt_only else make_gem_client()

    print(f'\nPrompt: {PROMPT}\n')
    print(f'Temperatures: {TEMPERATURES}')
    print(f'Reps: {args.reps}  |  MAX_TOKENS: {MAX_TOKENS}\n')

    # open log in append mode — safe against interruption
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(OUT_PATH, 'a')
    results = []

    def save(rec):
        results.append(rec)
        log_f.write(json.dumps(rec) + '\n')
        log_f.flush()

    for rep in range(args.reps):
        if args.reps > 1:
            print(f'\n── Rep {rep+1}/{args.reps} ──')

        # ── GPT-4o ────────────────────────────────────────────────────────────
        if not args.gem_only and GPT_API_KEY:
            print(f'\nGPT-4o:')
            for temp in TEMPERATURES:
                try:
                    raw = call_gpt4o(PROMPT, temp)
                    clf = classify(raw, nn, traj_clf)
                    print(fmt_row(GPT_MODEL, temp, raw, clf))
                    save({'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                          'model': GPT_MODEL, 'temperature': temp, 'rep': rep,
                          'n_tokens': raw['n_tokens'], 'finish_reason': raw['finish_reason'],
                          'nn_mean': clf['nn_mean'] if clf else None,
                          'traj': clf['traj'] if clf else None,
                          'text': raw['text']})
                    time.sleep(0.5)
                except Exception as e:
                    print(f'  T={temp}  ERROR: {e}')
        else:
            if not GPT_API_KEY:
                print('GPT-4o: OPENAI_API_KEY not set')

        # ── Gemini Flash ──────────────────────────────────────────────────────
        if not args.gpt_only and gem_client is not None:
            print(f'\nGemini Flash:')
            for temp in TEMPERATURES:
                try:
                    raw = call_gemini(gem_client, PROMPT, temp)
                    clf = classify(raw, nn, traj_clf)
                    print(fmt_row(GEM_MODEL, temp, raw, clf))
                    save({'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                          'model': GEM_MODEL, 'temperature': temp, 'rep': rep,
                          'n_tokens': raw['n_tokens'], 'finish_reason': raw['finish_reason'],
                          'nn_mean': clf['nn_mean'] if clf else None,
                          'traj': clf['traj'] if clf else None,
                          'text': raw['text']})
                    time.sleep(0.3)
                except Exception as e:
                    print(f'  T={temp}  ERROR: {e}')

    log_f.close()
    print(f'\nResults saved to {OUT_PATH}  ({len(results)} entries)')

    # ── Summary table ─────────────────────────────────────────────────────────
    if args.reps > 1:
        print('\n── Aggregated (mean over reps) ──')
        from collections import defaultdict
        by_model_temp = defaultdict(list)
        for r in results:
            by_model_temp[(r['model'], r['temperature'])].append(r)
        for model in [GPT_MODEL, GEM_MODEL]:
            print(f'\n{model}:')
            print(f'  {"T":>4}  {"NN":>6}  {"WT_loop":>8}  {"SV→W":>6}  {"fW":>5}  label')
            for temp in TEMPERATURES:
                recs = by_model_temp.get((model, temp), [])
                if not recs: continue
                nn_m   = np.mean([r['nn_mean'] for r in recs if r['nn_mean'] is not None])
                wt_l   = np.mean([r['traj']['diagnostics'].get('wt_self_loop', 0)
                                  for r in recs if r.get('traj') and r['traj'].get('diagnostics')])
                sv_w   = np.mean([r['traj']['diagnostics'].get('sv_to_wired', 0)
                                  for r in recs if r.get('traj') and r['traj'].get('diagnostics')])
                fw     = np.mean([r['traj']['diagnostics'].get('frac_wired', 0)
                                  for r in recs if r.get('traj') and r['traj'].get('diagnostics')])
                labels = [r['traj']['label'] for r in recs if r.get('traj')]
                from collections import Counter
                modal = Counter(labels).most_common(1)[0][0] if labels else '?'
                print(f'  {temp:>4}  {nn_m:>6.3f}  {wt_l:>8.3f}  {sv_w:>6.3f}  {fw:>5.2f}  {modal}')


if __name__ == '__main__':
    main()
