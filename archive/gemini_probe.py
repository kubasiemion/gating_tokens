"""
Minimal cross-model probe: does h_start separate derivation from discourse on Gemini?

Runs 3 prompts × N_RUNS at T=0.7 using gemini-2.5-flash (thinking disabled),
computes the same entropy features as the GPT-4o pipeline, and compares.

Usage:
    cd classifier
    python experiments/gemini_probe.py
    python experiments/gemini_probe.py --n-runs 3
"""

import argparse, json, numpy as np, sys
from pathlib import Path
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).parent
OUT  = HERE / 'gemini_probe.json'

PROMPTS = {
    'perpetuity':   'Explain why the present value of a perpetuity is C/r.',
    'forecasting':  'Explain why economic forecasting remains fundamentally unreliable.',
    'action_pot':   'Explain why action potentials are all-or-nothing events.',
}
TEMPERATURE  = 0.7
MAX_TOKENS   = 600
N_RUNS       = 2          # default; override with --n-runs
MODEL        = 'gemini-2.5-flash'
TOP_LOGPROBS = 5
SIGMA        = 12


def token_entropy(top_k_lps):
    lps = np.array(top_k_lps, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def gs(x): return gaussian_filter1d(np.array(x, dtype=float), sigma=SIGMA)

def extract_features(top_lps_per_token):
    """Same feature set as synthetic_classifier, from top-k logprob lists."""
    H_raw = np.array([token_entropy(t) for t in top_lps_per_token])
    n     = len(H_raw)
    H_s   = gs(H_raw)
    k20   = max(1, n // 5)
    dH    = np.diff(H_raw, prepend=H_raw[0])
    d2H   = np.diff(dH, prepend=dH[0])
    return {
        'n_tokens':   n,
        'mean_H':     float(H_s.mean()),
        'std_H':      float(H_s.std()),
        'H_first20':  float(H_s[:k20].mean()),
        'H_last20':   float(H_s[-k20:].mean()),
        'h_start':    float(H_s[:20].mean()),
        't_argmin':   float(np.argmin(H_s) / max(n - 1, 1)),
        'std_d2H':    float(d2H.std()),
        'mean_d2H':   float(d2H.mean()),
        'std_dH':     float(dH.std()),
        'P_tail_mean': float(np.mean([max(0, 1 - sum(np.exp(t))) for t in top_lps_per_token])),
    }


def call_gemini(client, prompt, types):
    from google.genai import types as gtypes
    resp = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=gtypes.GenerateContentConfig(
            max_output_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            response_logprobs=True,
            logprobs=TOP_LOGPROBS,
            thinking_config=gtypes.ThinkingConfig(thinking_budget=0),
        )
    )
    cand = resp.candidates[0]
    lp   = cand.logprobs_result
    if lp is None:
        raise ValueError('logprobs_result is None')
    top_lps = [[c.log_probability for c in tc.candidates]
               for tc in lp.top_candidates]
    chosen  = [c.log_probability for c in lp.chosen_candidates]
    return {
        'text':    resp.text or '',
        'chosen':  chosen,
        'top_lps': top_lps,
        'finish':  str(cand.finish_reason),
    }


def print_summary(records):
    # GPT-4o reference values from sceptic session
    gpt_ref = {
        'perpetuity':  {'h_start': 0.207, 'std_d2H': 0.939, 'label': 'reasoning'},
        'forecasting': {'h_start': 0.408, 'std_d2H': 1.197, 'label': 'bullshit'},
        'action_pot':  {'h_start': 0.307, 'std_d2H': 1.055, 'label': 'bullshit'},
    }

    print(f'\n{"prompt":<14}  {"run":>3}  {"h_start":>7}  {"mean_H":>7}  '
          f'{"H_last20":>8}  {"std_d2H":>7}  {"P_tail":>7}  {"n_tok":>5}')
    print('─' * 75)
    for key in PROMPTS:
        grp = [r for r in records if r['prompt_key'] == key]
        for r in grp:
            f = r['features']
            print(f'{key:<14}  {r["run"]:>3}  {f["h_start"]:>7.3f}  '
                  f'{f["mean_H"]:>7.3f}  {f["H_last20"]:>8.3f}  '
                  f'{f["std_d2H"]:>7.3f}  {f["P_tail_mean"]:>7.3f}  '
                  f'{f["n_tokens"]:>5}')
        if len(grp) > 1:
            hs  = np.array([r['features']['h_start'] for r in grp])
            d2h = np.array([r['features']['std_d2H']  for r in grp])
            print(f'  → mean h_start={hs.mean():.3f}±{hs.std():.3f}  '
                  f'std_d2H={d2h.mean():.3f}±{d2h.std():.3f}  '
                  f'[GPT-4o: h_start={gpt_ref[key]["h_start"]:.3f}  '
                  f'std_d2H={gpt_ref[key]["std_d2H"]:.3f}  '
                  f'{gpt_ref[key]["label"]}]')
        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-runs', type=int, default=N_RUNS)
    args = parser.parse_args()

    from google import genai
    from google.genai import types
    client = genai.Client(vertexai=True, project='vertex-trail-492121',
                          location='us-central1')

    records = []
    if OUT.exists():
        records = json.loads(OUT.read_text())
        print(f'Resuming — {len(records)} records on disk.')

    for key, prompt in PROMPTS.items():
        existing = sum(1 for r in records if r['prompt_key'] == key)
        needed   = args.n_runs - existing
        if needed <= 0:
            print(f'{key}: already have {existing} runs.')
            continue
        print(f'\n{key} ({needed} runs)...')
        for i in range(needed):
            print(f'  run {existing+i+1}/{args.n_runs} ...', end=' ', flush=True)
            try:
                raw  = call_gemini(client, prompt, types)
                feat = extract_features(raw['top_lps'])
                rec  = {
                    'model':       MODEL,
                    'prompt_key':  key,
                    'prompt':      prompt,
                    'run':         existing + i + 1,
                    'temperature': TEMPERATURE,
                    'finish':      raw['finish'],
                    'features':    feat,
                    'text_preview': raw['text'][:200],
                }
                records.append(rec)
                OUT.write_text(json.dumps(records, indent=1))
                print(f'h_start={feat["h_start"]:.3f}  '
                      f'mean_H={feat["mean_H"]:.3f}  '
                      f'std_d2H={feat["std_d2H"]:.3f}  '
                      f'n={feat["n_tokens"]}')
            except Exception as e:
                print(f'ERROR: {e}')

    print_summary(records)


if __name__ == '__main__':
    main()
