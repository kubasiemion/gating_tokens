"""
Exp 02 — Cross-lingual replication of h_start gap.

Conjecture: if the interference signal is in the shadow structure and not the token
surface, the same prompt translated into French and German should produce the same
h_start gap between derivation (perpetuity) and discourse (forecasting) prompts as
the English result (GPT-4o: 0.201, Gemini EN: 0.201).

Runs 3 prompts × 3 languages × N_RUNS at T=0.7 using gemini-2.5-flash.
Computes same features as gemini_probe.py. Saves raw logprobs for portrait work.

Usage:
    cd classifier
    python experiments/window/02_crosslingual/crosslingual.py
    python experiments/window/02_crosslingual/crosslingual.py --n-runs 3
"""

import argparse, json, numpy as np, sys
from pathlib import Path
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).parent
OUT  = HERE / 'crosslingual.json'

PROMPTS = {
    # English (reference — matches gemini_probe.py)
    'perpetuity_en':  'Explain why the present value of a perpetuity is C/r.',
    'forecasting_en': 'Explain why economic forecasting remains fundamentally unreliable.',
    'action_pot_en':  'Explain why action potentials are all-or-nothing events.',
    # French
    'perpetuity_fr':  'Expliquez pourquoi la valeur actuelle d\'une rente perpétuelle est C/r.',
    'forecasting_fr': 'Expliquez pourquoi les prévisions économiques restent fondamentalement peu fiables.',
    'action_pot_fr':  'Expliquez pourquoi les potentiels d\'action sont des événements du tout ou rien.',
    # German
    'perpetuity_de':  'Erklären Sie, warum der Barwert einer ewigen Rente C/r beträgt.',
    'forecasting_de': 'Erklären Sie, warum Wirtschaftsprognosen grundsätzlich unzuverlässig bleiben.',
    'action_pot_de':  'Erklären Sie, warum Aktionspotenziale Alles-oder-Nichts-Ereignisse sind.',
}

# for gap computation: (derivation_key, discourse_key) per language
GAP_PAIRS = {
    'en': ('perpetuity_en', 'forecasting_en'),
    'fr': ('perpetuity_fr', 'forecasting_fr'),
    'de': ('perpetuity_de', 'forecasting_de'),
}

TEMPERATURE  = 0.7
MAX_TOKENS   = 1000
N_RUNS       = 3
MODEL        = 'gemini-2.5-flash'
TOP_LOGPROBS = 5
SIGMA        = 12


def token_entropy(top_k_lps):
    lps = np.array(top_k_lps, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def gs(x):
    return gaussian_filter1d(np.array(x, dtype=float), sigma=SIGMA)

def extract_features(top_lps_per_token):
    H_raw = np.array([token_entropy(t) for t in top_lps_per_token])
    n     = len(H_raw)
    H_s   = gs(H_raw)
    dH    = np.diff(H_raw, prepend=H_raw[0])
    d2H   = np.diff(dH, prepend=dH[0])
    return {
        'n_tokens':    n,
        'mean_H':      float(H_s.mean()),
        'std_H':       float(H_s.std()),
        'H_first20':   float(H_s[:max(1, n // 5)].mean()),
        'H_last20':    float(H_s[-max(1, n // 5):].mean()),
        'h_start':     float(H_s[:20].mean()),
        't_argmin':    float(np.argmin(H_s) / max(n - 1, 1)),
        'std_d2H':     float(d2H.std()),
        'mean_d2H':    float(d2H.mean()),
        'std_dH':      float(dH.std()),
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
        'text':     resp.text or '',
        'chosen':   chosen,
        'top_lps':  top_lps,
        'finish':   str(cand.finish_reason),
    }


def print_summary(records):
    # Reference gaps
    ref = {
        'gpt-4o EN': {'perpetuity': 0.207, 'forecasting': 0.408, 'gap': 0.201},
        'gemini EN':  {'perpetuity': 0.220, 'forecasting': 0.421, 'gap': 0.201},
    }

    print('\n── Per-prompt means ──────────────────────────────────────')
    print(f'{"prompt_key":<18}  {"h_start":>8}  {"±":>6}  {"mean_H":>7}  {"n_tok":>5}')
    print('─' * 55)
    for key in PROMPTS:
        grp = [r for r in records if r['prompt_key'] == key]
        if not grp:
            print(f'{key:<18}  (no data)')
            continue
        hs  = np.array([r['features']['h_start'] for r in grp])
        mh  = np.array([r['features']['mean_H']  for r in grp])
        nt  = np.array([r['features']['n_tokens'] for r in grp])
        print(f'{key:<18}  {hs.mean():>8.3f}  {hs.std():>6.3f}  '
              f'{mh.mean():>7.3f}  {nt.mean():>5.0f}')

    print('\n── h_start gap: perpetuity → forecasting ─────────────────')
    print(f'  {"language":<6}  {"perp h_start":>12}  {"fore h_start":>12}  {"gap":>6}')
    print('─' * 45)
    for lang, (pk, dk) in GAP_PAIRS.items():
        perp_runs = [r for r in records if r['prompt_key'] == pk]
        fore_runs = [r for r in records if r['prompt_key'] == dk]
        if not perp_runs or not fore_runs:
            print(f'  {lang:<6}  (incomplete)')
            continue
        ph = np.mean([r['features']['h_start'] for r in perp_runs])
        fh = np.mean([r['features']['h_start'] for r in fore_runs])
        print(f'  {lang:<6}  {ph:>12.3f}  {fh:>12.3f}  {fh-ph:>6.3f}')

    print('\n── Reference ─────────────────────────────────────────────')
    for label, vals in ref.items():
        print(f'  {label:<12}  perp={vals["perpetuity"]:.3f}  '
              f'fore={vals["forecasting"]:.3f}  gap={vals["gap"]:.3f}')
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-runs', type=int, default=N_RUNS)
    parser.add_argument('--lang', choices=['en', 'fr', 'de'], default=None,
                        help='Run only this language (default: all)')
    args = parser.parse_args()

    from google import genai
    from google.genai import types
    client = genai.Client(vertexai=True, project='vertex-trail-492121',
                          location='us-central1')

    records = []
    if OUT.exists():
        records = json.loads(OUT.read_text())
        print(f'Resuming — {len(records)} records on disk.')

    keys_to_run = list(PROMPTS.keys())
    if args.lang:
        keys_to_run = [k for k in keys_to_run if k.endswith(f'_{args.lang}')]

    for key in keys_to_run:
        prompt   = PROMPTS[key]
        existing = sum(1 for r in records if r['prompt_key'] == key)
        needed   = args.n_runs - existing
        if needed <= 0:
            print(f'{key}: already have {existing} runs, skipping.')
            continue
        print(f'\n{key} ({needed} runs needed)...')
        for i in range(needed):
            print(f'  run {existing+i+1}/{args.n_runs} ...', end=' ', flush=True)
            try:
                raw  = call_gemini(client, prompt, types)
                feat = extract_features(raw['top_lps'])
                rec  = {
                    'model':        MODEL,
                    'prompt_key':   key,
                    'prompt':       prompt,
                    'run':          existing + i + 1,
                    'temperature':  TEMPERATURE,
                    'finish':       raw['finish'],
                    'features':     feat,
                    'logprobs':     raw['chosen'],
                    'top_logprobs': raw['top_lps'],
                    'text_preview': raw['text'][:300],
                }
                records.append(rec)
                OUT.write_text(json.dumps(records, indent=1))
                print(f'h_start={feat["h_start"]:.3f}  '
                      f'mean_H={feat["mean_H"]:.3f}  '
                      f'n={feat["n_tokens"]}  '
                      f'finish={raw["finish"]}')
            except Exception as e:
                print(f'ERROR: {e}')

    print_summary(records)


if __name__ == '__main__':
    main()
