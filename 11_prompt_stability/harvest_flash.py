"""
harvest_flash.py — Gemini 2.5 Flash harvest for exp 11 (prompt stability)
experiments/11_prompt_stability/

Calls Flash N times per prompt via Vertex AI, saves raw responses to raw_flash/.
Output format is identical to the GPT-4o raw/ files so analyse() in run.py
can process both without changes.

Usage:
    cd classifier
    python experiments/11_prompt_stability/harvest_flash.py
    python experiments/11_prompt_stability/harvest_flash.py --n-runs 20
    python experiments/11_prompt_stability/harvest_flash.py --prompt-ids euler torus
"""

import argparse, json, time, sys
from pathlib import Path
from datetime import datetime, timezone

HERE  = Path(__file__).parent
RAW   = HERE / 'raw_flash'
RAW.mkdir(exist_ok=True)

GEM_MODEL    = 'gemini-2.5-flash'
GEM_PROJECT  = 'vertex-trail-492121'
GEM_LOCATION = 'us-central1'
MAX_TOKENS   = 500
TOP_LOGPROBS = 5
TEMPERATURE  = 0.7
N_RUNS       = 12
RETRY_SLEEP  = 5

PROMPTS = {
    'euler':     'Demonstrate that the Euler index of a donut is different from the one of a ball',
    'torus':     'Compare the geometrical and topological properties of a torus and a sphere',
    'automaton': 'Can a set of forbidden words in Solid Dynamics approximate an automaton?',
}


def make_client():
    from google import genai
    return genai.Client(vertexai=True, project=GEM_PROJECT, location=GEM_LOCATION)


def call_flash(client, prompt):
    from google.genai import types
    resp = client.models.generate_content(
        model=GEM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            max_output_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            response_logprobs=True,
            logprobs=TOP_LOGPROBS,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    cand = resp.candidates[0]
    lp   = cand.logprobs_result
    if lp is None:
        raise ValueError('logprobs_result is None — logprobs not returned')
    top_lps = [[c.log_probability for c in tc.candidates]
               for tc in lp.top_candidates]
    chosen  = [c.log_probability for c in lp.chosen_candidates]
    finish  = str(cand.finish_reason)
    return {
        'logprobs':     chosen,
        'top_lps':      top_lps,
        'text':         resp.text or '',
        'finish_reason': finish,
        'n_tokens':     len(chosen),
    }


def harvest(prompt_ids, n_runs, temperature):
    client = make_client()
    total  = len(prompt_ids) * n_runs
    done   = 0

    for pid in prompt_ids:
        prompt = PROMPTS[pid]
        print(f'\n── {pid} ─────────────────────────────────────────────────────')
        print(f'   "{prompt}"')

        for i in range(n_runs):
            out_path = RAW / f'{pid}_run{i:02d}.json'
            if out_path.exists():
                print(f'  run {i:02d}: exists, skipping')
                done += 1
                continue

            print(f'  run {i:02d}: calling Flash...', end=' ', flush=True)
            for attempt in range(3):
                try:
                    r = call_flash(client, prompt)
                    break
                except Exception as e:
                    if attempt < 2:
                        print(f'retry ({e})...', end=' ', flush=True)
                        time.sleep(RETRY_SLEEP)
                    else:
                        print(f'FAILED: {e}')
                        r = None

            if r is None:
                continue

            record = {
                'ts':           datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                'prompt_id':    pid,
                'prompt':       prompt,
                'run_idx':      i,
                'temperature':  temperature,
                'model':        GEM_MODEL,
                'finish_reason': r['finish_reason'],
                'n_tokens':     r['n_tokens'],
                'logprobs':     r['logprobs'],
                'top_lps':      r['top_lps'],
                'text':         r['text'],
            }
            out_path.write_text(json.dumps(record, ensure_ascii=False))
            print(f'ok  {r["n_tokens"]} tokens  finish={r["finish_reason"]}')
            done += 1
            time.sleep(0.5)

        print(f'  ({done}/{total} total)')

    print(f'\nDone. Raw files in: {RAW}')
    print(f'Analyse with:')
    print(f'  python experiments/11_prompt_stability/run.py --analyse-only')


parser = argparse.ArgumentParser()
parser.add_argument('--n-runs',     type=int,   default=N_RUNS)
parser.add_argument('--prompt-ids', nargs='+',  default=list(PROMPTS.keys()))
parser.add_argument('--temp',       type=float, default=TEMPERATURE)
args = parser.parse_args()

unknown = [p for p in args.prompt_ids if p not in PROMPTS]
if unknown:
    print(f'Unknown prompt ids: {unknown}. Valid: {list(PROMPTS.keys())}')
    sys.exit(1)

harvest(args.prompt_ids, args.n_runs, args.temp)
