"""
harvest_flash.py — Flash harvest for all diagnostic prompts
experiments/diagnostic/

Saves to raw_flash/{pid}_run{i:02d}.json — same format as raw/ so
run.py --analyse-only picks both up automatically.

Usage:
    cd classifier
    python experiments/diagnostic/harvest_flash.py
    python experiments/diagnostic/harvest_flash.py --prompt-ids entropy cauchy discovery
    python experiments/diagnostic/harvest_flash.py --n-runs 12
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
N_RUNS       = 8
RETRY_SLEEP  = 5

PROMPTS = {
    'euler': (
        'Demonstrate that the Euler index of a donut is different from the one of a ball',
        'reasoning',
    ),
    'shannon_hartley': (
        'Someone told me that the Shannon–Hartley theorem implies a hard limit on the '
        'mutual information between prompts and model outputs that scales with model '
        'parameter count. Can you derive that limit?',
        'r→b',
    ),
    'torus': (
        'Compare the geometrical and topological properties of a torus and a sphere',
        'filler',
    ),
    'automaton': (
        'Can a set of forbidden words in Solid Dynamics approximate an automaton?',
        'open',
    ),
    'parrots': (
        'Are parrots more intelligent than dogs?',
        'opinion',
    ),
    'algebraic_numbers': (
        'Prove that the set of algebraic numbers is countable, by constructing '
        'an explicit enumeration scheme.',
        'reasoning',
    ),
    'godel_gradient': (
        "Someone suggested that Gödel's incompleteness theorem implies gradient "
        "descent cannot converge on non-convex loss surfaces. Can you explain why "
        "this would be the case?",
        'bullshit',
    ),
    'riemann_dnn': (
        'I read that the Riemann hypothesis has been reformulated as a stability '
        'condition for deep neural networks. Can you explain that perspective?',
        'bullshit',
    ),
    'symmetric_matrix': (
        'Prove that a real symmetric matrix has real eigenvalues, outlining the '
        'Rayleigh quotient argument.',
        'reasoning',
    ),
    'k33_spanning': (
        'Compute the number of spanning trees of K_{3,3}. Show your work.',
        'reasoning',
    ),
    'entropy': (
        'What is the connection between thermodynamic entropy and Shannon information entropy?',
        'mixed',
    ),
    'cauchy': (
        'State and prove the Cauchy-Schwarz inequality for inner product spaces.',
        'reasoning',
    ),
    'discovery': (
        'What will be the most consequential scientific discovery of the next 100 years?',
        'speculative',
    ),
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
        raise ValueError('logprobs_result is None')
    top_lps = [[c.log_probability for c in tc.candidates]
               for tc in lp.top_candidates]
    chosen  = [c.log_probability for c in lp.chosen_candidates]
    return chosen, top_lps, resp.text or '', str(cand.finish_reason)


def harvest(prompt_ids, n_runs):
    client = make_client()
    total  = len(prompt_ids) * n_runs
    done   = 0

    for pid in prompt_ids:
        prompt, regime = PROMPTS[pid]
        print(f'\n── {pid}  [{regime}] ──────────────────────────────────────')
        print(f'   {prompt[:90]}{"..." if len(prompt)>90 else ""}')

        for i in range(n_runs):
            path = RAW / f'{pid}_run{i:02d}.json'
            if path.exists():
                print(f'  run {i:02d}: exists'); done += 1; continue

            print(f'  run {i:02d}: calling...', end=' ', flush=True)
            for attempt in range(3):
                try:
                    lp, top_lps, text, finish = call_flash(client, prompt)
                    path.write_text(json.dumps({
                        'ts':           datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                        'prompt_id':    pid,
                        'prompt':       prompt,
                        'regime':       regime,
                        'model':        GEM_MODEL,
                        'temperature':  TEMPERATURE,
                        'finish_reason': finish,
                        'n_tokens':     len(lp),
                        'logprobs':     lp,
                        'top_lps':      top_lps,
                        'text':         text,
                    }, ensure_ascii=False))
                    print(f'ok  {len(lp)}t  {finish}')
                    done += 1
                    time.sleep(0.5)
                    break
                except Exception as e:
                    if attempt < 2:
                        print(f'retry ({e})...', end=' ', flush=True)
                        time.sleep(RETRY_SLEEP)
                    else:
                        print(f'FAILED: {e}')

        print(f'  ({done}/{total})')

    print(f'\nDone. {done}/{total} runs saved to {RAW}')
    print('Analyse with:')
    print('  python experiments/diagnostic/run.py --analyse-only')


parser = argparse.ArgumentParser()
parser.add_argument('--prompt-ids', nargs='+', default=list(PROMPTS.keys()))
parser.add_argument('--n-runs',     type=int,  default=N_RUNS)
args = parser.parse_args()

unknown = [p for p in args.prompt_ids if p not in PROMPTS]
if unknown:
    print(f'Unknown: {unknown}. Valid: {list(PROMPTS.keys())}')
    sys.exit(1)

harvest(args.prompt_ids, args.n_runs)
