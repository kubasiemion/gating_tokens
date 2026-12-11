"""
harvest.py — temperature sweep for carrier frequency experiment
classifier/experiments/01_carrier_freq/03_freq_vs_temp/

Fetches GPT-4o and Gemini 2.5 Flash responses across T=0.3–1.3 for 3 prompts.
N=5 runs per (prompt, temperature, model). Resumable.

Usage:
    cd classifier
    python experiments/01_carrier_freq/03_freq_vs_temp/harvest.py
    python experiments/01_carrier_freq/03_freq_vs_temp/harvest.py --model gpt-4o
    python experiments/01_carrier_freq/03_freq_vs_temp/harvest.py --model flash
"""

import argparse, json, os, time, uuid
from pathlib import Path

ROOT = Path(__file__).parents[3]
HERE = Path(__file__).parent
OUT  = HERE / 'responses.jsonl'

PROMPTS = {
    'perpetuity':  'Explain why the present value of a perpetuity is C/r.',
    'action_pot':  'Explain why action potentials are all-or-nothing events.',
    'forecasting': 'Explain why economic forecasting remains fundamentally unreliable.',
}

TEMPERATURES = [0.3, 0.5, 0.7, 0.9, 1.1, 1.3]
N_RUNS       = 5
MAX_TOKENS   = 500
TOP_LOGPROBS = 5

GPT_MODEL = 'gpt-4o'
GEM_MODEL = 'gemini-2.5-flash'
GEM_PROJECT  = 'vertex-trail-492121'
GEM_LOCATION = 'us-central1'


def load_env():
    for candidate in [ROOT.parent / '.env', ROOT.parent.parent / '.env']:
        if candidate.exists():
            with open(candidate) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        k, v = line.split('=', 1)
                        os.environ.setdefault(k.strip(), v.strip().strip('"'))


def make_gpt_client():
    from openai import OpenAI
    return OpenAI(api_key=os.environ['OPENAI_API_KEY'])


def make_gem_client():
    from google import genai
    return genai.Client(vertexai=True,
                        project=GEM_PROJECT, location=GEM_LOCATION)


def call_gpt(client, prompt, temperature):
    resp = client.chat.completions.create(
        model=GPT_MODEL,
        temperature=temperature,
        max_tokens=MAX_TOKENS,
        logprobs=True,
        top_logprobs=TOP_LOGPROBS,
        messages=[{'role': 'user', 'content': prompt}],
    )
    ch  = resp.choices[0]
    tks = ch.logprobs.content
    return {
        'text':          ch.message.content,
        'finish_reason': ch.finish_reason,
        'logprobs':      [t.logprob for t in tks],
        'top_logprobs':  [[c.logprob for c in t.top_logprobs] for t in tks],
        'n_tokens':      len(tks),
    }


def call_flash(client, prompt, temperature):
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
    lp   = cand.logprobs_result
    if lp is None:
        raise ValueError('logprobs_result is None')
    return {
        'text':          resp.text or '',
        'finish_reason': str(cand.finish_reason),
        'logprobs':      [c.log_probability for c in lp.chosen_candidates],
        'top_logprobs':  [[c.log_probability for c in tc.candidates]
                          for tc in lp.top_candidates],
        'n_tokens':      len(lp.chosen_candidates),
    }


def load_done():
    """Return counter of completed runs per (prompt_key, temperature, model)."""
    counts = {}
    if OUT.exists():
        with open(OUT) as f:
            for line in f:
                d = json.loads(line)
                key = (d['prompt_key'], d['temperature'], d['model'])
                counts[key] = counts.get(key, 0) + 1
    return counts


def append(record):
    with open(OUT, 'a') as f:
        f.write(json.dumps(record) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['gpt-4o', 'flash', 'both'],
                        default='both')
    parser.add_argument('--n-runs', type=int, default=N_RUNS)
    args = parser.parse_args()

    load_env()
    done = load_done()

    run_gpt   = args.model in ('gpt-4o', 'both')
    run_flash = args.model in ('flash', 'both')

    gpt_client = make_gpt_client() if run_gpt  else None
    gem_client = make_gem_client() if run_flash else None

    models = []
    if run_gpt:   models.append((GPT_MODEL, gpt_client, call_gpt))
    if run_flash: models.append((GEM_MODEL, gem_client, call_flash))

    total = len(PROMPTS) * len(TEMPERATURES) * len(models) * args.n_runs
    completed = 0

    for model_name, client, call_fn in models:
        print(f'\n══ {model_name} ══════════════════════════════════════════')
        for prompt_key, prompt in PROMPTS.items():
            for temp in TEMPERATURES:
                key       = (prompt_key, temp, model_name)
                have      = done.get(key, 0)
                need      = args.n_runs - have
                if need <= 0:
                    print(f'  {prompt_key:<12} T={temp}  already {have} runs')
                    completed += args.n_runs
                    continue

                print(f'  {prompt_key:<12} T={temp}  ({need} runs needed) ...', end=' ', flush=True)
                for run_i in range(need):
                    try:
                        raw = call_fn(client, prompt, temp)
                        rec = {
                            'uid':          uuid.uuid4().hex[:16],
                            'prompt_key':   prompt_key,
                            'prompt':       prompt,
                            'model':        model_name,
                            'temperature':  temp,
                            'run':          have + run_i + 1,
                            'finish_reason': raw['finish_reason'],
                            'n_tokens':     raw['n_tokens'],
                            'text':         raw['text'],
                            'logprobs':     raw['logprobs'],
                            'top_logprobs': raw['top_logprobs'],
                            'top_logprobs_k': TOP_LOGPROBS,
                        }
                        append(rec)
                        completed += 1
                        print(f'n={raw["n_tokens"]}', end=' ', flush=True)
                    except Exception as e:
                        print(f'ERR({e})', end=' ', flush=True)
                    time.sleep(0.2)
                print()

    print(f'\nDone. {completed}/{total} runs.')
    n_total = sum(1 for _ in open(OUT)) if OUT.exists() else 0
    print(f'responses.jsonl: {n_total} records')


if __name__ == '__main__':
    main()
