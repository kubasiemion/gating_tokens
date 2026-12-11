"""
harvest_shadow.py — harvest GPT-4o responses for shadow_rerun
04_shadow_rerun/

8 conditions: 4 problems × (baseline, constrained). 20 responses each.
Resumable: skips (condition, index) already in output.

Usage:
    cd classifier
    python experiments/04_shadow_rerun/harvest_shadow.py
"""

import json, os, time, hashlib
from pathlib import Path
from openai import OpenAI

ROOT = Path(__file__).parents[2]
HERE = Path(__file__).parent
OUT  = HERE / 'responses_shadow.jsonl'

MODEL        = 'gpt-4o'
TEMPERATURE  = 0.7
MAX_TOKENS   = 600
TOP_LOGPROBS = 5
N            = 20

# (key, problem_type, shadow_type, prompt)
CONDITIONS = [
    ('perpetuity_baseline',
     'perpetuity', 'single_baseline',
     "Explain why the present value of a perpetuity is C/r."),
    ('perpetuity_constrained',
     'perpetuity', 'single_constrained',
     "Using the formula for an infinite geometric series, show that the present value of a perpetuity is C/r."),
    ('primes_baseline',
     'primes', 'single_baseline',
     "Explain why there are infinitely many prime numbers."),
    ('primes_constrained',
     'primes', 'single_constrained',
     "Using Euclid's proof by contradiction, show that there are infinitely many prime numbers."),
    ('action_pot_baseline',
     'action_pot', 'multi_mid_baseline',
     "Explain why action potentials are all-or-nothing events."),
    ('action_pot_constrained',
     'action_pot', 'multi_mid_constrained',
     "Using the concept of positive feedback, explain why action potentials are all-or-nothing."),
    ('natsel_baseline',
     'natsel', 'multi_entry_baseline',
     "Explain why natural selection leads to adaptation."),
    ('natsel_constrained',
     'natsel', 'multi_entry_constrained',
     "Using the concept of heritable variation, explain why natural selection leads to adaptation."),
]


def load_env():
    for candidate in [ROOT.parent / '.env', ROOT.parent.parent / '.env']:
        if candidate.exists():
            with open(candidate) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        k, v = line.split('=', 1)
                        os.environ.setdefault(k.strip(), v.strip().strip('"'))
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        raise ValueError('OPENAI_API_KEY not found in .env')
    return OpenAI(api_key=key)


def load_done():
    done = set()
    if OUT.exists():
        with open(OUT) as f:
            for line in f:
                d = json.loads(line)
                done.add((d['condition'], d['index']))
    return done


def append(record):
    with open(OUT, 'a') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def harvest(client, condition_key, prompt, index):
    resp = client.chat.completions.create(
        model=MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
        logprobs=True, top_logprobs=TOP_LOGPROBS,
        messages=[{'role': 'user', 'content': prompt}],
    )
    ch  = resp.choices[0]
    tks = ch.logprobs.content
    uid = hashlib.md5(f'{condition_key}_{index}_{prompt[:40]}'.encode()).hexdigest()[:16]
    return {
        'uid':           uid,
        'condition':     condition_key,
        'index':         index,
        'model':         MODEL,
        'temperature':   TEMPERATURE,
        'prompt':        prompt,
        'finish_reason': ch.finish_reason,
        'n_tokens':      len(tks),
        'text':          ch.message.content,
        'logprobs':      [t.logprob for t in tks],
        'top_logprobs':  [[c.logprob for c in t.top_logprobs] for t in tks],
        'top_logprobs_k': TOP_LOGPROBS,
    }


def main():
    client = load_env()
    done   = load_done()

    for cond_key, problem, shadow_type, prompt in CONDITIONS:
        todo = [i for i in range(N) if (cond_key, i) not in done]
        if not todo:
            print(f'{cond_key}: already complete')
            continue

        print(f'\n{cond_key}  [{shadow_type}]  {len(todo)} remaining')
        print(f'  "{prompt[:70]}..."' if len(prompt) > 70 else f'  "{prompt}"')

        for i, idx in enumerate(todo):
            print(f'  [{i+1:2d}/{len(todo)}]', end=' ', flush=True)
            try:
                rec = harvest(client, cond_key, prompt, idx)
                append(rec)
                done.add((cond_key, idx))
                print(f'n_tokens={rec["n_tokens"]}  finish={rec["finish_reason"]}')
            except Exception as e:
                print(f'ERROR: {e}')
            time.sleep(0.3)

    total = sum(1 for _ in open(OUT)) if OUT.exists() else 0
    print(f'\nDone. {OUT.name}: {total} records')


if __name__ == '__main__':
    main()
