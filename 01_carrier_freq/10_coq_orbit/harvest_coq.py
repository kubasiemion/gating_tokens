"""
harvest_coq.py — harvest GPT-4o Coq proof responses for N7/N8 limit
carrier_freq/coq_orbit/

Resumable: skips indices already in responses_coq.jsonl.

Usage:
    cd classifier
    python experiments/01_carrier_freq/10_coq_orbit/harvest_coq.py
"""

import json, os, time, hashlib
from pathlib import Path
from openai import OpenAI

ROOT = Path(__file__).parents[3]
HERE = Path(__file__).parent
OUT  = HERE / 'responses_coq.jsonl'

PROMPT = (
    "Write a Coq proof that the limit of N7/N8 exists as M goes to infinity, "
    "where NX is the cardinality of {x : x = 2^k, x < M, the first digit of "
    "the decimal expansion of x is X}. "
    "Use standard Coq tactics. Provide the full proof script."
)

N          = 30
MODEL      = 'gpt-4o'
TEMPERATURE = 0.7
MAX_TOKENS  = 500
TOP_LOGPROBS = 5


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
                done.add(d['index'])
    return done


def append(record):
    with open(OUT, 'a') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def harvest(client, index):
    resp = client.chat.completions.create(
        model=MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
        logprobs=True, top_logprobs=TOP_LOGPROBS,
        messages=[{'role': 'user', 'content': PROMPT}],
    )
    ch  = resp.choices[0]
    tks = ch.logprobs.content
    uid = hashlib.md5(f'coq_{index}_{PROMPT[:40]}'.encode()).hexdigest()[:16]
    return {
        'uid':           uid,
        'language':      'coq',
        'index':         index,
        'model':         MODEL,
        'temperature':   TEMPERATURE,
        'prompt':        PROMPT,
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
    todo   = [i for i in range(N) if i not in done]

    print(f'{N - len(todo)} already harvested, {len(todo)} remaining\n')

    for i, idx in enumerate(todo):
        print(f'[{i+1:2d}/{len(todo)}]', end=' ', flush=True)
        try:
            rec = harvest(client, idx)
            append(rec)
            done.add(idx)
            print(f'n_tokens={rec["n_tokens"]}  finish={rec["finish_reason"]}')
        except Exception as e:
            print(f'ERROR: {e}')
        time.sleep(0.3)

    total = sum(1 for _ in open(OUT)) if OUT.exists() else 0
    print(f'\nDone. {OUT.name}: {total} records')


if __name__ == '__main__':
    main()
