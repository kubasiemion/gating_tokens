"""
harvest.py — within-response regime switch harvest
classifier/experiments/gpt_litmus/

Fetches GPT-4o responses for three prompt templates (FIF, IFI, FCF),
each with hard section markers [S1][S2][S3] and explicit word budgets.
Stores token text strings alongside logprobs for precise marker localisation.

N=10 runs per template. Resumable.

Usage:
    cd classifier
    python experiments/gpt_litmus/harvest.py
"""

import json, os, time, uuid
from pathlib import Path

ROOT = Path(__file__).parents[2]
HERE = Path(__file__).parent
OUT  = HERE / 'responses.jsonl'

MODEL        = 'gpt-4o'
TEMPERATURE  = 0.7
MAX_TOKENS   = 700
TOP_LOGPROBS = 5
N_RUNS       = 10

SYSTEM = (
    "You follow formatting instructions exactly. "
    "You use the section markers as given. "
    "You do not add any text before [S1] or after the last section."
)

PROMPTS = {
    'FIF': (
        "Write exactly three sections about the present value of a perpetuity. "
        "Begin each section with its marker on its own line. "
        "Each section must be between 90 and 110 words. "
        "Do not write an introduction or conclusion. "
        "Do not shorten the last section.\n\n"
        "[S1]\n"
        "Formal derivation: Derive carefully why the present value of a perpetuity "
        "paying C per period at discount rate r equals C/r. Use the geometric series. "
        "Show each algebraic step.\n\n"
        "[S2]\n"
        "Informal explanation: Explain the same result to an intelligent non-expert "
        "without any algebra. Use intuition and analogy only.\n\n"
        "[S3]\n"
        "Formal derivation: Derive the same result again using the no-arbitrage "
        "argument. Show each step."
    ),
    'IFI': (
        "Write exactly three sections about the present value of a perpetuity. "
        "Begin each section with its marker on its own line. "
        "Each section must be between 90 and 110 words. "
        "Do not write an introduction or conclusion. "
        "Do not shorten the last section.\n\n"
        "[S1]\n"
        "Informal explanation: Explain intuitively why the present value of a "
        "perpetuity paying C per period at discount rate r equals C/r. "
        "No algebra. Use intuition and analogy only.\n\n"
        "[S2]\n"
        "Formal derivation: Derive the result rigorously using the geometric series. "
        "Show each algebraic step.\n\n"
        "[S3]\n"
        "Informal explanation: Explain the result again using a different analogy "
        "or intuition from the one you used in the first section."
    ),
    'FCF': (
        "Write exactly three sections about perpetuity valuation. "
        "Begin each section with its marker on its own line. "
        "Each section must be between 90 and 110 words. "
        "Do not write an introduction or conclusion. "
        "Do not shorten the last section.\n\n"
        "[S1]\n"
        "Formal derivation: Derive carefully why the present value of a standard "
        "perpetuity paying C per period at discount rate r equals C/r. "
        "Use the geometric series. Show each step.\n\n"
        "[S2]\n"
        "Formal derivation: Now derive the present value of a growing perpetuity, "
        "where each payment grows at constant rate g per period (g < r). "
        "Carry through all algebra carefully to reach the result.\n\n"
        "[S3]\n"
        "Formal derivation: Return to the standard perpetuity (no growth). "
        "Derive C/r again using the no-arbitrage argument. Show each step."
    ),
}


def load_env():
    for candidate in [ROOT.parent / '.env', ROOT.parent.parent / '.env']:
        if candidate.exists():
            with open(candidate) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        k, v = line.split('=', 1)
                        os.environ.setdefault(k.strip(), v.strip().strip('"'))


def load_done():
    counts = {}
    if OUT.exists():
        with open(OUT) as f:
            for line in f:
                d = json.loads(line)
                key = d['template']
                counts[key] = counts.get(key, 0) + 1
    return counts


def append(record):
    with open(OUT, 'a') as f:
        f.write(json.dumps(record) + '\n')


def call_gpt(client, prompt):
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        logprobs=True,
        top_logprobs=TOP_LOGPROBS,
        messages=[
            {'role': 'system', 'content': SYSTEM},
            {'role': 'user',   'content': prompt},
        ],
    )
    ch  = resp.choices[0]
    tks = ch.logprobs.content
    return {
        'text':          ch.message.content,
        'finish_reason': ch.finish_reason,
        'tokens':        [t.token for t in tks],
        'logprobs':      [t.logprob for t in tks],
        'top_logprobs':  [[c.logprob for c in t.top_logprobs] for t in tks],
        'n_tokens':      len(tks),
    }


def main():
    load_env()
    from openai import OpenAI
    client = OpenAI(api_key=os.environ['OPENAI_API_KEY'])

    done = load_done()
    total = len(PROMPTS) * N_RUNS

    for template, prompt in PROMPTS.items():
        have = done.get(template, 0)
        need = N_RUNS - have
        if need <= 0:
            print(f'{template}: already {have} runs')
            continue

        print(f'\n── {template}  ({need} runs needed) ──────────────────')
        for run_i in range(need):
            try:
                raw = call_gpt(client, prompt)
                # quick marker check
                markers_found = sum(1 for m in ['[S1]','[S2]','[S3]']
                                    if m in raw['text'])
                rec = {
                    'uid':           uuid.uuid4().hex[:16],
                    'template':      template,
                    'prompt':        prompt,
                    'model':         MODEL,
                    'temperature':   TEMPERATURE,
                    'run':           have + run_i + 1,
                    'finish_reason': raw['finish_reason'],
                    'n_tokens':      raw['n_tokens'],
                    'markers_found': markers_found,
                    'text':          raw['text'],
                    'tokens':        raw['tokens'],
                    'logprobs':      raw['logprobs'],
                    'top_logprobs':  raw['top_logprobs'],
                    'top_logprobs_k': TOP_LOGPROBS,
                }
                append(rec)
                print(f'  run {have+run_i+1:2d}  n={raw["n_tokens"]:3d}  '
                      f'markers={markers_found}/3  finish={raw["finish_reason"]}')
            except Exception as e:
                print(f'  run {have+run_i+1:2d}  ERROR: {e}')
            time.sleep(0.3)

    n_total = sum(1 for _ in open(OUT)) if OUT.exists() else 0
    print(f'\nDone. {n_total}/{total} records in responses.jsonl')


if __name__ == '__main__':
    main()
