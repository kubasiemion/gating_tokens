"""
harvest_chinese.py — translate crosslingual prompts to Mandarin Chinese, harvest GPT-4o
carrier_freq/chinese_orbit/

Resumable: skips any uid already in responses_chinese.jsonl.

Usage:
    cd classifier
    python experiments/01_carrier_freq/07_chinese_orbit/harvest_chinese.py
"""

import json, os, time
from pathlib import Path
from openai import OpenAI

ROOT  = Path(__file__).parents[3]
HERE  = Path(__file__).parent
CROSS = ROOT / 'experiments/01_carrier_freq/02_crosslingual/responses_crosslingual.jsonl'
OUT   = HERE / 'responses_chinese.jsonl'

LANG         = 'zh'
TEMPERATURE  = 0.7
MODEL        = 'gpt-4o'
MAX_TOKENS   = 500
TOP_LOGPROBS = 5

TRANSLATE_SYSPROMPT = (
    "You are a skilled translator. Translate the following prompt into Simplified "
    "Mandarin Chinese. Translate idiomatically — the translation should sound natural "
    "to a native speaker and preserve the rhetorical register of the original. "
    "Return only the translated prompt, nothing else."
)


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


def load_en_prompts():
    seen = {}
    with open(CROSS) as f:
        for line in f:
            d = json.loads(line)
            if d.get('language') == 'en':
                uid = d['origin_uid']
                if uid not in seen:
                    seen[uid] = {'origin_uid': uid, 'prompt': d['prompt']}
    return list(seen.values())


def load_done():
    done = set()
    if OUT.exists():
        with open(OUT) as f:
            for line in f:
                d = json.loads(line)
                done.add(d['origin_uid'])
    return done


def append(record):
    with open(OUT, 'a') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def translate(client, prompt):
    resp = client.chat.completions.create(
        model=MODEL, temperature=0.3, max_tokens=400,
        messages=[
            {'role': 'system', 'content': TRANSLATE_SYSPROMPT},
            {'role': 'user',   'content': prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


def harvest(client, prompt_zh, origin_uid):
    resp = client.chat.completions.create(
        model=MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
        logprobs=True, top_logprobs=TOP_LOGPROBS,
        messages=[{'role': 'user', 'content': prompt_zh}],
    )
    ch  = resp.choices[0]
    tks = ch.logprobs.content
    return {
        'uid':            f'{origin_uid}_{LANG}',
        'origin_uid':     origin_uid,
        'language':       LANG,
        'model':          MODEL,
        'temperature':    TEMPERATURE,
        'prompt':         prompt_zh,
        'finish_reason':  ch.finish_reason,
        'n_tokens':       len(tks),
        'text':           ch.message.content,
        'logprobs':       [t.logprob for t in tks],
        'top_logprobs':   [[c.logprob for c in t.top_logprobs] for t in tks],
        'top_logprobs_k': TOP_LOGPROBS,
    }


def main():
    client  = load_env()
    prompts = load_en_prompts()
    done    = load_done()

    print(f'{len(prompts)} EN prompts loaded')
    print(f'{len(done)} already harvested')
    todo = [p for p in prompts if p['origin_uid'] not in done]
    print(f'{len(todo)} remaining\n')

    for i, p in enumerate(todo):
        uid    = p['origin_uid']
        prompt = p['prompt']
        print(f'[{i+1:2d}/{len(todo)}] {uid[:16]}')
        print(f'  EN: {prompt[:80]}' + ('...' if len(prompt) > 80 else ''))

        try:
            prompt_zh = translate(client, prompt)
            print(f'  ZH: {prompt_zh[:80]}' + ('...' if len(prompt_zh) > 80 else ''))
        except Exception as e:
            print(f'  TRANSLATE ERROR: {e}'); continue

        time.sleep(0.3)

        try:
            rec = harvest(client, prompt_zh, uid)
            append(rec)
            done.add(uid)
            print(f'  harvested: n_tokens={rec["n_tokens"]}  finish={rec["finish_reason"]}')
        except Exception as e:
            print(f'  HARVEST ERROR: {e}')

        time.sleep(0.3)

    total = sum(1 for _ in open(OUT)) if OUT.exists() else 0
    print(f'\nDone. {OUT.name}: {total} records')


if __name__ == '__main__':
    main()
