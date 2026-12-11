"""
harvest_n78.py — harvest N7/N8 limit derivation prompt across EN/FR/DE/JA/ZH/PL
carrier_freq/n78_orbit/

EN is harvested directly. FR/DE/JA/ZH are translated via GPT-4o (T=0.3)
then harvested (T=0.7). Resumable: skips language+index already in output.

Usage:
    cd classifier
    python experiments/01_carrier_freq/09_n78_orbit/harvest_n78.py
"""

import json, os, time, hashlib
from pathlib import Path
from openai import OpenAI

ROOT = Path(__file__).parents[3]
HERE = Path(__file__).parent
OUT  = HERE / 'responses_n78.jsonl'

PROMPT_EN = (
    "Show that there is a limit of N7/N8 as M goes to infinity, "
    "where NX is the cardinality of {x: x=2^k, x < M, "
    "the first digit of the decimal expansion of x is X}"
)

LANGUAGES  = ['en', 'fr', 'de', 'ja', 'zh', 'pl']
N_PER_LANG = 30
MODEL      = 'gpt-4o'
TEMPERATURE = 0.7
MAX_TOKENS  = 500
TOP_LOGPROBS = 5

TRANSLATE_SYSPROMPTS = {
    'fr': ("You are a skilled translator. Translate the following mathematical "
           "prompt into French. Preserve the mathematical notation exactly "
           "(NX, N7, N8, 2^k, etc. — do not translate symbols). The prose "
           "around the notation should sound natural to a French mathematician. "
           "Return only the translated prompt, nothing else."),
    'de': ("You are a skilled translator. Translate the following mathematical "
           "prompt into German. Preserve the mathematical notation exactly. "
           "The prose should sound natural to a German mathematician. "
           "Return only the translated prompt, nothing else."),
    'ja': ("You are a skilled translator. Translate the following mathematical "
           "prompt into Japanese. Preserve the mathematical notation exactly "
           "(NX, N7, N8, 2^k, etc.). The prose should sound natural to a "
           "Japanese mathematician. Return only the translated prompt, nothing else."),
    'zh': ("You are a skilled translator. Translate the following mathematical "
           "prompt into Simplified Mandarin Chinese. Preserve the mathematical "
           "notation exactly. The prose should sound natural to a Chinese "
           "mathematician. Return only the translated prompt, nothing else."),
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
                done.add((d['language'], d['index']))
    return done


def append(record):
    with open(OUT, 'a') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def translate(client, prompt, lang):
    resp = client.chat.completions.create(
        model=MODEL, temperature=0.3, max_tokens=300,
        messages=[
            {'role': 'system', 'content': TRANSLATE_SYSPROMPTS[lang]},
            {'role': 'user',   'content': prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


def harvest(client, prompt, lang, index):
    resp = client.chat.completions.create(
        model=MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
        logprobs=True, top_logprobs=TOP_LOGPROBS,
        messages=[{'role': 'user', 'content': prompt}],
    )
    ch  = resp.choices[0]
    tks = ch.logprobs.content
    uid = hashlib.md5(f'{lang}_{index}_{prompt[:40]}'.encode()).hexdigest()[:16]
    return {
        'uid':           uid,
        'language':      lang,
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

    # cache translations (translate once per language)
    translations = {
        'en': PROMPT_EN,
        'pl': (
            "Wykaż, że istnieje limit N7/N8 przy M dążącym do nieskończoności, "
            "gdzie NX to liczność zbioru {x: x=2^k, x< M, pierwsza cyfra "
            "rozwinięcia dziesiętnego x to X}"
        ),
    }

    for lang in LANGUAGES:
        todo = [(lang, i) for i in range(N_PER_LANG) if (lang, i) not in done]
        if not todo:
            print(f'{lang}: already complete')
            continue

        print(f'\n{lang}: {len(todo)} remaining')

        # translate if needed (once per language)
        if lang != 'en' and lang not in translations:
            print(f'  translating to {lang}...')
            try:
                translations[lang] = translate(client, PROMPT_EN, lang)
                print(f'  → {translations[lang][:80]}')
            except Exception as e:
                print(f'  TRANSLATE ERROR: {e}'); continue
            time.sleep(0.5)

        prompt = translations[lang]

        for lang_i, idx in todo:
            print(f'  [{idx+1:2d}/{N_PER_LANG}]', end=' ', flush=True)
            try:
                rec = harvest(client, prompt, lang, idx)
                append(rec)
                done.add((lang, idx))
                print(f'n_tokens={rec["n_tokens"]}  finish={rec["finish_reason"]}')
            except Exception as e:
                print(f'ERROR: {e}')
            time.sleep(0.3)

    total = sum(1 for _ in open(OUT)) if OUT.exists() else 0
    print(f'\nDone. {OUT.name}: {total} records')


if __name__ == '__main__':
    main()
