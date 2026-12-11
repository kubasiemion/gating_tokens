"""
harvest_crosslingual.py — sample prompts, translate, harvest FR/DE responses
classifier/experiments/01_carrier_freq/02_crosslingual/

Steps:
  1. Sample 50 diverse prompts from responses_consolidated.jsonl (balanced regimes)
  2. Reuse existing EN responses from the corpus (no new calls)
  3. Translate each prompt to FR and DE idiomatically via GPT-4o
  4. Harvest GPT-4o responses for FR and DE translations
  5. Write responses_crosslingual.jsonl (one record per response, consolidated schema)

Resumable: skips any (uid, language) pair already in the output file.

Usage:
    cd classifier
    python experiments/01_carrier_freq/02_crosslingual/harvest_crosslingual.py
    python experiments/01_carrier_freq/02_crosslingual/harvest_crosslingual.py --n-prompts 50
"""

import argparse, json, os, random, time
from pathlib import Path
from collections import defaultdict

from openai import OpenAI

ROOT     = Path(__file__).parents[3]
HERE     = Path(__file__).parent
DATA     = ROOT / 'data/responses_consolidated.jsonl'
OUT      = HERE / 'responses_crosslingual.jsonl'

LANGUAGES    = ['fr', 'de']
N_PROMPTS    = 50
REGIMES      = ['reasoning', 'bullshit', 'filler']
MIN_TOKENS   = 100
MAX_TOKENS   = 500
TEMPERATURE  = 0.7
MODEL        = 'gpt-4o'
TOP_LOGPROBS = 5

TRANSLATE_SYSPROMPT = (
    "You are a skilled translator. Translate the following prompt into {lang_name}. "
    "Translate idiomatically — the translation should sound natural to a native speaker "
    "and preserve the rhetorical register of the original. Do not add explanations. "
    "Return only the translated prompt, nothing else."
)

LANG_NAMES = {'fr': 'French', 'de': 'German'}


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


def load_consolidated():
    records = []
    with open(DATA) as f:
        for line in f:
            d = json.loads(line)
            records.append(d)
    return records


def sample_prompts(records, n=N_PROMPTS, min_tokens=MIN_TOKENS):
    """
    Sample n prompts balanced across regimes.
    For duplicate prompts (same prompt, multiple runs) keep the longest response.
    """
    # filter: labeled, long enough, gpt-4o
    labeled = [r for r in records
               if r.get('regime') in REGIMES
               and r.get('model') == MODEL
               and r.get('n_tokens', 0) >= min_tokens
               and r.get('top_logprobs')]

    # deduplicate by prompt — keep longest
    by_prompt = defaultdict(list)
    for r in labeled:
        by_prompt[r['prompt'].strip()].append(r)
    deduped = [max(v, key=lambda x: x['n_tokens']) for v in by_prompt.values()]

    # balance across regimes
    by_regime = defaultdict(list)
    for r in deduped:
        by_regime[r['regime']].append(r)

    per_regime = n // len(REGIMES)
    selected = []
    for regime in REGIMES:
        pool = by_regime[regime]
        random.shuffle(pool)
        selected.extend(pool[:per_regime])

    # top up if any regime was short
    remaining = n - len(selected)
    if remaining > 0:
        used_uids = {r['uid'] for r in selected}
        extras = [r for r in deduped if r['uid'] not in used_uids]
        random.shuffle(extras)
        selected.extend(extras[:remaining])

    return selected[:n]


def translate(client, prompt, lang):
    """Translate prompt to lang using GPT-4o. Returns translated string."""
    sysprompt = TRANSLATE_SYSPROMPT.format(lang_name=LANG_NAMES[lang])
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.3,   # low T for translation consistency
        max_tokens=300,
        messages=[
            {'role': 'system', 'content': sysprompt},
            {'role': 'user',   'content': prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


def harvest(client, prompt, uid, lang):
    """Fetch GPT-4o response with logprobs. Returns consolidated-schema dict."""
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        logprobs=True,
        top_logprobs=TOP_LOGPROBS,
        messages=[{'role': 'user', 'content': prompt}],
    )
    ch  = resp.choices[0]
    tks = ch.logprobs.content
    return {
        'uid':           f'{uid}_{lang}',
        'origin_uid':    uid,
        'language':      lang,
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


def load_done():
    """Return set of (origin_uid, language) already harvested."""
    done = set()
    if OUT.exists():
        with open(OUT) as f:
            for line in f:
                d = json.loads(line)
                done.add((d['origin_uid'], d['language']))
    return done


def append(record):
    with open(OUT, 'a') as f:
        f.write(json.dumps(record) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-prompts', type=int, default=N_PROMPTS)
    parser.add_argument('--seed',      type=int, default=42)
    parser.add_argument('--lang',      choices=LANGUAGES, default=None,
                        help='Harvest only this language (default: all)')
    args = parser.parse_args()

    random.seed(args.seed)
    client = load_env()

    print('Loading consolidated corpus...')
    records = load_consolidated()

    print(f'Sampling {args.n_prompts} prompts...')
    selected = sample_prompts(records, n=args.n_prompts)
    by_regime = defaultdict(int)
    for r in selected:
        by_regime[r['regime']] += 1
    print(f'  Selected: {dict(by_regime)}')

    # Write EN records from corpus (no API calls)
    done = load_done()
    n_en_written = 0
    for r in selected:
        if (r['uid'], 'en') not in done:
            rec = {
                'uid':           f'{r["uid"]}_en',
                'origin_uid':    r['uid'],
                'language':      'en',
                'model':         r['model'],
                'temperature':   r.get('temperature'),
                'prompt':        r['prompt'],
                'finish_reason': r.get('finish_reason'),
                'n_tokens':      r['n_tokens'],
                'text':          r['text'],
                'logprobs':      r['logprobs'],
                'top_logprobs':  r['top_logprobs'],
                'top_logprobs_k': r.get('top_logprobs_k', 5),
            }
            append(rec)
            done.add((r['uid'], 'en'))
            n_en_written += 1
    print(f'  EN records written from corpus: {n_en_written}')

    langs = [args.lang] if args.lang else LANGUAGES
    translations = {}   # (uid, lang) -> translated prompt

    for lang in langs:
        print(f'\n── {lang.upper()} ──────────────────────────────────────────')
        for i, r in enumerate(selected):
            uid    = r['uid']
            prompt = r['prompt']

            if (uid, lang) in done:
                print(f'  [{i+1:2d}/{len(selected)}] {uid[:16]}  already done, skipping')
                continue

            # translate
            if (uid, lang) not in translations:
                try:
                    translated = translate(client, prompt, lang)
                    translations[(uid, lang)] = translated
                except Exception as e:
                    print(f'  [{i+1:2d}] TRANSLATE ERROR: {e}')
                    continue
            else:
                translated = translations[(uid, lang)]

            # harvest
            try:
                rec = harvest(client, translated, uid, lang)
                append(rec)
                done.add((uid, lang))
                print(f'  [{i+1:2d}/{len(selected)}] {uid[:16]}  '
                      f'n={rec["n_tokens"]:3d}  finish={rec["finish_reason"]}')
            except Exception as e:
                print(f'  [{i+1:2d}] HARVEST ERROR: {e}')

            time.sleep(0.2)   # gentle rate limiting

    # summary
    all_records = []
    if OUT.exists():
        with open(OUT) as f:
            for line in f:
                all_records.append(json.loads(line))

    by_lang = defaultdict(int)
    for rec in all_records:
        by_lang[rec['language']] += 1
    print(f'\nDone. {OUT.name}:')
    for lang, n in sorted(by_lang.items()):
        print(f'  {lang}: {n} records')


if __name__ == '__main__':
    main()
