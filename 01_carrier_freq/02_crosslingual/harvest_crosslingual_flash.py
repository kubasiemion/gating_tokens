"""
harvest_crosslingual_flash.py — Flash crosslingual carrier frequency harvest
classifier/experiments/01_carrier_freq/02_crosslingual/

Reuses the 48 prompt pairs already in responses_crosslingual.jsonl (translations
already done). Fetches Gemini 2.5 Flash responses for EN/FR/DE.

EN: reused from responses_consolidated.jsonl where available (gemini-2.5-flash
    records). If a prompt has no Flash EN response in the corpus, fetches one.
FR/DE: always fetches (new responses).

Writes responses_crosslingual_flash.jsonl. Resumable.

Usage:
    cd classifier
    python experiments/01_carrier_freq/02_crosslingual/harvest_crosslingual_flash.py
"""

import json, os, time
from pathlib import Path
from collections import defaultdict

ROOT  = Path(__file__).parents[3]
HERE  = Path(__file__).parent
SRC   = HERE / 'responses_crosslingual.jsonl'     # GPT-4o crosslingual (has translations)
CONS  = ROOT / 'data/responses_consolidated.jsonl'
OUT   = HERE / 'responses_crosslingual_flash.jsonl'

MODEL        = 'gemini-2.5-flash'
GEM_PROJECT  = 'vertex-trail-492121'
GEM_LOCATION = 'us-central1'
MAX_TOKENS   = 500
TEMPERATURE  = 0.7
TOP_LOGPROBS = 5
LANGUAGES    = ['en', 'fr', 'de']


def make_gem_client():
    from google import genai
    return genai.Client(vertexai=True,
                        project=GEM_PROJECT, location=GEM_LOCATION)


def call_flash(client, prompt):
    from google.genai import types
    resp = client.models.generate_content(
        model=MODEL,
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
    return {
        'text':          resp.text or '',
        'finish_reason': str(cand.finish_reason),
        'logprobs':      chosen,
        'top_logprobs':  top_lps,
        'n_tokens':      len(chosen),
    }


def load_done():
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


def make_record(raw, origin_uid, prompt, lang):
    return {
        'uid':           f'{origin_uid}_{lang}_flash',
        'origin_uid':    origin_uid,
        'language':      lang,
        'model':         MODEL,
        'temperature':   TEMPERATURE,
        'prompt':        prompt,
        'finish_reason': raw['finish_reason'],
        'n_tokens':      raw['n_tokens'],
        'text':          raw['text'],
        'logprobs':      raw['logprobs'],
        'top_logprobs':  raw['top_logprobs'],
        'top_logprobs_k': TOP_LOGPROBS,
    }


def main():
    # Load crosslingual GPT-4o records — gives us prompt text per (origin_uid, lang)
    prompts_by = {}   # (origin_uid, lang) -> prompt text
    origin_uids = []
    seen = set()
    with open(SRC) as f:
        for line in f:
            d = json.loads(line)
            key = (d['origin_uid'], d['language'])
            prompts_by[key] = d['prompt']
            if d['origin_uid'] not in seen:
                origin_uids.append(d['origin_uid'])
                seen.add(d['origin_uid'])

    print(f'Prompt pairs loaded: {len(origin_uids)} prompts × {len(LANGUAGES)} languages')

    # Load existing Flash EN responses from consolidated corpus
    flash_en = {}   # origin_uid -> consolidated record
    with open(CONS) as f:
        for line in f:
            d = json.loads(line)
            if d.get('model') != MODEL or not d.get('top_logprobs'):
                continue
            # match by prompt text
            for uid in origin_uids:
                if (uid, 'en') in prompts_by:
                    if d['prompt'].strip() == prompts_by[(uid, 'en')].strip():
                        flash_en[uid] = d
                        break

    print(f'Flash EN matches found in corpus: {len(flash_en)}/{len(origin_uids)}')

    done = load_done()

    # Write EN from corpus where available
    n_en_corpus = 0
    for uid in origin_uids:
        if (uid, 'en') in done:
            continue
        if uid in flash_en:
            d = flash_en[uid]
            rec = {
                'uid':           f'{uid}_en_flash',
                'origin_uid':    uid,
                'language':      'en',
                'model':         MODEL,
                'temperature':   d.get('temperature'),
                'prompt':        d['prompt'],
                'finish_reason': d.get('finish_reason'),
                'n_tokens':      d['n_tokens'],
                'text':          d['text'],
                'logprobs':      d['logprobs'],
                'top_logprobs':  d['top_logprobs'],
                'top_logprobs_k': d.get('top_logprobs_k', 5),
            }
            append(rec)
            done.add((uid, 'en'))
            n_en_corpus += 1

    print(f'EN records written from corpus: {n_en_corpus}')

    # Fetch Flash responses for all languages (EN if not in corpus, FR+DE always)
    print('\nInitialising Gemini client...')
    client = make_gem_client()
    print('Ready.\n')

    for lang in LANGUAGES:
        needs_fetch = [uid for uid in origin_uids
                       if (uid, lang) not in done
                       and not (lang == 'en' and uid in flash_en)]
        if not needs_fetch:
            print(f'{lang.upper()}: all done or covered by corpus.')
            continue

        print(f'── {lang.upper()}  ({len(needs_fetch)} to fetch) ──────────────────')
        for i, uid in enumerate(needs_fetch):
            prompt = prompts_by.get((uid, lang))
            if prompt is None:
                print(f'  [{i+1:2d}] {uid[:16]}  no prompt found, skipping')
                continue
            try:
                raw = call_flash(client, prompt)
                rec = make_record(raw, uid, prompt, lang)
                append(rec)
                done.add((uid, lang))
                print(f'  [{i+1:2d}/{len(needs_fetch)}] {uid[:16]}  '
                      f'n={raw["n_tokens"]:3d}  finish={raw["finish_reason"]}')
            except Exception as e:
                print(f'  [{i+1:2d}] {uid[:16]}  ERROR: {e}')
            time.sleep(0.3)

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
