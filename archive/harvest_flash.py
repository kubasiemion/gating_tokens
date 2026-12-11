"""
harvest_flash.py — call Gemini 2.5 Flash on all 717 training prompts
classifier/experiments/

Reads data/raw/*.json, calls Flash on each prompt, saves results to
data/raw_flash/ in the same format (regime label preserved from original).

Usage:
    cd classifier
    python3 experiments/harvest_flash.py [--limit N] [--skip_existing]

Resumes automatically if interrupted (--skip_existing is on by default).
"""

import argparse, json, time, sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).parents[1]
RAW_DIR   = ROOT / 'data' / 'raw'
OUT_DIR   = ROOT / 'data' / 'raw_flash'

GEM_MODEL    = 'gemini-2.5-flash'
GEM_PROJECT  = 'vertex-trail-492121'
GEM_LOCATION = 'us-central1'
MAX_TOKENS   = 700
TOP_LOGPROBS = 5
TEMPERATURE  = 0.7


def make_client():
    from google import genai
    return genai.Client(vertexai=True, project=GEM_PROJECT, location=GEM_LOCATION)


def call_flash(client, prompt, sysprompt=None):
    from google.genai import types
    cfg_kwargs = dict(
        max_output_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        response_logprobs=True,
        logprobs=TOP_LOGPROBS,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    if sysprompt:
        cfg_kwargs['system_instruction'] = sysprompt
    resp = client.models.generate_content(
        model=GEM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(**cfg_kwargs),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit',         type=int, default=0,
                    help='Max files to process (0 = all)')
    ap.add_argument('--no_skip',       action='store_true',
                    help='Re-process files even if output exists')
    ap.add_argument('--delay',         type=float, default=0.3,
                    help='Seconds between calls (rate limiting)')
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(RAW_DIR.glob('*.json'))
    if args.limit:
        files = files[:args.limit]
    print(f'Source files : {len(files)}')
    print(f'Output dir   : {OUT_DIR}')

    client = make_client()
    print(f'Gemini client: ready\n')

    done = skipped = errors = 0
    for i, fp in enumerate(files):
        out_path = OUT_DIR / fp.name
        if not args.no_skip and out_path.exists():
            skipped += 1
            continue

        src = json.load(open(fp))
        prompt    = src['prompt']
        sysprompt = src.get('sysprompt') or None

        try:
            raw = call_flash(client, prompt, sysprompt)
        except Exception as e:
            print(f'  ERROR {fp.name}: {e}')
            errors += 1
            time.sleep(2)
            continue

        rec = {
            # preserve ground-truth metadata
            'regime':          src['regime'],
            'originator':      src.get('originator', '?'),
            'source_category': src.get('source_category', '?'),
            'uid':             src.get('uid', fp.stem),
            'prompt':          prompt,
            'note':            src.get('note', ''),
            'source_file':     fp.name,
            # Flash response
            'model':           GEM_MODEL,
            'temperature':     TEMPERATURE,
            'max_tokens':      MAX_TOKENS,
            'top_logprobs_k':  TOP_LOGPROBS,
            'response_text':   raw['text'],
            'finish_reason':   raw['finish_reason'],
            'logprobs':        raw['logprobs'],
            'top_logprobs':    raw['top_logprobs'],
            'n_tokens':        raw['n_tokens'],
            'harvested_at':    datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        }
        with open(out_path, 'w') as f:
            json.dump(rec, f)
        done += 1

        if (i + 1) % 50 == 0 or done % 50 == 0:
            print(f'  [{i+1}/{len(files)}]  done={done}  skipped={skipped}  errors={errors}')

        time.sleep(args.delay)

    print(f'\nFinished.  done={done}  skipped={skipped}  errors={errors}')
    print(f'Output: {OUT_DIR}  ({len(list(OUT_DIR.glob("*.json")))} files)')


if __name__ == '__main__':
    main()
