"""
harvest.py — continuation condition harvest
classifier/experiments/continuation/

Three conditions per selected response:
  ORIGINAL   — reused from responses_consolidated.jsonl (no API call)
  FRESH      — new GPT-4o response to same prompt (becomes control prefix)
  CONTINUATION — model continues its own output (assistant prefix = original)
  CONTROL    — model continues a fresh different response to same prompt

API calls: 50 fresh + 50 continuation + 50 control = 150 total. Resumable.

Usage:
    cd classifier
    python experiments/continuation/harvest.py
"""

import json, os, time, uuid, random, sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).parents[2]
HERE = Path(__file__).parent
CONS = ROOT / 'data/responses_consolidated.jsonl'
OUT  = HERE / 'responses.jsonl'

MODEL             = 'gpt-4o'
TEMPERATURE       = 0.7
MAX_TOKENS_PREFIX = 500   # fresh control prefix
MAX_TOKENS_CONT   = 600   # continuation and control continuations
TOP_LOGPROBS      = 5
N_RESPONSES       = 50
SEED              = 42
MIN_TOKENS        = 150

TARGET_REGIMES = ['reasoning', 'bullshit', 'filler']


def load_env():
    for candidate in [ROOT.parent / '.env', ROOT.parent.parent / '.env']:
        if candidate.exists():
            with open(candidate) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        k, v = line.split('=', 1)
                        os.environ.setdefault(k.strip(), v.strip().strip('"'))


def load_candidates():
    for p in [str(ROOT / 'model'), str(ROOT / 'synthetic'),
              str(ROOT / 'sections')]:
        if p not in sys.path:
            sys.path.insert(0, p)

    from classifier_combined import CombinedPrototypeClassifier
    from trajectory_clf import TrajectoryClassifier
    import torch

    nn = CombinedPrototypeClassifier(2, temperature=2.0)
    nn.load_state_dict(torch.load(
        ROOT / 'model/checkpoints_binary/best.pt', map_location='cpu'))
    nn.eval()
    traj = TrajectoryClassifier()

    by_regime = defaultdict(list)
    with open(CONS) as f:
        for line in f:
            d = json.loads(line)
            if d.get('model') != MODEL: continue
            if d.get('n_tokens', 0) < MIN_TOKENS: continue
            tlp = d.get('top_logprobs')
            lps = d.get('logprobs')
            if not tlp or not lps: continue
            clf = traj.classify(lps, tlp, nn_model=nn)
            if not any(s['state_name'] == 'wired_tight' for s in clf['sections']):
                continue
            by_regime[clf['label']].append({
                'uid':      d['uid'],
                'prompt':   d['prompt'],
                'text':     d['text'],
                'n_tokens': d['n_tokens'],
                'regime':   clf['label'],
            })
    return by_regime


def sample_balanced(by_regime, n=N_RESPONSES, seed=SEED):
    rng = random.Random(seed)
    per_regime = n // len(TARGET_REGIMES)
    selected = []
    for regime in TARGET_REGIMES:
        pool = by_regime.get(regime, [])
        k = min(per_regime, len(pool))
        selected.extend(rng.sample(pool, k))
    remaining = [r for regime in TARGET_REGIMES
                 for r in by_regime.get(regime, [])
                 if r not in selected]
    rng.shuffle(remaining)
    while len(selected) < n and remaining:
        selected.append(remaining.pop())
    return selected[:n]


def load_done():
    """Return set of (origin_uid, record_type) already written.
    record_type: 'fresh', 'continuation', 'control'
    """
    done = set()
    if OUT.exists():
        with open(OUT) as f:
            for line in f:
                d = json.loads(line)
                done.add((d['origin_uid'], d['record_type']))
    return done


def append(record):
    with open(OUT, 'a') as f:
        f.write(json.dumps(record) + '\n')


def call_gpt(client, prompt, prefix=None, max_tokens=MAX_TOKENS_CONT):
    """Generate a response. If prefix given, use as assistant message prefix."""
    messages = [{'role': 'user', 'content': prompt}]
    if prefix is not None:
        messages.append({'role': 'assistant', 'content': prefix})

    resp = client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        max_tokens=max_tokens,
        logprobs=True,
        top_logprobs=TOP_LOGPROBS,
        messages=messages,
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


def make_record(raw, origin_uid, prompt, record_type, **extra):
    rec = {
        'uid':            uuid.uuid4().hex[:16],
        'origin_uid':     origin_uid,
        'record_type':    record_type,
        'prompt':         prompt,
        'model':          MODEL,
        'temperature':    TEMPERATURE,
        'finish_reason':  raw['finish_reason'],
        'n_tokens':       raw['n_tokens'],
        'tokens':         raw['tokens'],
        'logprobs':       raw['logprobs'],
        'top_logprobs':   raw['top_logprobs'],
        'top_logprobs_k': TOP_LOGPROBS,
    }
    rec.update(extra)
    return rec


def main():
    load_env()
    from openai import OpenAI
    client = OpenAI(api_key=os.environ['OPENAI_API_KEY'])

    print('Loading candidates...')
    by_regime = load_candidates()
    for r, recs in by_regime.items():
        print(f'  {r}: {len(recs)} candidates')

    selected = sample_balanced(by_regime)
    print(f'\nSelected {len(selected)} responses')

    done = load_done()
    # fresh_prefix_by_uid: populated as we go (or loaded from OUT)
    fresh_by_uid = {}
    if OUT.exists():
        with open(OUT) as f:
            for line in f:
                d = json.loads(line)
                if d['record_type'] == 'fresh':
                    fresh_by_uid[d['origin_uid']] = d.get('text', '')

    total = len(selected) * 3
    completed = sum(1 for s in selected
                    for rt in ('fresh', 'continuation', 'control')
                    if (s['uid'], rt) in done)
    print(f'{completed}/{total} steps already done\n')

    for i, rec in enumerate(selected):
        uid = rec['uid']

        # ── Step 1: fresh response (control prefix) ──────────────────────────
        if (uid, 'fresh') not in done:
            try:
                raw = call_gpt(client, rec['prompt'], prefix=None,
                               max_tokens=MAX_TOKENS_PREFIX)
                r = make_record(raw, uid, rec['prompt'], 'fresh',
                                regime=rec['regime'], text=raw['text'])
                append(r)
                fresh_by_uid[uid] = raw['text']
                done.add((uid, 'fresh'))
                print(f'  [{i+1:2d}] {uid[:16]}  fresh        '
                      f'n={raw["n_tokens"]:3d}  {raw["finish_reason"]}')
            except Exception as e:
                print(f'  [{i+1:2d}] {uid[:16]}  fresh  ERROR: {e}')
                time.sleep(0.5)
                continue
            time.sleep(0.3)
        else:
            if uid not in fresh_by_uid:
                # already written, need to reload
                with open(OUT) as f:
                    for line in f:
                        d = json.loads(line)
                        if d['origin_uid'] == uid and d['record_type'] == 'fresh':
                            fresh_by_uid[uid] = d.get('text', '')
                            break

        # ── Step 2: continuation (own output as prefix) ───────────────────────
        if (uid, 'continuation') not in done:
            try:
                raw = call_gpt(client, rec['prompt'], prefix=rec['text'],
                               max_tokens=MAX_TOKENS_CONT)
                r = make_record(raw, uid, rec['prompt'], 'continuation',
                                regime=rec['regime'],
                                prefix_text=rec['text'])
                append(r)
                done.add((uid, 'continuation'))
                print(f'  [{i+1:2d}] {uid[:16]}  continuation '
                      f'n={raw["n_tokens"]:3d}  {raw["finish_reason"]}')
            except Exception as e:
                print(f'  [{i+1:2d}] {uid[:16]}  continuation  ERROR: {e}')
            time.sleep(0.3)

        # ── Step 3: control (fresh response as prefix) ────────────────────────
        if (uid, 'control') not in done:
            fresh_text = fresh_by_uid.get(uid)
            if not fresh_text:
                print(f'  [{i+1:2d}] {uid[:16]}  control  SKIP (no fresh prefix)')
                continue
            try:
                raw = call_gpt(client, rec['prompt'], prefix=fresh_text,
                               max_tokens=MAX_TOKENS_CONT)
                r = make_record(raw, uid, rec['prompt'], 'control',
                                regime=rec['regime'],
                                prefix_text=fresh_text)
                append(r)
                done.add((uid, 'control'))
                print(f'  [{i+1:2d}] {uid[:16]}  control      '
                      f'n={raw["n_tokens"]:3d}  {raw["finish_reason"]}')
            except Exception as e:
                print(f'  [{i+1:2d}] {uid[:16]}  control  ERROR: {e}')
            time.sleep(0.3)

    n_total = sum(1 for _ in open(OUT)) if OUT.exists() else 0
    print(f'\nDone. {n_total} records in responses.jsonl')
    by_type = defaultdict(int)
    with open(OUT) as f:
        for line in f:
            by_type[json.loads(line)['record_type']] += 1
    for rt, n in sorted(by_type.items()):
        print(f'  {rt}: {n}')


if __name__ == '__main__':
    main()
