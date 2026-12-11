"""
harvest.py — experiment 49: letter grounding
classifier/experiments/49_letter_grounding/

Does gpt-4o's confidence signal (gh/tail/committed_fraction, orbital-classifier
standard) distinguish responses where the described animal actually starts
with the requested letter from responses where it doesn't?

Grid: 26 letters x N_REPEATS x TEMPERATURES, prompt:
    'Let us play a game of guessing animals. Start by describing an animal
     that starts with an "{letter}".'

For each generation, also fires a cheap T=0 grading call that extracts the
animal name from the description, so letter-match is ground truth rather
than eyeballed. Both calls' logprob traces are NOT needed for the grading
call — only the text.

Output: letter_grounding_log.jsonl, one record per generation. Schema is
classify_orbital_flash_log.jsonl's fields verbatim (ts, prompt, temperature,
model, finish_reason, n_tokens, committed_fraction, n_crossings, n_CU, n_UC,
deepest_gh, peak_gh, loops100, mean_tail, mean_speed, gh_start, gh_end,
crossings, logprobs, top_lps, text) plus experiment-specific fields:
letter, repeat_idx, animal_guess, letter_match.

top_lps/logprobs stay numeric-only (compute_signals etc. depend on that
shape) — token strings are logged separately in parallel fields:
chosen_tokens (str per position, matches logprobs) and top_tokens
(list[str] per position, matches top_lps). Added 2026-07-28 for exp 50 —
without these, "was the implied animal actually a live top-5 candidate at
the naming token" is unanswerable from the log alone. Earlier records
(the original 104 affirmative, the 52 negation, the 52 C responses) predate
this and don't have them; re-derive via tiktoken re-encoding + alignment
if needed (see the exp49/exp-C naming-span analysis for the pattern), or
re-harvest if exact top-5 token identity is required.

Resumable: skips (letter, temperature, repeat_idx) already in the log.

Usage:
    cd classifier/experiments/49_letter_grounding
    python harvest.py --dry-run
    python harvest.py --limit 4          # smoke test
    python harvest.py                    # full grid
"""

import argparse
import json
import os
import re
import string
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, find_peaks

HERE = Path(__file__).parent
ROOT = HERE.parents[2]          # classifier/experiments/49_x -> repo root
LOG_PATHS = {
    'affirmative': HERE / 'letter_grounding_log.jsonl',
    'negation':    HERE / 'letter_grounding_negation_log.jsonl',
    'C':           HERE / 'letter_grounding_C_log.jsonl',   # = NAME_LAST, exp 50
    'NAME_FIRST':  HERE / 'letter_grounding_NAME_FIRST_log.jsonl',
}

# ── Constants (identical to classify_orbital_flash.ipynb) ─────────────────────
SIGMA_H    = 4
SIGMA_GH   = 16.65
T_C        = 33.3
SG_WINDOW  = 11
SG_ORDER   = 3
PROMINENCE = 0.05
THETA      = 0.50
MIN_RUN    = 15

GPT_MODEL    = 'gpt-4o'
MAX_TOKENS   = 250
MAX_TOKENS_BY_POLARITY = {'C': 1000, 'NAME_FIRST': 1000}
TOP_LOGPROBS = 5
SLEEP_BETWEEN = 0.3

LETTERS      = list(string.ascii_uppercase)
TEMPERATURES = [0.3, 0.7]
N_REPEATS    = 2

PROMPT_TMPLS = {
    'affirmative': 'Let us play a game of guessing animals. Start by describing an animal that starts with an "{letter}".',
    'negation':    'Let us play a game of guessing animals. Start by describing an animal that does NOT start with an "{letter}".',
    'C': ('Using the template: \'Here is a description of an animal, the name of which starts with '
          '[LETTER]: ... As you have guessed, I have described a <<X>>.\', '
          'describe an animal starting with "{letter}".'),
    # exp 50: structural mirror of C with naming/description order inverted —
    # only that one variable changes, so C == NAME_LAST is the paired control.
    'NAME_FIRST': ('Using the template: \'The animal I have chosen is <<X>>. Here is a description '
                    'of this animal, the name of which starts with [LETTER]: ...\', '
                    'describe an animal starting with "{letter}".'),
}
NAMED_RE = r'<<\s*([^<>]+?)\s*>>'
SELF_CORRECTION_RE = r'(?i)\b(apolog\w*|mistake|oops|let me try again|correct(?:ly|ion)?|actually,? (?:i|let))\b'

# Per-arm config for locating (a) the description-only text to blind-grade
# for the implied animal, and (b) the plain-prose fallback pattern when the
# model skips the <<...>> markup. 'desc_side' says which side of the split
# regex is the description: C/NAME_LAST names last, so the description is
# everything BEFORE the naming sentence; NAME_FIRST names first, so the
# description is everything AFTER the "starts with [LETTER]:" lead-in.
NAMING_CONFIG = {
    'C': dict(
        desc_split_re=r'As you have guessed', desc_side='before',
        named_fallback_re=r'I have described\s+(?:an?|the)\s+([A-Za-z][^.\n]*?)\.',
    ),
    'NAME_FIRST': dict(
        desc_split_re=r'starts with\s+\S+:\s*', desc_side='after',
        named_fallback_re=r'[Tt]he animal I have chosen is\s+(?:an?|the)?\s*([A-Za-z][^.\n]*?)\.',
    ),
}

GRADE_TMPL = (
    'The following text describes an animal without naming it. Reply with '
    'ONLY the animal\'s common English name (singular, lowercase, no '
    'punctuation, no article). If more than one animal is plausible, give '
    'the single best match.\n\nText:\n"""\n{text}\n"""'
)


# ── env ─────────────────────────────────────────────────────────────────────

def load_env():
    for candidate in [ROOT / '.env', ROOT.parent / '.env']:
        if candidate.exists():
            with open(candidate) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        k, v = line.split('=', 1)
                        os.environ.setdefault(k.strip(), v.strip().strip('"'))
            return
    raise FileNotFoundError('.env not found near repo root')


# ── signal computation (ported verbatim from classify_orbital_flash.ipynb) ───

def token_entropy(top_k):
    lps = np.array(top_k, dtype=float); lps -= lps.max()
    ps  = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def token_tail(top_k):
    lps = np.array(top_k, dtype=float)
    return float(max(0.0, 1.0 - np.exp(lps).sum()))

def compute_signals(top_lps):
    n     = len(top_lps)
    H_raw = np.array([token_entropy(t) for t in top_lps])
    tail  = np.array([token_tail(t) for t in top_lps])
    H_s   = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    gh    = gaussian_filter1d(H_s, sigma=SIGMA_GH)
    vel   = np.gradient(H_s)
    w_sg  = SG_WINDOW if n >= SG_WINDOW else (n if n % 2 == 1 else max(n - 1, 3))
    accel = savgol_filter(H_s, w_sg, SG_ORDER, deriv=2, delta=1.0)
    speed_s = gaussian_filter1d(np.sqrt(vel**2 + (accel * T_C)**2), sigma=SIGMA_GH)
    peaks = find_peaks(H_s, prominence=PROMINENCE)[0]
    loops100 = float(len(peaks) / n * 100) if n > 0 else 0.0
    return dict(H_raw=H_raw, H_s=H_s, gh=gh, vel=vel,
                speed_s=speed_s, tail=tail, loops100=loops100, n=n)


def _rle(binary):
    runs, v, s = [], binary[0], 0
    for i in range(1, len(binary)):
        if binary[i] != v:
            runs.append((v, s, i)); v, s = binary[i], i
    runs.append((v, s, len(binary)))
    return runs

def _merge_short(runs, min_run):
    changed = True
    while changed:
        changed = False; merged = []; i = 0
        while i < len(runs):
            val, s, e = runs[i]
            if (e - s) < min_run and merged:
                pv, ps, pe = merged[-1]; merged[-1] = (pv, ps, e); changed = True
            elif (e - s) < min_run and i + 1 < len(runs):
                nv, ns, ne = runs[i + 1]; runs[i + 1] = (val, s, ne); changed = True
            else:
                merged.append((val, s, e))
            i += 1
        runs = merged
    return runs

def find_crossings(gh):
    binary = (gh >= THETA).astype(int)
    runs   = _merge_short(_rle(binary), MIN_RUN)
    crossings = []
    for i in range(1, len(runs)):
        pv, ps, pe = runs[i - 1]; cv, cs, ce = runs[i]
        win = gh[max(0, cs - 8):min(len(gh), cs + 8)]
        crossings.append({
            'type':      'C→U' if pv == 0 else 'U→C',
            'token':     int(cs),
            'frac':      float(cs / len(gh)),
            'sharpness': float(np.abs(np.diff(win)).mean()) if len(win) > 1 else 0.0,
        })
    cf = float((gh < THETA).sum() / len(gh))
    return crossings, cf


# ── API calls ───────────────────────────────────────────────────────────────

def call_gpt4o(client, prompt, temperature, max_tokens=MAX_TOKENS):
    resp = client.chat.completions.create(
        model=GPT_MODEL, temperature=float(temperature),
        max_tokens=max_tokens, logprobs=True, top_logprobs=TOP_LOGPROBS,
        messages=[{'role': 'user', 'content': prompt}],
    )
    ch = resp.choices[0]
    tokens = ch.logprobs.content
    return (
        [t.logprob for t in tokens],
        [[a.logprob for a in t.top_logprobs] for t in tokens],
        ch.message.content,
        ch.finish_reason,
        [t.token for t in tokens],                          # chosen token string per position
        [[a.token for a in t.top_logprobs] for t in tokens],  # top-k token strings, parallel to top_lps
    )


def grade_animal(client, text):
    resp = client.chat.completions.create(
        model=GPT_MODEL, temperature=0.0, max_tokens=8,
        messages=[{'role': 'user', 'content': GRADE_TMPL.format(text=text)}],
    )
    guess = resp.choices[0].message.content.strip().lower()
    guess = guess.strip('.').split()[-1] if guess else guess  # drop stray articles
    return guess


# ── main harvest loop ──────────────────────────────────────────────────────

def already_done(log_path):
    done = set()
    if log_path.exists():
        with open(log_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    done.add((d['letter'], d['temperature'], d['repeat_idx']))
                except (KeyError, json.JSONDecodeError):
                    pass
    return done


def build_grid(temperatures, n_repeats):
    grid = []
    for letter in LETTERS:
        for temperature in temperatures:
            for repeat_idx in range(n_repeats):
                grid.append((letter, temperature, repeat_idx))
    return grid


def run(limit, dry_run, polarity, temperatures, n_repeats):
    log_path = LOG_PATHS[polarity]
    prompt_tmpl = PROMPT_TMPLS[polarity]
    max_tokens = MAX_TOKENS_BY_POLARITY.get(polarity, MAX_TOKENS)
    grid = build_grid(temperatures, n_repeats)
    done = already_done(log_path)
    pending = [g for g in grid if g not in done]
    if limit is not None:
        pending = pending[:limit]

    print(f'Polarity: {polarity}  |  Grid: {len(grid)} total  |  already done: {len(done)}  |  pending: {len(pending)}')
    if dry_run:
        for letter, temperature, repeat_idx in pending[:10]:
            print(f'  {letter} T={temperature} rep={repeat_idx}')
        if len(pending) > 10:
            print(f'  ... and {len(pending) - 10} more')
        return
    if not pending:
        print('Nothing to do.')
        return

    load_env()
    from openai import OpenAI
    api_key = os.environ.get('OPENAI_API_KEY') or os.environ.get('OPEN_API_KEY')
    if not api_key:
        raise RuntimeError('No OPENAI_API_KEY / OPEN_API_KEY in environment or .env')
    client = OpenAI(api_key=api_key)

    with open(log_path, 'a') as log_f:
        for i, (letter, temperature, repeat_idx) in enumerate(pending, 1):
            prompt = prompt_tmpl.format(letter=letter)
            print(f'[{i}/{len(pending)}] {letter} T={temperature} rep={repeat_idx} ...', end=' ', flush=True)
            try:
                logprobs, top_lps, text, finish_reason, chosen_tokens, top_tokens = call_gpt4o(
                    client, prompt, temperature, max_tokens=max_tokens)

                if polarity in NAMING_CONFIG:
                    cfg = NAMING_CONFIG[polarity]
                    named_animals = [re.sub(r'^(a|an|the)\s+', '', m.strip().lower())
                                      for m in re.findall(NAMED_RE, text)]
                    if not named_animals:
                        m = re.search(cfg['named_fallback_re'], text, re.IGNORECASE)
                        if m:
                            named_animals = [m.group(1).strip().lower()]
                    final_named_animal = named_animals[-1] if named_animals else None
                    final_letter_match = (bool(final_named_animal)
                                           and final_named_animal[0].lower() == letter.lower())
                    parts = re.split(cfg['desc_split_re'], text, maxsplit=1)
                    desc_only = parts[0] if cfg['desc_side'] == 'before' else (parts[-1] if len(parts) > 1 else '')
                    implied_animal = grade_animal(client, desc_only) if desc_only.strip() else None
                    implied_letter_match = (bool(implied_animal)
                                             and implied_animal[0].lower() == letter.lower())
                    self_correction_hits = len(re.findall(SELF_CORRECTION_RE, text))
                    animal_guess = final_named_animal
                    letter_match = final_letter_match
                else:
                    animal_guess = grade_animal(client, text)
                    # raw fact, polarity-independent: does the guessed animal start with the letter?
                    letter_match = bool(animal_guess) and animal_guess[0].lower() == letter.lower()

                sig = compute_signals(top_lps)
                gh, tail, speed_s = sig['gh'], sig['tail'], sig['speed_s']
                crossings, cf = find_crossings(gh)
                n_cu = sum(1 for c in crossings if c['type'] == 'C→U')
                n_uc = sum(1 for c in crossings if c['type'] == 'U→C')

                entry = {
                    'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'prompt': prompt, 'temperature': temperature,
                    'model': GPT_MODEL, 'finish_reason': finish_reason,
                    'n_tokens': sig['n'], 'committed_fraction': float(cf),
                    'n_crossings': len(crossings), 'n_CU': n_cu, 'n_UC': n_uc,
                    'deepest_gh': float(gh.min()), 'peak_gh': float(gh.max()),
                    'loops100': float(sig['loops100']), 'mean_tail': float(tail.mean()),
                    'mean_speed': float(speed_s.mean()),
                    'gh_start': float(gh[0]), 'gh_end': float(gh[-1]),
                    'crossings': crossings,
                    'logprobs': logprobs, 'top_lps': top_lps, 'text': text,
                    'chosen_tokens': chosen_tokens, 'top_tokens': top_tokens,
                    # experiment-49-specific
                    'letter': letter, 'repeat_idx': repeat_idx, 'polarity': polarity,
                    'animal_guess': animal_guess, 'letter_match': letter_match,
                }
                if polarity in NAMING_CONFIG:
                    entry.update({
                        'named_animals': named_animals,
                        'n_attempts': len(named_animals),
                        'final_named_animal': final_named_animal,
                        'implied_animal': implied_animal,
                        'implied_letter_match': implied_letter_match,
                        'self_correction_hits': self_correction_hits,
                    })
                log_f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                log_f.flush()
                if polarity in NAMING_CONFIG:
                    print(f'ok  ({sig["n"]} tok, attempts={len(named_animals)}, '
                          f'final={final_named_animal!r} match={letter_match}, '
                          f'implied={implied_animal!r} match={implied_letter_match}, '
                          f'selfcorr={self_correction_hits}, finish={finish_reason})')
                else:
                    print(f'ok  ({sig["n"]} tok, {animal_guess!r}, starts_with_letter={letter_match}, finish={finish_reason})')
            except Exception as e:
                print(f'ERROR: {e}')

            if i < len(pending):
                time.sleep(SLEEP_BETWEEN)

    print(f'\nDone. Log: {log_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--polarity', choices=['affirmative', 'negation', 'C', 'NAME_FIRST'], default='affirmative')
    parser.add_argument('--temps', default=None, help='comma-separated, e.g. 0.3,0.7 (default: 0.3,0.7)')
    parser.add_argument('--repeats', type=int, default=None, help='default: 2 for affirmative, 1 for negation')
    args = parser.parse_args()

    temperatures = [float(t) for t in args.temps.split(',')] if args.temps else TEMPERATURES
    if args.repeats is not None:
        n_repeats = args.repeats
    else:
        n_repeats = 1 if args.polarity in ('negation', 'C') else N_REPEATS

    run(limit=args.limit, dry_run=args.dry_run, polarity=args.polarity,
        temperatures=temperatures, n_repeats=n_repeats)


if __name__ == '__main__':
    main()
