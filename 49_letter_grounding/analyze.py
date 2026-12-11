"""
analyze.py — experiment 49 analysis
classifier/experiments/49_letter_grounding/

Tests the three conjectures in README.md against letter_grounding_log.jsonl:
1. Orbital signals don't separate letter_match True/False (Mann-Whitney).
2. Letter identity (pool size/rarity) predicts match rate better than any signal.
3. T=0.7 match rate >= T=0.3.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

HERE = Path(__file__).parent
LOG = HERE / 'letter_grounding_log.jsonl'

SIGNALS = ['committed_fraction', 'mean_tail', 'n_crossings', 'gh_start',
           'gh_end', 'loops100', 'mean_speed', 'deepest_gh', 'peak_gh']


def load():
    with open(LOG) as f:
        return [json.loads(l) for l in f if l.strip()]


def rank_biserial(u, n1, n2):
    return 1 - (2 * u) / (n1 * n2)


def test_conjecture_1(records):
    match = [d for d in records if d['letter_match']]
    mismatch = [d for d in records if not d['letter_match']]
    print(f'\n=== Conjecture 1: signal separation ===')
    print(f'match N={len(match)}  mismatch N={len(mismatch)}')
    print(f'{"signal":<20}{"med(match)":>12}{"med(mismatch)":>15}{"U-p":>10}{"rank-biserial":>15}')
    any_significant = False
    for sig in SIGNALS:
        a = np.array([d[sig] for d in match], dtype=float)
        b = np.array([d[sig] for d in mismatch], dtype=float)
        u, p = mannwhitneyu(a, b, alternative='two-sided')
        rb = rank_biserial(u, len(a), len(b))
        flag = ' *' if p < 0.05 else ''
        if p < 0.05:
            any_significant = True
        print(f'{sig:<20}{np.median(a):>12.4f}{np.median(b):>15.4f}{p:>10.4f}{rb:>15.3f}{flag}')
    print(f'\nAny signal significant at p<0.05: {any_significant}')
    return any_significant


def test_conjecture_2(records):
    print(f'\n=== Conjecture 2: letter identity vs match rate ===')
    by_letter = defaultdict(list)
    for d in records:
        by_letter[d['letter']].append(d['letter_match'])
    rows = []
    for letter in sorted(by_letter):
        vals = by_letter[letter]
        rate = sum(vals) / len(vals)
        animals = Counter(d['animal_guess'] for d in records if d['letter'] == letter)
        rows.append((letter, rate, len(vals), dict(animals)))
    rows.sort(key=lambda r: r[1])
    for letter, rate, n, animals in rows:
        print(f'  {letter}: match_rate={rate:.2f} (n={n})  animals={animals}')
    full = [r for r in rows if r[1] == 1.0]
    zero = [r for r in rows if r[1] == 0.0]
    print(f'\n100%-match letters: {[r[0] for r in full]}')
    print(f'0%-match letters:   {[r[0] for r in zero]}')
    return rows


def test_conjecture_3(records):
    print(f'\n=== Conjecture 3: temperature vs match rate ===')
    for T in sorted(set(d['temperature'] for d in records)):
        sub = [d for d in records if d['temperature'] == T]
        rate = sum(d['letter_match'] for d in sub) / len(sub)
        print(f'  T={T}: match_rate={rate:.3f}  (n={len(sub)})')


def repeat_pair_agreement(records):
    print(f'\n=== Repeat-pair agreement (same letter+T, 2 reps) ===')
    by_cell = defaultdict(dict)
    for d in records:
        by_cell[(d['letter'], d['temperature'])][d['repeat_idx']] = d['animal_guess']
    same, diff = 0, 0
    for (letter, T), reps in by_cell.items():
        if 0 in reps and 1 in reps:
            if reps[0] == reps[1]:
                same += 1
            else:
                diff += 1
    print(f'  same animal both reps: {same}/{same+diff} ({same/(same+diff):.1%})')


def pool_summary(records):
    print(f'\n=== Overall animal pool ===')
    c = Counter(d['animal_guess'] for d in records)
    for animal, n in c.most_common(15):
        print(f'  {animal:<15} {n}')
    print(f'  total unique animals: {len(c)} / {len(records)} responses')


def main():
    records = load()
    print(f'Loaded {len(records)} records')
    test_conjecture_1(records)
    test_conjecture_2(records)
    test_conjecture_3(records)
    repeat_pair_agreement(records)
    pool_summary(records)


if __name__ == '__main__':
    main()
