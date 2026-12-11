# carrier_freq/japanese_orbit — Orbit geometry in Japanese

*Started 2026-04-16 · classifier/experiments/carrier_freq/japanese_orbit/*

---

## Motivation

The speed invariance experiment confirmed that orbital speed (arc/token in
normalized phase space) is approximately constant within states across EN/FR/DE
and across temperatures. But EN, FR, and DE are structurally similar: Indo-European
grammar, Latin script, comparable tokenization density.

Japanese breaks all of these:
- **Script:** kanji, hiragana, katakana — no Latin characters
- **Tokenization:** kanji compounds pack more meaning per token than Latin words;
  token boundaries do not align with morpheme boundaries the way they do in
  space-delimited languages
- **Grammar:** SOV order, postpositions, topic-comment structure, heavy use of
  sentence-final particles — clause structure is right-branching in a way that
  places resolution late in the sentence
- **Corpus density:** Japanese is heavily represented in GPT-4o training data,
  but the constraint structure encoded in the corpus is linguistically distant
  from EN/FR/DE

If orbital speed and carrier frequency hold in Japanese at approximately the same
values as EN/FR/DE (within state, after model calibration), the universality
claim is strong: the orbit geometry is a property of the constraint-evaluation
mechanism, not of surface linguistic structure.

If they diverge — especially if wired_tight speed differs — it would suggest
that tokenization density and script interact with orbit amplitude in a way that
is not purely state-driven.

---

## Working hypothesis

> Orbital speed and carrier frequency (loops/100t) within each section state are
> approximately equal in Japanese and EN/FR/DE for GPT-4o. The language effect
> visible in wired_prose (EN slightly faster than FR/DE, ~10%) either disappears
> or reverses in Japanese, depending on whether the effect is script-driven or
> grammar-driven.

**Corollary:** if Japanese tokenization packs more semantic content per token,
and the constraint evaluation cycle operates per-token, then loops/100t might be
lower in Japanese (fewer but denser cycles) or speed might be higher (larger
amplitude per cycle). Either deviation would be interpretable.

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| Speed and loops/100t match EN within state | Orbit geometry is universal; tokenization doesn't matter |
| Speed matches EN but loops/100t differs | Frequency changes; amplitude adjusts to compensate |
| loops/100t lower in Japanese | Denser tokens → fewer but longer cycles; tokenization affects frequency |
| wired_tight speed matches Flash level | Japanese tokenization mimics Flash's tighter commitment |
| All states diverge from EN | Orbit geometry is language-specific; universality claim fails |
| wired_prose language effect reverses | Grammar structure (not script) drives the EN/FR/DE effect |

---

## Design

**Prompts:** the same 50 EN prompts used in the crosslingual experiment
(`responses_crosslingual.jsonl`), translated to Japanese via GPT-4o at T=0.3
(idiomatic, not literal).

**Models:** GPT-4o. Flash optional second pass if time permits.

**Harvest:** `harvest_japanese.py` — translates the 50 EN prompts to Japanese,
harvests GPT-4o responses with logprobs (max_tokens=500, top_logprobs=5, T=0.7).
Output: `responses_japanese.jsonl`.

**Analysis:** `run.py` — computes orbital speed and carrier frequency per section
for Japanese, compares to EN/FR/DE from `responses_crosslingual.jsonl`.

**Primary comparisons:**
1. loops/100t by state: JA vs EN/FR/DE (Kruskal-Wallis)
2. speed by state: JA vs EN/FR/DE
3. pole location (gh_mean) by state: JA vs EN/FR/DE — does the attractor sit
   at the same H level in Japanese?
4. State mix: does Japanese spend more/less time in wired_tight vs vacuum states?

---

## Results

*GPT-4o · 50 prompts × EN/FR/DE/JA · 937 sections total*

### loops/100t by state × language

| state | EN | FR | DE | JA | KW p |
|---|---|---|---|---|---|
| wired_tight | 2.80 | 2.94 | 2.70 | **2.89** | 0.476 |
| wired_prose | 3.28 | 3.11 | 3.20 | **3.12** | 0.524 |
| shallow_vacuum | 3.15 | 3.22 | 3.26 | **2.93** | 0.233 |
| deep_vacuum | 3.00 | 2.67 | 3.87 | **2.56** | 0.586 |

**Carrier frequency is universal across all four languages.** ~3.0 loops/100t
survives Japanese — different script, different tokenization, same frequency.
The constraint evaluation clock is not modulated by surface linguistic structure.

### Orbital speed by state × language

| state | EN | FR | DE | JA | KW p |
|---|---|---|---|---|---|
| wired_tight | 0.136 | 0.126 | 0.125 | **0.133** | 0.566 |
| wired_prose | 0.167 | 0.151 | 0.154 | **0.140** | **0.000** |
| shallow_vacuum | 0.182 | 0.174 | 0.167 | **0.158** | **0.014** |
| deep_vacuum | 0.184 | 0.198 | 0.209 | **0.140** | 0.452 |

Speed is not universal. The gradient in wired_prose and shallow_vacuum is clean
and monotone: EN > FR ≈ DE > JA. The crosslingual EN > FR/DE effect extends to
Japanese, which sits lower still. wired_tight is stable across all four (p=0.566).

### Pole location (gh_mean) by state × language

| state | EN | FR | DE | JA | KW p |
|---|---|---|---|---|---|
| wired_tight | 0.224 | 0.219 | 0.219 | **0.244** | 0.105 |
| wired_prose | 0.415 | 0.387 | 0.377 | **0.376** | 0.008 |
| shallow_vacuum | 0.591 | 0.549 | 0.515 | **0.515** | 0.001 |
| deep_vacuum | 0.726 | 0.552 | 0.550 | **0.487** | 0.045 |

Uncommitted attractors sit lower in Japanese. wired_tight pole is stable (p=0.105).
Higher token-level constraint density pulls the uncommitted attractor toward the
committed one — the H gap between committed and uncommitted states narrows.

### Response length

| lang | n | mean tokens | median |
|---|---|---|---|
| EN | 50 | 408.9 | 450 |
| FR | 50 | 448.1 | 485 |
| DE | 50 | 451.9 | 500 |
| JA | 50 | 459.5 | 500 |

---

## Interpretation

**The dissociation is the finding.** Carrier frequency (T_c) and orbital amplitude
(R) belong to different universality classes.

**T_c is universal.** ~3.0 loops/100t holds across EN, FR, DE, and JA — three
writing systems, radically different tokenization granularity, same constraint
evaluation clock. The number of constraint evaluation cycles per 100 tokens is
a property of Language at a level below script and morphology.

**R is not universal.** Orbital speed = R/T_c decreases along the gradient
EN > FR/DE > JA in wired_prose and shallow_vacuum. Japanese kanji compounds
pack more semantic constraint per token than Latin words. Each token resolves
more constraint — the entropy excursion per cycle is smaller, the orbit is
tighter, even though the clock runs at the same rate. Denser tokens → smaller
amplitude, not fewer cycles.

**wired_tight is robust.** Speed (p=0.566) and pole (p=0.105) are both stable
across languages in the committed state. When the model is locked onto a single
derivation chain, the orbit geometry is determined by the commitment mechanism,
not the surface language. The constraint is active; the token content is
irrelevant.

**Uncommitted attractors drift with tokenization density.** The pole in
shallow_vacuum and deep_vacuum is lower in Japanese, closer to the committed
attractor. Denser tokens reduce the entropy gap between committed and uncommitted
states — not because the committed attractor moves, but because the uncommitted
one contracts toward it.

**The specious present conjecture — constrained further.** If one loop = one
prediction-error evaluation cycle, and T_c is universal while R varies, then the
*rate* of constraint evaluation is fixed by Language but the *energy* of each
evaluation depends on how much constraint each token carries. Japanese evaluates
at the same rate but each evaluation is smaller in scope. The clock is linguistic;
the amplitude is typological.

---

## Files

```
README.md                  this file
harvest_japanese.py        translate 50 crosslingual prompts to JA, harvest GPT-4o responses
run.py                     compute speed + carrier for JA, compare to EN/FR/DE
responses_japanese.jsonl   50 harvested responses
results_japanese.jsonl     per-section records (937 sections across EN/FR/DE/JA)
```
