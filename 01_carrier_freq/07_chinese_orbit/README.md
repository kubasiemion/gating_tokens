# carrier_freq/chinese_orbit — Orbit geometry in Mandarin Chinese

*Started 2026-04-16 · classifier/experiments/carrier_freq/chinese_orbit/*

---

## Motivation

The Japanese orbit experiment established a dissociation:

- **T_c (carrier frequency) is universal** — ~3.0 loops/100t across EN/FR/DE/JA
- **R (orbital amplitude) is not** — speed gradient EN > FR/DE > JA in wired_prose and shallow_vacuum

The interpretation: denser tokens carry more constraint per token, producing
smaller amplitude oscillations at the same frequency. The clock is universal;
the orbit size is typological.

This maps onto the Coupé et al. (2019) finding: information density × speech rate
≈ constant across languages. Languages with higher information per syllable are
spoken slower; the bits-per-second rate is approximately constant. Our T_c is the
analogue of information rate (constant); our R is the analogue of syllable density
(language-specific).

Mandarin Chinese is at the opposite end of the Coupé spectrum from English:
highest information density per syllable, slowest syllable rate. If the mapping
holds, Chinese should show the smallest orbital amplitude — tighter orbits than
Japanese, same carrier frequency.

**Prediction:** loops/100t ≈ 3.0 in all states (carrier universal). Orbital speed
in wired_prose and shallow_vacuum lower than Japanese (0.140, 0.158). The
uncommitted attractor pole sits even lower than in Japanese.

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| Speed lower than JA in wired_prose/sv | Coupé gradient confirmed; R ∝ 1/information_density |
| Speed ≈ JA | Japanese already at floor; further density doesn't compress amplitude |
| Speed higher than JA | Information density is not the mechanism; script or grammar drives the gradient |
| loops/100t deviates from ~3.0 | Carrier not universal in Chinese; T_c is script-dependent |
| wired_tight speed invariant | Commitment mechanism overrides tokenization density |

---

## Results

*GPT-4o · 50 prompts × EN/FR/DE/JA/ZH · 1199 sections total*

### loops/100t by state × language

| state | EN | FR | DE | JA | ZH | KW p |
|---|---|---|---|---|---|---|
| wired_tight | 2.80 | 2.94 | 2.70 | 2.89 | **2.77** | 0.588 |
| wired_prose | 3.28 | 3.11 | 3.20 | 3.12 | **3.15** | 0.681 |
| shallow_vacuum | 3.15 | 3.22 | 3.26 | 2.93 | **3.21** | 0.310 |
| deep_vacuum | 3.00 | 2.67 | 3.87 | 2.56 | **3.28** | 0.728 |

Carrier frequency is universal across all five languages. ~3.0 loops/100t
survives Chinese — highest information density per syllable in the Coupé corpus,
same constraint evaluation clock as English.

### Orbital speed by state × language

| state | EN | FR | DE | JA | ZH | KW p |
|---|---|---|---|---|---|---|
| wired_tight | 0.136 | 0.126 | 0.125 | 0.133 | **0.141** | 0.256 |
| wired_prose | 0.167 | 0.151 | 0.154 | 0.140 | **0.175** | 0.000 |
| shallow_vacuum | 0.182 | 0.174 | 0.167 | 0.158 | **0.175** | 0.025 |
| deep_vacuum | 0.184 | 0.198 | 0.209 | 0.140 | **0.170** | 0.311 |

**The prediction is falsified.** ZH speed in wired_prose (0.175) exceeds EN
(0.167). The gradient EN > FR/DE > JA does not continue to Chinese — it reverses.
Chinese clusters near EN, not near Japanese. Japanese is anomalously tight;
Chinese is not.

### Pole location (gh_mean) by state × language

| state | EN | FR | DE | JA | ZH | KW p |
|---|---|---|---|---|---|---|
| wired_tight | 0.224 | 0.219 | 0.219 | 0.244 | **0.220** | 0.180 |
| wired_prose | 0.415 | 0.387 | 0.377 | 0.376 | **0.408** | 0.001 |
| shallow_vacuum | 0.591 | 0.549 | 0.515 | 0.515 | **0.581** | 0.000 |
| deep_vacuum | 0.726 | 0.552 | 0.550 | 0.487 | **0.657** | 0.093 |

Pole location reinforces the speed result. ZH poles are near EN in all states.
In shallow_vacuum ZH=0.581 vs EN=0.591, both well above JA=0.515 and DE=0.515.
Chinese uncommitted attractors are not compressed toward the committed one — the
H gap is EN-like, not JA-like.

### Response length

| lang | n | mean tokens | median |
|---|---|---|---|
| EN | 50 | 408.9 | 450 |
| FR | 50 | 448.1 | 485 |
| DE | 50 | 451.9 | 500 |
| JA | 50 | 459.5 | 500 |
| ZH | 50 | 413.2 | 435 |

Chinese responses are shorter than Japanese and comparable to English — consistent
with faster orbital speed and EN-like pole locations.

---

## Interpretation

**T_c is universal.** Confirmed for the fifth time. Five languages, three writing
systems, extreme ends of the Coupé phonological spectrum — same carrier frequency.

**The Coupé gradient does not map onto R.** The prediction that higher
phonological information density would produce tighter orbits is falsified by
Chinese. Japanese is anomalously tight; Chinese is not. The mechanism behind
Japanese compression is not phonological information density per se.

**Japanese is the outlier, not the rule.** The clean EN > FR/DE > JA gradient
in the previous experiment looked like a density effect. Chinese breaks it. The
gradient is real — JA is genuinely lower — but its cause must be sought elsewhere.

**Candidate explanations for Japanese tightness:**

1. **Morphological resolution distance.** Japanese is verb-final (SOV) with
   sentence-final particles. Syntactic resolution is deferred to the end of
   the clause — the model holds more structure in working constraint longer.
   Mandarin is SVO (resolution earlier); this would predict looser orbits
   similar to English. This explanation survives the data.

2. **Tokenization mixing cost.** Japanese mixes three scripts (kanji, hiragana,
   katakana) within a single sentence. Token boundaries cross script boundaries
   in ways that may impose additional constraint overhead not present in
   Chinese (single script) or Latin-alphabet languages.

3. **Training data corpus composition.** GPT-4o's Chinese training data may
   have different rhetorical register distribution from its Japanese data,
   independently affecting the uncommitted state orbit geometry.

**The dissociation holds but the mechanism is revised.** T_c is universal; R
varies. But R does not vary along the Coupé phonological axis. R appears sensitive
to something about clause structure or script heterogeneity specific to Japanese.
The search for what drives R is now the open question.

**In symbolic dynamics terms:** T_c is a conjugacy invariant of the Language-as-Shift
— preserved under recoding (script, tokenization, morphology). R varies because
different codings partition the shift phase space differently; Japanese kanji/kana
mixing may impose a coarser or more heterogeneous partition than Chinese hanzi or
Latin script, producing tighter apparent orbits at the same underlying frequency.

---

## Files

```
README.md                  this file
harvest_chinese.py         translate 50 crosslingual prompts to ZH, harvest GPT-4o responses
run.py                     compute speed + carrier for ZH, compare to EN/FR/DE/JA
responses_chinese.jsonl    50 harvested responses
results_chinese.jsonl      per-section records
```
