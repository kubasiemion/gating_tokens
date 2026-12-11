# Sub-I — Token Geography: Switchboard vs Bucket Contents

**Status:** complete 2026-06-09  
**Scripts:** `l0_token_geography.py` + `l0_frequency_control.py`  
**Output:** `results/token_geography_step4000.json`, `results/token_geography_step143000.json`,
`results/token_geography.txt`, `results/frequency_control.json`

---

## Question

Sub-F established that stratum interiors crystallize to low intrinsic dimension (ID≈75)
while boundary zones remain high-dimensional (ID≈162) — the switchboard picture. But
which tokens are in the switchboard, and which are in the buckets?

This sub-experiment reads the token IDs directly: for every token in the 50K Pythia
vocabulary, compute its boundary proximity (cross_dist = distance to nearest centroid of
a *different* stratum), then decode the token string and examine the geography.

---

## Method

**Boundary proximity:** same cross_dist computation as Sub-F.  
K-means (k=20) on the L0 embedding table → per-token distance to nearest centroid of a
different stratum. Low cross_dist = near a stratum boundary = switchboard zone.
High cross_dist = deep in a single stratum = bucket interior.

**Zone thresholds:**  
- Switchboard: bottom 5% cross_dist (n≈2516 tokens)  
- Interior: top 50% cross_dist (n≈25152 tokens)  
- Middle: the rest

**Steps analyzed:** step4000 (peak bnd_align, clearest crease geometry) and step143000
(fully trained, for comparison).

**Frequency control:** separate script using a single forward pass on the BOS token to
get log P(token | start of sequence) as a corpus-frequency proxy. Spearman ρ between
frequency rank and cross_dist rank.

---

## Results — Token Geography

### Switchboard at step4000 (bottom 5% cross_dist)

Single characters — punctuation, digits 0–9, uppercase A–Z, lowercase a–q:

```
'<|endoftext|>'  '<|padding|>'  '!'  '"'  '#'  '$'  '%'  "'"  '('  ')'  '*'
'+'  ','  '-'  '.'  '/'  '0'  '1'  '2'  '3'  '4'  '5'  '6'  '7'  '8'  '9'
':'  ';'  '<'  '='  '>'  '?'  '@'  'A'  'B'  'C'  ... 'Z'  'a'  'b'  ... 'q'
```

Pure syntactic primitives. No semantic content. These tokens appear in every domain,
belong to no single stratum, and consequently sit at the boundary of all of them.
At step4000 the semantic sorting of longer tokens has barely begun — the switchboard
is defined entirely by character-level primitives.

### Switchboard at step143000 (bottom 5% cross_dist)

```
'<|endoftext|>'  '<|padding|>'  '"'  '('  ')'  ','  '-'  '.'  '/'
'0'  '1'  '2'  '3'  '4'  ':'  ';'  '\'  '_'  's'  '{'  '}'
... UTF-8 replacement chars and rare Unicode ...
' a'  ' the'  'en'  'ed'  ' an'  'ing'  ' of'   ← at the threshold edge
```

Notable changes from step4000:
- Most single uppercase letters (A–Z) have LEFT the switchboard (crystallized into buckets)
- Two/three-digit numbers have ENTERED: '17', '21', '27', '29', '35', '36', '38', '51',
  '62', '66', '82', '103', '107', '114', '121', '124', '133', '145', '150', '151', ...
- High-frequency function words appear at the threshold edge: ' a', ' the', ' an', ' of',
  'ing', 'ed', 'en'

### Interior strata at step4000

Strata are organized around morphological/syntactic structure — not yet by content domain:
- Stratum 15 (n=4116): suffixes — 'utt', 'ild', 'ond', 'ether', 'iron', 'elf'
- Stratum 3 (n=3176): adverbs — ' firstly', ' reasonably', ' sooner', ' easiest'
- Stratum 7 (n=3198): past/past-participle verbs — ' fined', ' confirms', ' agrees'
- Stratum 9 (n=2895): proper noun prefixes — ' Mach', 'Fort', ' Chin', ' Pen'
- Stratum 1 (n=2559): biology — ' interleukin', ' suppressor', ' phosphatase', 'immun'
- Stratum 8 (n=1464): personal names — ' Luther', ' Carlo', ' Alan', ' Cox', ' Watson'
- Stratum 4 (n=1763): numbers — ' 457', ' 94', ' 61', ' 131', ' 395'

### Interior strata at step143000

By step143000 the strata are semantically clean at the domain level:

| Stratum | n    | Domain | Sample tokens |
|---------|------|--------|---------------|
| 9       | 5235 | Code / LaTeX | `amsmath`, `ERROR`, `Index`, `Click`, `List`, `print`, `Manager`, `usepackage`, `async` |
| 19      | 4867 | Short subword fragments | `uc`, `ett`, `cr`, `oh`, `OR`, `uv`, `ym`, `ut` |
| 13      | 2887 | Countable nouns (plural) | ` seasons`, ` patents`, ` sections`, ` maps`, ` ages`, ` versions` |
| 1       | 2750 | Abstract nouns | ` opinion`, ` degree`, ` translation`, ` credit`, ` identity`, ` responsibility` |
| 8       | 2562 | Adjectives | ` brief`, ` sad`, ` objective`, ` positive`, ` random`, ` active`, ` effective` |
| 5       | 2498 | Biology / chemistry | ` µm`, ` nm`, ` DNA`, ` glutamate`, ` alpha`, ` IgG`, ` nucleotide`, ` calcium`, ` PCR` |
| 18      | 2463 | Proper nouns (places/institutions) | ` Korea`, ` October`, ` Sons`, ` Spain`, ` Netherlands`, ` Poland`, ` University` |
| 10      | 2069 | Transitive verbs | ` choose`, ` substitute`, ` reflect`, ` pay`, ` governing`, ` prefer`, ` transmit` |
| 16      | 1855 | Past tense verbs | ` died`, ` contributed`, ` imported`, ` born`, ` approved`, ` married`, ` laid` |
| 11      | 1407 | Personal names | ` Donald`, ` Mike`, `Charles`, ` Douglas`, ` Taylor`, ` Jennifer`, ` Justin` |
| 12      | 1309 | Non-English words | ` von`, ` nel`, ` cette`, `¿`, ` pelo`, ` qui`, ` fue`, ` nicht`, ` esta` |
| 0       | 1175 | Numeric strings | `000`, `1301`, `2015`, `2013`, `001`, `2014`, `0002`, `00000` |
| 7       |  853 | Number words and years | ` 2018`, ` 1993`, ` 5`, ` six`, ` 18`, ` ten`, ` Six` |

The biology bucket is the most striking: µm, nm, DNA, glutamate, acetyl, nM, alpha, μM,
beta, IgG, nucleotide, calcium, PCR — a complete domain vocabulary crystallized into
one stratum, never mixed with code or names.

### Migration: what moved from interior to switchboard over Phase 3?

1549 tokens entered the switchboard between step4000 and step143000. The top migrants
by frequency are **two and three-digit numbers**: '17', '21', '27', '29', '35', '36',
'38', '51', '62', '66', '82', '103', '107', '114', '121', '124', '133', '145', '150', '151'...

These are genuinely context-neutral: a three-digit number appears as a date, a quantity,
a page number, a code value, a temperature, a year suffix — in any domain. By the end
of Phase 3 the model has resolved that they belong to no stratum and places them at the
boundary of all of them. The single digits (0–9) were already there at step4000; the
two/three-digit tokens catch up during Phase 3.

---

## Results — Frequency Control

**Opus null (pre-specified):** high-frequency tokens get the most gradient updates across
all contexts ("hammered flat"). "Frequent" and "context-neutral" predict the same token
list. Does switchboard membership track frequency rank?

### T1 — Global Spearman ρ

ρ(freq_rank, cross_dist_rank) = **−0.288** (p < 10⁻³⁰⁰, n ≈ 50K)

Negative sign is the correct direction (higher frequency → more switchboard-like).  
But ρ² ≈ 0.08: frequency explains 8% of variance in switchboard rank.  
**Verdict: frequency confound is weak. Context-neutrality does independent work.**

### T2 — Migration analysis

| Group | n | Median freq_rank |
|---|---|---|
| Migrants (new switchboard at step143k) | 1549 | 16919 |
| Stable switchboard (both steps) | 967 | 47316 |
| Stable interior | 15337 | 21540 |

The migrants are NOT the highest-frequency tokens (median rank 16919 = mid-frequency).
Stable switchboard tokens are LESS frequent than both migrants and stable interior
(median rank 47316 — rare tokens that happen to be context-neutral).

KS(migrants vs stable_sw): D=0.440, p=1.7×10⁻¹⁰⁴  
KS(migrants vs stable_int): D=0.174, p=7.0×10⁻³⁸  
The three groups have significantly different frequency distributions, but not in the
pattern the frequency hypothesis predicts.

### T3 — Within-zone frequency distributions

| Zone | n | Median freq_rank | Mean freq_rank |
|---|---|---|---|
| Switchboard | 2516 | 26309 | 27518 |
| Middle | 22636 | 30766 | 29021 |
| Interior | 25152 | 20039 | 21434 |

**Interior tokens are MORE frequent than switchboard tokens.**

KS(switchboard vs interior): D=0.261, p=10⁻¹³⁷

The "hammered flat" story predicts: frequent → switchboard (most gradient, most averaging,
most context-neutral by exhaustion). The data says the opposite: the most frequent tokens
crystallize into domain buckets because their co-occurrence patterns are consistent within
a domain. Frequent content words (the biology vocabulary, the code vocabulary, past-tense
verbs) are highly frequent within their domain and end up as deep bucket interior.

The switchboard holds tokens that are low-to-mid-frequency individually but context-neutral
in the sense that they appear with equal probability across all domains.

**Verdict: the frequency null is rejected on direction, not just on magnitude.**

---

## Interpretation

### What the switchboard contains

Single characters and primitive symbols (step4000): tokens whose meaning is entirely
structural, never referential. A comma or a digit or a bracket is needed by every
domain simultaneously — no stratum can claim it.

Two and three-digit numbers (migration during Phase 3): numbers like '17' and '103'
appear as dates, quantities, identifiers, temperatures, code values in every domain.
The model takes until step143000 to resolve their domain-neutrality, presumably because
it requires enough cross-domain exposure for the gradients to average out.

### What the buckets contain

By step143000, the strata are the model's implicit ontology — its learned partition of
lexical space by distributional role. Biology, code, proper names, adjectives, gerunds,
past-tense verbs, abstract nouns, non-English words: each is a coherent partition of
the kind a linguist would draw, but derived entirely from co-occurrence statistics.

### Connection to gate taxonomy (necessary condition; not closure)

The switchboard tokens at step143000 — `' the'`, `' of'`, `','`, `'.'`, `':'` — overlap
substantially with the gate-prone token list from the gate taxonomy (Exp 31). This is a
necessary condition for the hypothesis that gate events = stratum boundary crossings.
It is NOT closure: overlap of two static token lists is consistent with the dynamic claim
but does not demonstrate it. Closing it requires showing that, during an actual forward
pass, a gate event coincides with the residual stream crossing a stratum boundary.
That is forward-pass work (Sub-A, chess model).

### The frequency reversal

The most important result of the frequency control is not the weak ρ — it is the
directional reversal in T3. If the switchboard were just "tokens without enough gradient
signal to crystallize," the highest-frequency tokens would be there (most gradient, most
averaging). Instead they are in the interior. This means the switchboard is not a
residual category. It is a positive property: tokens actively maintained at the boundary
because the gradient consistently needs them to route between strata.

---

## What this does not prove

- **Semantic strata confirm the clusters are real linguistic objects.** POS and topical
  clusters falling out of k-means on trained embeddings is well-established. The bucket
  content is confirmation the geometry is linguistically meaningful, not additional
  evidence for the crease/gate claims.

- **The gate connection is suggestive, not demonstrated.** Static token-list overlap is
  consistent with the dynamic claim. Forward-pass evidence is required.

- **Frequency control rules out the strong frequency confound, not frequency as a
  partial predictor.** ρ=−0.288 means frequency is a real but weak signal. The
  reversal in T3 kills the "hammered flat" story; it does not eliminate frequency
  from the picture entirely.
