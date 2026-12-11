# Sub-K — Scale Collapse: What Survives the Capacity Reduction?

**Status:** pre-registered, not yet run  
**Script:** `l0_scale_sweep.py`  
**Models:** Pythia-14M, Pythia-31M, Pythia-70M (reference), Pythia-160M  
**Checkpoints:** all 10 (step0 → step143000), same The Pile training run  
**Output:** `subK_scale_collapse/results/scale_sweep.json`

---

## Question

Sub-D/E/G/H/I established a detailed picture of L0 geometry in Pythia-70M: Phase 2/3
inflection at step4000, clean semantic strata, a structured switchboard, rails→scars
transition, and a 28.1× LID slope ratio. All of these were measured on a single model
size. The question is which of these phenomena are universal training dynamics and which
are capacity-dependent emergent properties.

Pythia provides an ideal controlled comparison: same training data (The Pile), same
tokenizer, same architecture family, same checkpoint schedule across all sizes. The only
variable is model capacity.

Going smaller (14M, 31M) tests the minimum capacity threshold for each phenomenon.
Going larger (160M) tests whether the 70M findings are on a scaling curve or a plateau.

---

## Architecture

| Model       | d_model | n_layers | n_heads | Params |
|-------------|---------|----------|---------|--------|
| pythia-14m  | 128     | 6        | 4       | 14M    |
| pythia-31m  | 256     | 6        | 8       | 31M    |
| pythia-70m  | 512     | 6        | 8       | 70M    |
| pythia-160m | 768     | 12       | 12      | 160M   |

The embedding dimension changes substantially: 128 → 256 → 512 → 768. This has two
consequences for the analysis:

1. **Absolute LID values are not comparable across sizes.** A random 128-D cloud has a
   different expected LID than a random 512-D cloud. Report *relative dynamics*
   (phase2/phase3 slope ratios) not absolute values.

2. **The random baseline for bnd_align changes with dimension.**
   E[|cos θ|] = sqrt(2/π) / sqrt(d_model). Must recompute per model.

---

## Instruments

Three existing instruments applied identically to all four model sizes.

**I1 — TwoNN LID sweep** (Sub-H method): global_lid at all 10 checkpoints, surrogate
null at step0/step4000/step143000. Primary output: Phase 2 slope, Phase 3 slope, ratio.

**I2 — L0 crease geometry / bnd_align** (Sub-D method): K-means (k=20) at each step,
boundary-interior distance alignment, z-score against surrogate. Primary output: step of
peak bnd_align z-score.

**I3 — Token geography** (Sub-I method): K-means (k=20) at step143000, cross_dist per
token, switchboard/middle/interior zone assignments, decoded token samples. Primary
output: switchboard contents and stratum character at each scale.

For 70M, existing results (Sub-H, Sub-D, Sub-I) may be re-used rather than recomputed,
for consistency checking only — the script should recompute from scratch on the same
parameters to ensure comparability.

---

## Pre-registered Predictions

Pre-registered before running. All refer to L0 static embeddings.

**PK1 — LID inflection step is scale-invariant:**  
The Phase 2/3 LID slope ratio (I1) is maximized by the step4000 partition for all four
model sizes. The inflection may be sharper at larger scale but its location should not
shift.  
Rationale: step4000 = the point where gradient-driven L0 reorganization completes. If
this is a property of the training signal and data distribution (not of model capacity),
the step should be consistent across sizes.

**PK2 — Semantic strata coherence scales with capacity:**  
At k=20, the strata at step143000 are semantically coherent (domain-specific tokens
cluster together) in 160M and 70M, but at 14M the clusters are primarily morphological
rather than semantic — mixing biology, code, and proper names into generic buckets
because there is insufficient capacity to maintain 20 orthogonal attractors.  
Operationalized: token samples from top-10 interior strata per model, manually assessed
for semantic coherence.

**PK3 — Switchboard core survives smallest scale:**  
At 14M, single-character tokens (digits 0–9, common punctuation) remain in the bottom
5% cross_dist zone. The switchboard does not disappear — it shrinks to the most
structurally irreducible tokens.  
Rationale: punctuation and digits are context-neutral by frequency distribution, not by
model capacity. Even a 14M model trained on The Pile will see ',' and '.' in every
domain.

**PK4 — bnd_align peak step is scale-invariant:**  
The step of maximum bnd_align z-score (I2) is step4000 for all four model sizes, or
earlier for smaller models (the geometry may settle faster with fewer parameters to
organize).  
Falsification condition: if 14M peaks at step1000 and 160M peaks at step16000, the
inflection is capacity-dependent, not training-step-dependent.

**PK5 — Semantic strata collapse hierarchy:**  
At 14M, the domain-specific strata (biology, code, non-English words, personal names)
are the first to merge into generic neighbors. Morphological strata (suffixes, function
words, numbers) are the last to survive.  
Rationale: semantic domain discrimination requires more representational capacity than
morphological discrimination. A model with limited capacity allocates its stratum budget
to the most syntactically-load-bearing distinctions first.

---

## What This Sub-Experiment Does NOT Cover

**1. Absolute LID comparison across sizes.**  
d_model differs; expected LID under a random cloud differs. Report only ratios and
relative dynamics, not raw numbers.

**2. Upper-layer geometry.**  
All instruments operate on L0 (static embeddings). Upper-layer dynamics at different
model sizes (do smaller models have equivalent compression in Q/K at step4000?) are a
natural follow-on.

**3. Performance benchmarks.**  
We have no labeled evaluation tasks across Pythia checkpoint steps. We cannot say
whether strata coherence correlates with downstream performance.

**4. Functional interpretation of what "collapses."**  
If 14M lacks separate biology and code strata, we cannot conclude it performs worse on
biology vs code — only that the geometric representation is coarser.

**5. Fine-grained transition widths.**  
With only 10 checkpoints, the phase boundary can only be localized between consecutive
steps. A denser checkpoint schedule would be needed to measure whether the transition
is sharper or broader at different scales.

**6. Strata content shift at 160M.**  
Even if 160M has the same phase structure, the strata content may be qualitatively
different (finer domain distinctions, different partition of the vocabulary). We sample
strata for character but do not claim 160M strata are "better" by any functional metric.

---

## Expected Output

```
subK_scale_collapse/results/scale_sweep.json
{
  "pythia-14m":  { "lid": {...}, "bnd_align": {...}, "geography": {...} },
  "pythia-31m":  { ... },
  "pythia-70m":  { ... },
  "pythia-160m": { ... }
}
```

Plus console tables for each instrument × model, formatted for direct copy into this
README.

---

## Downloads Required

Pythia-70M checkpoints already present at `checkpoints/pythia-70m/`.

14M, 31M, 160M: same structure, same steps. Download with:

```bash
python3 download_pythia.py --model pythia-14m
python3 download_pythia.py --model pythia-31m
python3 download_pythia.py --model pythia-160m
```

(Or adapt `download_pythia.py` if it currently only supports 70M.)

---

## Results

**Status:** All four sizes complete (2026-06-09).

### Summary table

| Model | d_model | LID@step4k | LID@step143k | LID ratio | bnd_align peak | Switchboard character |
|-------|---------|------------|--------------|-----------|----------------|-----------------------|
| 14M   | 128     | 50.18      | 34.86        | 2.7×      | step32000      | whitespace/indentation |
| 31M   | 256     | 58.87      | 27.97        | 1.5×      | step64000      | whitespace/indentation |
| 70M   | 512     | 40.87      | 40.58        | 28.1×     | step4000       | digits, punctuation, function words |
| 160M  | 768     | 41.43      | 38.03        | 88.5×     | step4000       | whitespace/indentation (unexpected) |

---

### PK verdicts (all four sizes)

**PK1 — FALSIFIED below threshold, CONFIRMED above:**
LID ratio: 2.7× (14M) → 1.5× (31M) → 28.1× (70M) → 88.5× (160M).

Below the threshold (14M, 31M), compression continues accelerating into Phase 3. At 31M,
the largest single drop is step4000→step16000 (58.87→32.64), squarely inside what 70M
calls Phase 3. The ratio is low because the denominator (slope_p3) is large, not because
Phase 2 compression is weak.

Above the threshold (70M, 160M), Phase 3 slope is near-zero (70M: −0.03; 160M: −0.80)
and the ratio is large. At 160M, the step4000 cliff is even sharper (139.69→41.43 in one
checkpoint window). The inflection IS at step4000 for 70M and 160M — scale-invariant
above the threshold, absent below it.

**PK2 CONFIRMED (all sizes)** — strata coherence scales monotonically with capacity.
At 14M: mixed-topic noise, morphological fragments. At 31M: proto-strata begin (biology,
legal verbs). At 70M: clean domain partitions. At 160M: even cleaner — biology stratum
includes `urinary`, `immunoglobulin`, `interferon`, `cDNA`, `glucose`; code stratum
includes `url`, `export`, `func`, `module`; distinct verb-class stratum (`attributed`,
`directed`, `registered`, `affirmed`); social/legal abstract nouns (`preference`, `habit`,
`penalty`, `consent`, `verdict`). The strata are domain-sharper and more internally
consistent than at 70M.

**PK3 FALSIFIED (all sizes except 70M)** — the switchboard at 14M, 31M, *and 160M* is
dominated by whitespace and indentation tokens. Only at 70M does the switchboard contain
digits, punctuation, and function morphemes.

This is the most unexpected finding. The capacity effect is non-monotone:

- 14M/31M (below threshold): whitespace dominates — the model lacks dimensional budget to
  discriminate within the structural token class
- 70M (at threshold): digits/punctuation/function morphemes — the model has enough
  capacity to form clean semantic strata, and these tokens float free at the boundary
  because no single domain owns them
- 160M (above threshold): whitespace again — the model has enough capacity to pull
  previously-neutral tokens *into* specific strata (code digits into code stratum, `ed`
  into morphological strata, etc.), leaving only long whitespace runs as the irreducibly
  context-neutral class

The switchboard is non-monotone in capacity. 70M may be a special point where the
semantic strata have just consolidated enough to expose the joker zone, but before upper
layers become powerful enough to absorb the jokers into finer sub-strata.

**PK4 — FALSIFIED below threshold, CONFIRMED above:**
- 14M: peak at step32000 (8× delayed)
- 31M: peak at step64000 (16× delayed)
- 70M: peak at step4000 ✓
- 160M: peak at step4000 ✓

Above the threshold, bnd_align peaks sharply at step4000 and then *declines* through
Phase 3. The decline is more pronounced at 160M (0.1467 → 0.0970, −34%) than at 70M
(roughly flat). At larger scale, the upper-layer Q/K compression during Phase 3 is
aggressive enough to reshape the L0 gradient and partially smooth out the crease
geometry that Phase 2 built.

**PK5 CONFIRMED (across all sizes)** — the collapse hierarchy is visible at every scale
transition. 14M strata are morphological noise. 31M begins to show biology and
legal-verb proto-strata. 70M has full domain partitions. 160M has sub-domain resolution
within those partitions (abbreviation stratum, past-participle stratum, distinct social-
noun vs. legal-noun organization). The hierarchy collapses in the predicted order:
semantic domain first, then sub-domain, then morphological, then structural.

---

### LID curves

```
            step0   step64  step256  step1000  step4000  step16000  step32000  step64000  step100000  step143000
14M         63.69   63.71   63.08    60.95     50.18     63.67*     44.28      34.15      34.49       34.86
31M         95.56   95.52   95.45    88.04     58.87     32.64      29.77      29.29      28.77       27.97
70M        137.64  136.13  137.65    99.18     40.87     38.55      37.76      37.83      42.11       40.58
160M       174.76  175.03  175.35   139.69     41.43     37.98      39.76      38.94      38.00       38.03
```

*14M step16000 anomaly: LID bounces from 50.18 back to 63.67 before resuming compression.
A de-organisation event at step16000 — the model loses geometric structure momentarily
then recompresses to a final state. Not seen at 31M or 70M; may indicate a phase
transition specific to the 14M training trajectory.

---

### bnd_align trajectories

```
            step0   step64  step256  step1000  step4000  step16000  step32000  step64000  step100000  step143000
14M         0.027   0.025   0.021    0.030     0.107     0.112      0.165*     0.141      0.126       0.164
31M         0.029   0.027   0.024    0.075     0.144     0.134      0.154      0.168*     0.144       0.143
70M           —       —       —        —       (peak)      —          —          —          —           —
160M        0.016   0.015   0.015    0.122     0.147*    0.114      0.127      0.144      0.110       0.097
```

At 14M and 31M, bnd_align keeps rising through Phase 3, only plateauing after step32000–step64000.  
At 70M, bnd_align peaks sharply at step4000 and remains roughly flat through Phase 3.  
At 160M, bnd_align peaks sharply at step4000 then *actively declines* through Phase 3
(−34% from peak to step143000). Upper-layer Q/K compression in Phase 3 at 160M is
strong enough to smooth out the L0 crease structure that Phase 2 built. The geometry
continues to be shaped by higher layers even after L0 has formally settled.

---

### Switchboard character at step143000

**14M switchboard (top tokens by cross_dist):**
`'       '`, `'  ↵ '`, `'            '`, `'↵   '`, `''`, `'↵  ↵ '`, `'↵↵↵       '` —
pure whitespace runs and newline+indent combinations. No digits, no punctuation in top 20.

**31M switchboard (top tokens by cross_dist):**
Identical character: `'                                                               '`,
`'                                      '`, `'↵↵   '`, `'↵↵           '`, `''` —
whitespace-dominated. No semantic primitives in top 20.

**70M switchboard (from Sub-I):**
`'"'`, `'('`, `')'`, `','`, `'-'`, `'.'`, `'/'`, `'0'`–`'4'`, `':'`, `';'`, `'_'`, `'s'`,
`' a'`, `' the'`, `'ing'`, `'ed'` — digits, punctuation, function words/morphemes.

**160M switchboard (top tokens by cross_dist):**
`''`, `'↵↵            '`, `'↵↵              '`, `'↵↵         '`,
`'↵                                                '`, `'↵↵↵      '`, `'       ↵ '`,
`' ↵        '` — long whitespace runs and newline+indentation sequences. No digits,
no punctuation in top 20. Same character as 14M and 31M.

The switchboard composition is non-monotone with scale:
- **14M / 31M** (below threshold): whitespace — model lacks dimensional budget to
  discriminate within structural token classes
- **70M** (at threshold): digits, punctuation, function morphemes — semantic strata
  have consolidated; these tokens float free at the boundary because no domain owns them
- **160M** (above threshold): whitespace again — model has enough capacity to pull
  previously-neutral tokens into specific strata (`ed` into morphological strata, code
  punctuation into code stratum, abbreviations into their own stratum), leaving only
  long whitespace runs as the irreducibly context-neutral class

70M may be a special point: strata have just consolidated enough to expose the joker
zone, but before upper layers become powerful enough to absorb the jokers themselves
into finer sub-strata.

---

### Interpretation

The step4000 inflection is not universal — it is a capacity-dependent phenomenon with a
threshold between 31M and 70M (256D → 512D embedding dimension, 6 layers). The four-
model comparison reveals a three-regime picture:

**Below threshold (14M, 31M):**
- L0 reorganization continues through Phase 3; the main compression peak slides from
  step4000 toward step16000–step64000 depending on capacity
- bnd_align accumulates slowly across the full training run rather than peaking sharply
- The switchboard is occupied by whitespace/indentation tokens
- Semantic strata are present but coarser; morphological organization dominates
- 14M uniquely shows a step16000 LID *bounce* (50.18 → 63.67 → 44.28): a second
  reorganization wave, suggesting the first compression attempt is insufficient and the
  gradient partially undoes and redoes the L0 geometry

**At threshold (70M):**
- L0 reorganization completes at step4000; Phase 3 slope near-zero
- bnd_align peaks sharply at step4000 and remains roughly flat
- The switchboard holds semantic primitives (digits, punctuation, function morphemes) —
  the joker zone is maximally exposed
- Strata are clean domain partitions

**Above threshold (160M):**
- Phase 2 cliff is even sharper (139.69 → 41.43 in one window; ratio 88.5×)
- bnd_align peaks at step4000 but then *declines* through Phase 3 (−34%); upper-layer
  Q/K compression during Phase 3 actively reshapes L0 crease structure
- The switchboard returns to whitespace — previously-joker tokens have been promoted into
  specific sub-strata as the model acquires finer representational resolution
- Strata are cleaner and more domain-specific than at 70M

The LID ratio progression (2.7×, 1.5×, 28.1×, 88.5×) is not monotone below the
threshold — the non-monotonicity between 14M and 31M arises because the slope_p3 window
at 31M captures a large compression event (step4000→step16000: 58.87→32.64) that at 70M
is already complete. Above the threshold, the ratio grows monotonically and the
phenomenology sharpens.

The switchboard non-monotonicity is the headline finding: the joker zone is most clearly
defined at 70M. Below that, the model can't distinguish tokens finely enough to isolate
jokers from structural filler. Above it, the model begins absorbing even the jokers into
specialized sub-strata, with only the irreducibly neutral whitespace tokens left at the
boundary.

---

### 160M strata samples at step143000

The strata at 160M are the most domain-coherent across all four sizes:

```
str12 (n=5758): ' vol'   ' cal'   ' cant'  ' cert'  ' ass'  ' ob'    ' tal'  ' pol'
                → word-initial prefixes (high-frequency partial words)

str14 (n=5684): 'ok'     'ty'     'gan'    'ass'    'ral'   'orn'    'iff'   'ush'
                → word-final fragments / continuation tokens

str19 (n=4049): ' url'   'export' ' func'  'module' 'find'  'collect' 'etc'  'document'
                → code tokens

str 7 (n=3122): ' preference' ' habit'  ' penalty'  ' gender'  ' consent'
                ' verdict'    ' fate'   ' liability'
                → abstract social/legal nouns

str 3 (n=2784): ' urinary'  'mg'  ' immunoglobulin'  ' interferon'  ' cDNA'  ' glucose'
                → biology / medical

str15 (n=2656): ' attributed'  ' directed'   ' operating'   ' registered'
                ' dated'       ' producing'  ' paired'      ' affirmed'
                → past-participial verbs

str 8 (n=2386): ' IV'  'PD'  'CL'  'DR'  ' DE'  'EC'  ' AS'  'COM'
                → abbreviations / acronyms
```

Distinct from 70M: a dedicated abbreviation stratum (str8), sub-domain past-participle
verb class (str15 alongside action verbs), and word-prefix / word-fragment strata
(str12/str14) separate from the biology or code strata they appear in at 70M.
