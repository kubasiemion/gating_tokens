# h_start_audit — Is the 0.201 gap a structural invariant?

*Started 2026-04-20 · experiments/06_h_start_audit/*

---

## Origin

The number 0.201 appears in P3DC as follows:

> "The h_start gap between derivation and discourse prompts is 0.201 on GPT-4o
> (perpetuity: 0.207, forecasting: 0.408) and 0.201 on Gemini Flash (perpetuity: 0.220,
> forecasting: 0.421). Two different architectures, different training corpora, different
> companies. The same number."

The result rests on N=3 runs per cell and a 2-prompt comparison (perpetuity vs forecasting),
hand-picked as clean exemplars of their respective regimes. The within-cell variance
already visible in the cache (Flash perpetuity h_start range: 0.15–0.26 across 3 runs)
is large relative to the gap (0.20). Agreement to 3 decimal places under these conditions
is more likely small-sample coincidence than structural invariant.

This experiment tests that claim against the full labeled corpus.

---

## Definition

h_start = mean(H_s[:20]), where H_s is Gaussian-smoothed token entropy (σ=12) computed
from top-5 logprobs. It is the mean smoothed entropy over the first 20 tokens of the
response — the opening window before the trajectory settles.

---

## Tautology warning

h_start is a moment of the entropy trajectory. The regime labels (reasoning/bullshit)
are proxies for attractor state (tight vs loose trajectory). Attractor state is defined
by the entropy geometry. Therefore:

    regime label → attractor state → entropy trajectory → h_start gap

The gap is algebraically implied by the classification. Finding it is not independent
evidence of basin structure — it measures the same thing the classifier already encodes,
applied earlier in the trajectory.

**What this experiment can test:**
- Whether the gap is population-stable (not an artifact of two cherry-picked prompts)
- Whether the gap is Münchhausen-independent (not driven by who generated the prompts)
- The size of within-regime variance relative to the gap

**What this experiment cannot test:**
- Whether the basin structure is real — that requires a classification scheme
  orthogonal to the entropy geometry
- Whether the cross-model agreement reflects shared constraint topology or shared
  training targets

The non-tautological residue is temporal specificity: h_start measures commitment at
tokens 1–20, while the classifier measures the full trajectory. The claim that the
gap appears this early — before a search phase — is additional content. But even this
is partly explained by prompt structure: a math proof's first token is already constrained
by the prompt, independently of attractor dynamics.

**Experiment 07 sharpens this.** Flash independently fit centroids sit 0.10–0.25 below
GPT-4o centroids in mean_H across all states (distillation compresses the basin
structure by removing deep_vacuum). If the h_start gap reflected shared pole positions,
it would differ across models. That it agrees (~0.201) means it is measuring
prompt-imposed opening constraint, not attractor basin geometry. The gap is in the
task; the basin positions are in the model.

---

## Conjecture

The h_start gap between reasoning and bullshit regimes is population-stable and
Münchhausen-independent. Specifically:

- The gap in the full labeled corpus is approximately 0.20 for GPT-4o
- The 95% bootstrap CI on the gap contains 0.201
- The gap is stable across prompt originators (copilot vs gemini_thinking)

Cross-model invariance (Flash) cannot be tested from the current corpus — all Flash
records in responses_consolidated.jsonl are unlabeled (from interactive session logs).
The published Flash value (0.202) rests on N=3 per cell and is currently unverified
at population level.

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| CI contains 0.201, stable across originators | Gap is population-level, not prompt-selection artifact |
| CI does not contain 0.201 | Published number was not representative |
| Gap varies by originator | Prompt-generation style is load-bearing; Münchhausen contamination |
| Within-regime SD large relative to gap (d < 1) | Gap real in mean but not a sharp boundary; "basin" framing overstated |

---

## Data

`classifier/data/responses_consolidated.jsonl` — 1068 records total.

Labeled subset: ~747 records with regime ∈ {reasoning, bullshit, filler}.
Restrict to reasoning and bullshit. Exclude filler (regime boundary with bullshit
is less theoretically motivated).

Model breakdown (labeled, approximate):
- GPT-4o: ~680 records (reasoning ~235, bullshit ~245)
- Flash: ~69 records (regime distribution to be verified)

No new API calls required. h_start is computed from top_logprobs already in the corpus.

---

## Design

**Unit of analysis:** individual response records.

**Pipeline:**
1. Load all labeled records from responses_consolidated.jsonl
2. Restrict to regime ∈ {reasoning, bullshit}, model ∈ {gpt-4o, gemini-2.5-flash}
3. Compute h_start = mean(gaussian_filter1d(H_raw, σ=12)[:20]) per record
4. For each model: bootstrap gap distribution (bullshit mean − reasoning mean), N=10000
5. Report: mean gap, 95% CI, effect size (gap / pooled SD)

**Secondary analysis — Münchhausen probe:**
Stratify GPT-4o records by originator (copilot vs gemini_thinking). Test whether
gap differs across originators (Mann-Whitney on h_start within each regime, or
compare gap CIs). If gap is stable across originators, the Münchhausen contamination
does not drive the number.

**Secondary analysis — within-regime variance:**
Report h_start distribution shape for each regime × model cell. High within-regime
variance relative to the gap would mean the basin separation is real in mean but
not a sharp boundary — relevant for claims about "basin structure."

---

## Results (2026-04-20)

GPT-4o population (N=245 reasoning, 255 bullshit):

| metric | value |
|--------|-------|
| gap (bullshit − reasoning) | 0.196 |
| 95% bootstrap CI | [0.173, 0.220] |
| contains published 0.201? | YES |
| MW p-value | 0.000 |
| effect size d | 1.49 |
| pooled SD | 0.131 |
| reasoning h_start range | 0.027 – 0.742 |
| bullshit h_start range | 0.167 – 0.811 |

Münchhausen probe (GPT-4o, by originator):

| originator | n_R | n_B | gap | CI |
|------------|-----|-----|-----|----|
| copilot | 100 | 100 | 0.207 | [0.176, 0.241] |
| gemini_thinking | 110 | 110 | 0.209 | [0.172, 0.245] |
| gpt_web | 10 | 20 | 0.095 | [−0.030, 0.214] |
| opus3 | 10 | 10 | 0.125 | [0.008, 0.248] |

Flash: all 69 records in corpus are unlabeled — cross-model validation not possible
from current data.

**Interpretation:**
The gap is real (p=0.000) and population-stable (CI contains 0.201). The two
large-n originators agree closely (0.207, 0.209) — the Münchhausen contamination
does not drive the number. However, d=1.49 with pooled SD=0.131 means the
distributions overlap substantially: h_start is a population-level separator,
not a sharp individual-level basin boundary. The "same number, two companies"
claim in P3DC is half-tested: the GPT-4o side holds; the Flash side is unverified
at population scale.

## Connection to the arc

The gap is a consequence of the classification structure, not independent evidence
for it (see tautology warning above). The non-tautological claim is that the gap
appears at tokens 1–20 — before a search phase — which is additional content
beyond "reasoning responses have tight attractors." The tail_trace prospective
cleansing result (pool cleared ~8 tokens before classifier boundary) is the
stronger support for this temporal claim.

---

## Files

```
README.md       this file
run.py          compute h_start from corpus, bootstrap gap, Münchhausen probe
results.jsonl   per-record h_start values (written by run.py)
```
