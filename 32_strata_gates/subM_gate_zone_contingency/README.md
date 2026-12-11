# Sub-M — Gate-Zone Contingency Table

**Status:** pre-registered, not yet run  
**Script:** `subM_gate_zone_contingency.py`  
**Runtime:** CPU only (~1–2 min)

---

## Question

The static taxonomy (Sub-I/Sub-J) and the dynamic taxonomy (28K gate harvest) were
built independently:

- **Static:** K-means on Pythia-70M L0 embeddings → strata, switchboard zones Q1–Q4
- **Dynamic:** gate events detected in GPT-4o / Gemini Flash logprob traces → T1/T2 types

They share the same vocabulary of common tokens. The question is whether they are
describing the same underlying structure — or whether two unrelated things happen to
involve the same token list.

**The contingency table tests this directly:** are T1 gates over-represented at Q1
tokens, and T2 gates over-represented at Q3 tokens?

---

## Pre-registered predictions

Registered before any data was looked at for this sub-experiment.

| Cell | Predicted sign | Reasoning |
|---|---|---|
| T2 × Q3 | **positive** | Loaded wildcards (anti-persistent fragments) sit at saddle points between competing strata. When the model commits to a domain after a loaded wildcard, that is a T2 gate (spike + sharp committed run). |
| T1 × Q1 | **positive** | Empty wildcards (punctuation, function morphemes) are domain-neutral. The model can approach a domain boundary at these tokens but is not forced to commit — hence prolonged elevated H = T1 (approach without crossing). |
| T2 × Q1 | **negative** | Empty wildcards do not force a domain choice. T2 (committed crossing) is less likely here than at Q3. |
| T1 × Q3 | **negative** | Anti-persistent fragments demand a domain resolution: either the model commits (T2) or it skips past. Prolonged dwell without commitment (T1) is rare at Q3 tokens. |
| Both × interior | **negative** | Gate tokens are at stratum boundaries, not inside strata. Interior tokens (deep in a single semantic domain) should appear less often at gate peaks. |

**Falsification condition:** if T2 × Q3 Pearson residual ≤ 0, the static and dynamic
taxonomies are disconnected and the Joker Hypothesis loses its dynamic support.

---

## Data architecture

**Problem:** existing gate TSVs (`spike_shapes.tsv`, `approach.tsv`) store gate positions
but not token strings and have no completion index for mapping gate positions back to
completions.

**Solution:** re-derive gate events directly from `classify_compare_log.jsonl`, recording
token strings in the same pass. 74 completions × gpt-4o model. The flash log (10
additional completions) is also processed.

**Tokenizer mismatch:** GPT-4o uses cl100k_base (~100K vocab); Pythia uses GPT-NeoX BPE
(50K vocab). Common tokens (`,`, `.`, `' the'`, digits, function words) match by string;
rare and domain-specific tokens do not. Coverage (% of gate-event tokens found in Pythia
vocab) is reported as a metric. The gate-event token list is dominated by common tokens
(Sub-I finding: `','` 3.5%, `' the'` 2.8%) so coverage should be high.

---

## Parameters (pre-registered)

| Parameter | Value | Role |
|---|---|---|
| θ_gate | 0.5 nats | minimum peak height for gate detection |
| θ_prom | 0.3 nats | minimum prominence (suppresses noise shoulders) |
| θ_low | 0.15 nats | post-peak mean H < this → T2 (committed run) |
| θ_high | 0.40 nats | post-peak mean H > this → T1 (approach) |
| post-peak window | [+5, +15] | tokens after peak used to classify T1/T2 |

Sensitivity: θ_low ∈ {0.10, 0.15, 0.20}. If T2 × Q3 sign holds across all three, the
result is robust to the T2 threshold choice.

---

## T1/T2 operational definition

- **T2 (committed crossing):** gate peak followed by extended near-certain run.
  Mean H in [+5, +15] after peak < 0.15 nats. The model decided.
- **T1 (approach without crossing):** gate peak followed by continued uncertainty.
  Mean H in [+5, +15] after peak > 0.40 nats. The model did not commit.
- **Unclassified:** everything between θ_low and θ_high (ambiguous post-peak behavior).

---

## Structural caveat (registered before running)

74 completions is a small corpus. Gate counts will be in the hundreds to low thousands.
The chi-squared test has adequate power only if effect sizes are large — which the static
Sub-J results (81× Q3/Q1 LID ratio) suggest they should be. A null result on this corpus
does not falsify the Joker Hypothesis; it requires a larger corpus before claiming
falsification.

---

## Results

**Status:** Complete (2026-06-10). All predictions tested.

### Summary table (primary, θ_low=0.15)

| | Q1 | Q2 | Q3 | Q4 | middle | interior | not_in_pythia | total |
|---|---|---|---|---|---|---|---|---|
| **T1** | 635 | 47 | 1 | 0 | 821 | 1303 | 269 | 3076 |
| **T2** | 210 | 14 | 0 | 0 | 193 | 340 | 130 | 887 |
| unclass. | 462 | 20 | 1 | 0 | 519 | 877 | 270 | 2149 |

**Pearson residuals (O−E)/√E:**

| | Q1 | Q2 | Q3 | Q4 | middle | interior | not_in_pythia |
|---|---|---|---|---|---|---|---|
| T1 | −0.89 | +0.98 | — | — | +1.78 | +0.98 | **−3.69** |
| T2 | +1.48 | +0.65 | — | — | −1.98 | −1.34 | **+3.34** |

Chi-squared (T1 vs T2): χ²=10.21, p=0.037.

---

### Prediction verdicts

**T2 × Q3: FALSIFIED.** Q3 count = 0 (T2) and 1 (T1) across all 6112 gate events. However:
this is not a test of the Joker Hypothesis — it is a test of whether the same BPE
sub-word fragments appear in GPT-4o completions. They don't.

**Root cause: tokenizer mismatch eliminates Q3.** Pythia Q3 tokens ('icrosoft', 'gorithm',
' researc', etc.) are artifacts of Pythia's 50K-vocab BPE. GPT-4o uses cl100k_base with
~100K tokens and resolves those fragments into different sub-units. Checking the
classify_compare_log corpus (38K GPT-4o tokens): only 'ization' appeared from the Q3 list,
16 times. The Q3 sub-word fragments from Pythia's tokenizer are structurally absent from
GPT-4o's tokenization of the same text. The test cannot detect the Q3 signal
cross-tokenizer.

**T1 × Q1: FALSIFIED in sign** (residual = −0.89, not positive). Q1 tokens (`,`, ` the`,
`' a'`, etc.) appear at gate peaks, but slightly less than the null expectation for T1 and
slightly more for T2. The T2 overrepresentation of Q1 (residual +1.48) is the opposite
of the prediction — but neither is significant.

**Both × interior: MIXED.** T2 × interior = −1.34 (predicted negative: supported). T1 ×
interior = +0.98 (predicted negative: reversed). Not significant individually.

---

### Unexpected finding: T2 concentrates on vocabulary outside Pythia

The dominant and significant signal (|residual| > 3) is in the `not_in_pythia` column:

- **T2 × not_in_pythia = +3.34** (strongly overrepresented)
- **T1 × not_in_pythia = −3.69** (strongly underrepresented)

T2 (committed crossings: H peak followed by near-zero run) concentrate on tokens absent
from Pythia's 50K vocabulary. These are domain-specific terms that GPT-4o's larger
vocabulary represents as single tokens: technical nouns, proper nouns, scientific
terminology. T1 (approach without commitment) concentrates on common tokens present in
both vocabularies.

**Coherent interpretation:** when GPT-4o commits to a domain (T2), the commitment token
is typically a domain-specific term that only exists in a rich vocabulary. When the model
approaches a boundary but doesn't commit (T1), it's hovering at common function-word
positions. This is consistent with the Joker Hypothesis reframed at the GPT-4o vocabulary
level — but the committing token is a specific domain word, not a sub-word fragment.

Sensitivity: T2×not_in_pythia sign holds across all θ_low ∈ {0.10, 0.15, 0.20} with
increasingly significant chi-squared (p = 0.021 / 0.037 / 0.003 as T2 grows).

---

### What the test actually probed

The test was designed to bridge static (Pythia vocab zones) and dynamic (GPT-4o gate events)
taxonomies. It found that these two measurement systems share ~89% of their token vocabulary
by string but that the specific Q3 population is a tokenizer artifact.

**The valid version of this test requires matching tokenizers:**

1. Run gate detection on a model that shares Pythia's tokenizer (GPT-NeoX family)
2. Re-define the zone map on GPT-4o's own vocabulary (K-means on cl100k embeddings)
3. Use a different definition of "loaded wildcard" that doesn't depend on BPE fragment
   structure — e.g., directly measure cross_dist in GPT-4o's embedding space

Option 2 is the natural path forward: Sub-M successor experiment using GPT-2 or any
model where gate events and zone assignments share the same tokenizer and embedding space.
