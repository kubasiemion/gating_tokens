# carrier_freq/n78_orbit — Deep commitment geometry across languages

*Started 2026-04-17 · classifier/experiments/carrier_freq/n78_orbit/*

---

## Motivation

The N7/N8 limit derivation prompt produces qualitatively different wired_tight
than the crosslingual corpus:

| | loops/100t | gh_mean | speed |
|---|---|---|---|
| N7/N8 "Show that..." (original corpus, EN) | 2.61–2.80 | 0.100–0.129 | 0.077–0.099 |
| Crosslingual wired_tight (EN) | ~2.80 | 0.224 | 0.136 |

The N7/N8 responses in the original corpus are 100% wired_tight with the pole
at H~0.10 — roughly half the entropy of typical wired_tight sections, orbital
speed roughly half the normal value. Sub-sentence verification signals are
dense: each derivation step closes a constraint independently of grammatical
sentence structure, so the Matcher never needs to wait for a period.

The crosslingual experiments showed that in **normal wired_tight**, speed is
invariant across EN/FR/DE/JA/ZH (p=0.256). This experiment probes a
structurally different question: does the *depth* of mathematical commitment
vary with language — and specifically, does inflectional syntax density modulate
orbit tightness?

Polish was added as a deliberate stress test: heavy case inflection (7 cases,
full agreement morphology) means every noun and verb carries explicit syntactic
role markers. Sub-sentence verification is denser than in any of the other five
languages. The prediction from the syntactic origin conjecture: Polish should
orbit tighter than EN/FR/DE, and tighter still than JA/ZH.

---

## Prompt

Polish formulation (by the author, not machine-translated):

> *Wykaż, że istnieje limit N7/N8 przy M dążącym do nieskończoności, gdzie NX
> to liczność zbioru {x: x=2^k, x < M, pierwsza cyfra rozwinięcia dziesiętnego
> x to X}*

EN source derived from Polish formulation:

> *Show that there is a limit of N7/N8 as M goes to infinity, where NX is the
> cardinality of {x: x=2^k, x < M, the first digit of the decimal expansion of
> x is X}*

FR/DE/JA/ZH translated from this EN source via GPT-4o (T=0.3, mathematical
register). All six languages use the same mathematical content.

---

## Falsification conditions

| outcome | interpretation |
|---------|----------------|
| Speed invariant across all languages | Mathematical commitment depth is universal; syntax doesn't matter |
| PL tighter than EN/FR/DE | Inflectional density produces sub-sentence verification → tighter orbits |
| JA/ZH looser than EN/FR/DE | Tokenization or syntax limits commitment depth |
| loops/100t deviates from ~2.7 | Mathematical syntax compresses or shifts the carrier period |
| wt_frac < 100% | The prompt fails to hold commitment in some languages |

---

## Mathematical syntax as a stress test for the syntactic origin conjecture

The `sentence_phase` experiment showed that carrier-sentence phase locking is
weakest in wired_tight — consistent with the conjecture that in committed
reasoning, sub-sentence verification signals decouple the carrier from sentence
boundaries. The Matcher doesn't wait for the period.

Mathematical notation takes this further. Each `=`, `≤`, quantifier, and
logical connective is a verification unit at a finer grain than any sentence.
The derivation produces dozens of sub-sentence verification events before a
period arrives.

**If the carrier period is syntactically determined:** T_c might compress in
mathematical text relative to natural language wired_tight, because the
verification grain is finer. If ~33 tokens is the Matcher's minimum evaluation
window regardless, T_c should hold and only orbit amplitude should change.

**If inflectional morphology adds sub-sentence verification:** Polish case
endings are per-token syntactic commitments — each inflected form closes a
grammatical constraint immediately. This predicts tighter orbits in Polish
even on the same mathematical content, because the *prose* around the
notation is itself more densely verifiable.

---

## Results

*GPT-4o · 30 responses × 6 languages · 180 records*

### wired_tight fraction and mean entropy

| lang | wt_frac | mean_H | n_tokens |
|---|---|---|---|
| en | 0.756 | 0.226 | 495 |
| pl | 0.673 | 0.210 | 499 |
| zh | 0.615 | 0.230 | 494 |
| fr | 0.624 | 0.224 | 500 |
| de | 0.587 | 0.228 | 496 |
| ja | 0.559 | 0.265 | 487 |

Note: the deep commitment seen in the original EN corpus responses
(gh_mean ~0.10, speed ~0.08) was not reproduced at max_tokens=500. Responses
are truncated mid-derivation; full depth requires longer generation. The
results here reflect the warm-up phase of the derivation, not its resolution.

### Orbital speed

| lang | speed | WT_baseline | EN vs lang (MW p) |
|---|---|---|---|
| **pl** | **0.118** | — | **0.0002** |
| de | 0.134 | 0.125 | 0.473 |
| en | 0.136 | 0.136 | — |
| fr | 0.138 | 0.126 | 0.695 |
| ja | 0.144 | 0.133 | 0.106 |
| zh | 0.147 | 0.141 | **0.004** |

KW p = 0.0000

**Polish is significantly tighter than all other languages** (p=0.0002 vs EN).
EN/FR/DE are indistinguishable (p=0.47–0.70). ZH is significantly looser than
EN (p=0.004).

### Pole location (gh_mean)

| lang | gh_mean | WT_baseline |
|---|---|---|
| pl | **0.210** | — |
| fr | 0.224 | 0.219 |
| en | 0.226 | 0.224 |
| zh | 0.230 | 0.220 |
| de | 0.228 | 0.219 |
| ja | **0.265** | 0.244 |

KW p = 0.0001. Polish pole is deepest (most committed); JA pole is shallowest.

### loops/100t

| lang | loops/100t | WT_baseline |
|---|---|---|
| zh | 2.619 | 2.770 |
| en | 2.754 | 2.800 |
| de | 2.782 | 2.700 |
| pl | 2.785 | — |
| fr | 2.860 | 2.940 |
| ja | 3.001 | 2.890 |

KW p = 0.0007. Range 2.62–3.00 — wider than in prior crosslingual experiments
but still within the normal wired_tight band. No clean carrier compression
from mathematical syntax. The clock holds; the orbit size varies.

---

## Interpretation

**The carrier does not compress for mathematical syntax.** loops/100t stays
in the 2.6–3.0 range — the same as normal wired_tight in the crosslingual
corpus. Mathematical sub-sentence verification does not shift the clock rate.
The ~33-token period is the Matcher's minimum evaluation window, not a
function of how many verification signals arrive within it.

**Polish is the tightest.** Speed=0.118, significantly below EN/FR/DE
(p=0.0002). Heavy inflectional morphology produces sub-sentence verification
on every token: each case ending, each agreement morpheme closes a syntactic
constraint without waiting for the sentence boundary. The prediction from
the syntactic origin conjecture holds: denser per-token syntax → tighter orbits.

**EN/FR/DE are indistinguishable.** All three are SVO, low-to-moderate
inflection, Latin script. They cluster at speed ~0.134–0.138.

**ZH is the loosest among Latin/Latin-adjacent languages** (speed=0.147,
p=0.004 vs EN). Chinese is an isolating language — no inflection, minimal
morphological agreement, syntactic roles carried by word order and particles
rather than morphology. Each token carries less syntactic constraint than in
inflected languages. The Matcher has fewer per-token verification signals;
the orbit is wider.

**JA sits between ZH and EN/FR/DE** in speed (0.144, p=0.11 vs EN) but has
the highest gh_mean (0.265) — the pole is shallowest. The commitment is real
but the attractor is higher in entropy than in any other language. SOV
clause-final resolution may be contributing: syntactic commitment is deferred
to the end of the clause even in mathematical Japanese prose.

**The syntactic density gradient:**

> PL (inflected, dense) → EN/FR/DE (moderately inflected/analytic) →
> JA (SOV, clause-final) → ZH (isolating, order-dependent)

This gradient tracks orbital tightness monotonically. The sentence is the
verification unit in natural language, but morphology provides additional
sub-sentence verification events that tighten the orbit independently of the
carrier period.

**Note on depth.** The original EN corpus responses (max_tokens not limited,
longer derivations) showed gh_mean ~0.10 and speed ~0.08 — roughly half the
values seen here. The 500-token truncation cuts the responses before the
derivation reaches its committed core. The gradient shown here is real but
measured in the warm-up phase; the full depth gradient across languages
remains to be measured with longer generation.

---

## Files

```
README.md              this file
harvest_n78.py         harvest EN directly; translate FR/DE/JA/ZH via GPT-4o;
                       PL hardcoded from author's formulation
run.py                 compute speed + carrier per response, compare across languages
responses_n78.jsonl    harvested responses (180 records, 6 languages)
results_n78.jsonl      per-response metrics
```
