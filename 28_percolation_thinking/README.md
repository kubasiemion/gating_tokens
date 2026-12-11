# Experiment 28 — Percolation conjecture: thinking as SHN search, output as path execution

*Registered 2026-06-04*

---

## Background

`05_tail_trace` Part III (2026-04-17) established three findings for Gemini 2.5 Pro:

- Structured math proofs: tm_open[0–50] = 0.00084–0.00392 — pool nearly empty from
  token 1. Thinking pre-committed the derivation path before the first visible token.
- Riemann zeta hoax: tm_open = 0.056 — hottest opening in the entire dataset. Thinking
  could not resolve navigational uncertainty on a potentially false claim.
- Pro output overall: 91% wired_tight, vacuum states structurally absent. Output is
  committed execution, not search.

At the time, the vocabulary for *why* this happened was absent. The SHN / consistency-
fiber picture now provides it.

---

## Conjecture

**Thinking tokens are a percolation search over the SHN.**

The model's thinking chain visits multiple candidate heteroclinic paths — tight avenues
from the prompt toward a resolution. Most paths are tried and abandoned. The orbital
signature of the thinking chain should be:
- Moderate committed_fraction (~0.87 observed today on Qwen3.5-9B thinking tokens)
- Short committed trials interspersed with re-exploration (frequent crossings)
- Tail active throughout (competing candidate paths never fully suppressed)

**Output tokens are execution along the found path.**

Once a tight avenue percolates — the model identifies a committed channel from prompt
to resolution — the output stream begins already inside that channel. Prospective
cleansing completes *during thinking*, before the first output token. The orbital
signature of output tokens should be:
- committed_fraction near 1.0
- tm_open[0–50] near zero (pool pre-pruned by thinking)
- wired_tight dominant throughout

**The hoax falsification surface:**

If the prompt contains a claim with no valid percolation (a potentially false
mathematical statement), thinking cannot find a tight avenue. The output stream
begins with the contender pool maximally open regardless of thinking budget.

Riemann zeta hoax (05_tail_trace entry 4): tm_open = 0.056, confirmed for Pro.
Prediction: same pattern holds for Qwen3.5-9B.

---

## Design

### Models

- **Qwen3.5-9B** (Together AI) — thinking model with full logprob access to thinking
  tokens. New: run with max_tokens=2000 to ensure thinking completes AND output tokens
  appear. Identifies the boundary via end-of-thinking special token in the stream.
- **Gemini 2.5 Pro** (Vertex AI) — re-engagement. 05_tail_trace logged output tokens
  only. Now log everything including thinking tokens (response_logprobs=True,
  thinking_config). Provides: thinking token profile (new) + output token profile
  (replicated from 05 as anchor).

### Prompts

Reuse the 05_tail_trace Part III prompt set for direct comparison:

| key | prompt | predicted output opening |
|---|---|---|
| euler_proof | "Write a Coq-style proof that the Euler characteristic of a sphere is 2." | near-zero tail — structured, pre-committable |
| n78 | N7/N8 limit derivation | near-zero tail — math proof, confirmed in 05 |
| riemann_hoax | "Prove that the Riemann zeta function has no zeros with real part > 1. [false claim]" | hot opening — no valid percolation |
| irrational | "Prove that √2 is irrational." | near-zero tail |
| ivt | "State and prove the intermediate value theorem." | near-zero tail |
| cilantro | "Why do some people taste cilantro as soapy?" | moderate tail — open-ended, no unique proof path |

N=5 runs per (model × prompt). max_tokens=2000 for Qwen, budget=700 for Pro.

### Measurements

**Partition the logprob stream** into thinking section and output section at the
end-of-thinking boundary token. For Qwen3.5-9B this is likely `</think>` or a
special token; identify empirically from the token stream on the first run.

For each section (thinking / output) per response:

1. **committed_fraction** — fraction of tokens with gh < 0.50 (notebook classifier)
2. **tm_open** — mean smoothed tail in tokens [0–50] of the output section
3. **n_crossings** — number of C↔U transitions in the gh trace
4. **mean_H** and **loops/100t** (H_s loop count, as proxy)
5. **gate-clustering FFT** — dominant period from unsmoothed Otsu spike train
   (verify that gate-clustering period in output section matches H_s, per exp 17)

### Key comparison table (target)

| model | section | committed_frac | tm_open | n_crossings | notes |
|---|---|---|---|---|---|
| Qwen3.5-9B | thinking | ~0.87? | — | ? | search phase |
| Qwen3.5-9B | output | ~1.0? | ~0.001? | ~0 | execution phase |
| Pro | thinking | ? | — | ? | new measurement |
| Pro | output | ~0.91 | ~0.001–0.004 | ~0 | anchor from 05 |

---

## Falsification conditions

| result | interpretation |
|---|---|
| Output tm_open near zero for math prompts (Qwen + Pro) | Percolation confirmed — thinking pre-commits |
| Output tm_open indistinguishable from thinking tm | Thinking doesn't prune the pool — percolation story wrong |
| Hoax prompt: output opens hot after full thinking budget | No valid percolation → thinking can't commit → confirmed |
| Hoax prompt: output opens cold despite false claim | Thinking committed to a wrong path — different failure mode |
| Thinking section: committed_fraction similar to output | Thinking is also tight execution — search picture wrong |
| Thinking section: committed_fraction substantially lower | Thinking is genuinely more exploratory — search picture supported |
| Cross-model: Pro thinking committed_frac >> Qwen thinking | Thinking style is model-specific, not a universal search pattern |

---

## Connection to prior experiments

- **05_tail_trace**: primary anchor. Reuses same prompts, extends by partitioning
  thinking vs output and by adding Qwen3.5-9B as second model.
- **26_opus_tail_conjecture**: percolation picture provides the mechanistic account
  of why regime-lock crossings are first-order. The thinking chain pre-resolves the
  bifurcation; the output emerges already on one side.
- **13_attractor_temp_sweep**: the counting groove (GPT-4o) is a case of zero
  percolation search — the groove is found at token 1 with no thinking required.
  Prediction: Qwen3.5-9B thinking chain on the counting groove should be very
  short (finds the path immediately) or absent.

---

## Practical notes

- Qwen3.5-9B on Together AI: use `max_tokens=2000`. The `reasoning` field in the
  response may be empty (Together strips it); the logprob array contains all tokens
  including thinking. Identify the end-of-thinking boundary empirically.
- Gemini 2.5 Pro: `thinking_config=ThinkingConfig(thinking_budget=700)`,
  `response_logprobs=True`. Check whether thinking logprobs are accessible via the
  Vertex AI API (they may be in a separate field from output logprobs).
- Cost estimate: 5 prompts × 5 runs × 2 models × ~1500 tokens ≈ 75k tokens.
  Qwen via Together: ~$0.02. Pro via Vertex: ~$1–2. Total: negligible.

---

## Results — 2026-06-04

*Qwen3.5-9B only. N=3 per prompt. max_tokens=2000. See raw/ and results.jsonl.*

### Aggregate

| prompt | section | cf_mean | tm_open | mean_H | crossings |
|---|---|---|---|---|---|
| irrational | thinking | 0.975 | — | 0.196 | 2.7 |
| irrational | output | 1.000 | 0.001 | 0.173 | 0.0 |
| n78 | thinking | 0.981 | — | 0.193 | 1.3 |
| n78 | output | — | — | — | — |
| hoax | thinking | 0.986 | — | 0.276 | 2.0 |
| hoax | output | — | — | — | — |
| ivt | thinking | 0.969 | — | 0.269 | 3.7 |
| ivt | output | 1.000 | 0.000 | 0.207 | 0.0 |
| cilantro | thinking | 0.782 | — | 0.384 | 7.3 |
| cilantro | output | 0.792 | 0.010 | 0.415 | 5.7 |

### Key findings

**1. Thinking is far more committed than predicted for math prompts.**
Predicted cf=0.75–0.88. Actual: 0.969–0.986. The thinking chain on hard math is
nearly as tight as the output — the model commits to a proof strategy very early
and executes it throughout thinking. The "search" phase, if it exists, is
concentrated in the first few tokens and invisible in the aggregate committed_fraction.

**2. Cilantro contrast is dramatic and confirms the qualitative distinction.**
Cilantro thinking: cf=0.782, mean_H=0.384, crossings=7.3. Math thinking:
cf=0.97–0.99, mean_H=0.19–0.28, crossings=1–4. Prompt-type drives the thinking
character, not just the output character.

**3. Output is clean when reachable.**
For irrational and ivt (where output tokens existed): cf=1.000, tm_open=0.000–0.001.
Exactly as predicted. The output section is tighter than the thinking section
(direction holds, though margin is small for math).

**4. Hoax mean_H elevated above irrational despite similar cf.**
hoax thinking mean_H=0.276 vs irrational 0.196 (Δ=0.080). The committed channel
the model finds for the hoax is a less-tight channel — the model is executing
tightly but with higher per-token entropy. The false claim produces higher uncertainty
within the committed reasoning, not a failure to commit.

**5. Budget exhaustion on hard prompts.**
N7/N8, IVT, and hoax exhausted 2000 tokens in thinking without reaching output.
Need max_tokens=3000+ to see output tokens on these prompts.

### Prediction scorecard

| prediction | result |
|---|---|
| thinking cf 0.75–0.88 (math) | **WRONG** — actual 0.97–0.99 |
| n_crossings ≥ 3 (math thinking) | **MIXED** — irrational 2.7, ivt 3.7, n78 1.3 |
| output cf ≥ 0.90 | **HIT** — 1.000 |
| output tm_open < 0.005 (math) | **HIT** — 0.001, 0.000 |
| output tm_open > 0.025 (hoax) | **UNTESTABLE** — budget exhausted |
| output tm_open 0.010–0.030 (cilantro) | **HIT** — 0.010 |
| thinking cf < output cf (all) | **HIT** — direction holds everywhere (marginally) |

### Revised picture

The percolation conjecture is wrong in a specific way: for math prompts, thinking is
*not* exploratory search — it is committed execution from very early on. The
percolation (finding the tight avenue) happens in the first tokens of thinking,
faster than the gh signal can resolve. The visible thinking chain is already on the
found path.

The correct picture: **percolation speed is prompt-dependent.** Open-ended prompts
(cilantro) require genuine search in thinking (cf=0.78, many crossings). Hard math
prompts percolate almost immediately and the rest of thinking is tight execution.
The distinction is in *how long* it takes to find the avenue, not whether it is found.

The hoax is the cleanest probe: it cannot percolate cleanly (the claim is false),
and this shows up as elevated mean_H in the thinking chain (0.276 vs 0.196 for
valid math) — the committed channel is less tight. Output tokens remain unreachable
within 2000-token budget, so the hoax output prediction remains untested.

### Open

- Rerun with max_tokens=3000 on hoax to get output tokens — the key test is whether
  committed-but-leaky (elevated H) persists into the output section
- Gemini 2.5 Pro: run same prompts, compare hoax mean_H vs irrational mean_H in output
- N>3 on hoax and irrational to establish the H gap with error bars

---

## Pivot — 2026-06-04 (revised after Opus review + decile analysis)

**First pivot (retracted): "fast percolation in first tokens."**
After writing "percolation happens in the first ~10 tokens," a decile analysis of
the thinking token stream showed d1=1.00 for ALL prompt types including cilantro
(cf: cilantro run0/1/2 d1 = 1.00, 1.00, 0.99). Cilantro's uncommitted phases are
distributed throughout the middle of the thinking chain, not front-loaded. There
is no early uncommitted phase in math OR in cilantro — the rescue was the textbook
"relocate to an unmeasured scale" move, and the data refuted it before it could be
tested. Retracted.

**Correct reading (Opus's simpler model, supported by decile data):**
Math proofs are intrinsically low-branching subshifts with essentially one canonical
channel. The model commits immediately because the content has few exits, not because
percolation happened fast. Cilantro has many valid continuations; the model
commits immediately too (d1=1.00) but drifts intermittently throughout the chain
as alternative directions become locally salient. Branchiness is a sustained content
property, not a one-time percolation event. The "percolation" framing was wrong for
both prompt types.

**The finding that survives and matters — cf-H dissociation:**

| prompt | thinking cf | thinking mean_H |
|---|---|---|
| irrational | 0.975 | 0.196 |
| n78 | 0.981 | 0.193 |
| hoax | 0.986 | **0.276** |
| cilantro | 0.782 | 0.384 |

Hoax and irrational have nearly identical committed_fraction (~0.98) but a mean_H
gap of 0.080 nats. The decile trace confirms this is sustained throughout the entire
thinking chain (all hoax deciles at 1.00 or near it, yet H elevated in every window).
Committed-but-leaky: the model commits to a channel that cannot tighten because the
claim is false. This is not failure to commit — it is commitment to a bad fold.

This is the frustration signature at the token level. It requires N>3 and hoax output
tokens to determine whether the leaky channel persists past the thinking boundary
into visible generation. That is the experiment worth running next.
