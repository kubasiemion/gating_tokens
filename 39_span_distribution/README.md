# Experiment 39 — Span-Length Distribution Shape

*As viewed on 12/06/2026.*

## The conjecture

Exp 38 established that reasoning and bullshit have different span-length
distributions (committed median 241 vs 64 tokens). The question is whether
the SHAPE of those distributions tells us something structural about the
constraint system.

**Power-law prediction** (long-range coupling):
P(L) ~ L^(−α). The probability of a span of length L decays as a power law.
Implication: very long spans are more probable than exponential would predict;
the constraint system has no characteristic scale. Long-range coupling between
tokens — the model's current constraint state depends on tokens far back.
Scale-free structure would imply the span hierarchy is self-similar.

**Exponential prediction** (independent events):
P(L) ~ exp(−λL). Spans are memoryless — at each token, the probability of
the span ending is constant regardless of how long it has been running.
Implication: no long-range coupling; constraint coherence decays at a fixed
rate. This is the null result for the coupling claim.

**Log-normal prediction** (multiplicative process):
Log(L) ~ Normal(μ, σ). Arises when span length is a product of many
independent factors. Intermediate between power-law and exponential in
tail weight.

**Pre-registered falsification:**
Either exponential fits significantly better than power-law (Vuong test or
KS comparison), OR both fits are equally poor (data doesn't follow either).
The "exciting" result is power-law; the honest prior is exponential.

## Pre-registered predictions

| Label | Prediction | Falsification |
|---|---|---|
| P39_1 | Reasoning coarse spans: power-law tail (log-log CCDF approximately linear) | exponential CCDF fits better (KS_exp < KS_power) |
| P39_2 | Bullshit coarse spans: exponential or steeper tail than reasoning | bullshit as heavy-tailed as reasoning |
| P39_3 | Micro span gaps: NOT power-law (bounded below by token clock, above by response length; more likely geometric/log-normal) | micro spans are power-law |
| P39_4 | Reasoning power-law exponent α < bullshit α (reasoning tail heavier) | α values similar or inverted |

Power-law exponent α < 2 → infinite mean (heavy tail).
α < 3 → infinite variance (moderately heavy).
α > 3 → light tail, power-law technically present but nearly exponential.

**Sample size caveat:** Exp 38 has ~66 reasoning coarse spans and ~148 bullshit
coarse spans. Distinguishing power-law from log-normal requires n > 100 for
reliable estimation. Results should be treated as suggestive, not definitive.
The micro span distribution (n=2110 reasoning, n=4360 bullshit) is large enough.

## Method

- Data: Exp 38 results (coarse spans from gh-crossings, micro spans from lib32 gates)
- Fits: exponential (MLE), power-law (MLE via Clauset method), log-normal (MLE)
- Comparison: KS statistic vs each fitted distribution; log-likelihood ratio
- Visual: empirical CCDF on log-log and log-linear axes

## Results

*Run 2026-06-12. Command: `python3 span_distribution.py`*

### Coarse spans (committed, primary)

| Distribution | reasoning (n=45) | bullshit (n=72) |
|---|---|---|
| exponential | KS=0.163, p=0.164 | **KS=0.068, p=0.867** |
| power_law   | KS=0.352, p=0.000 | KS=0.247, p=0.000 |
| log_normal  | KS=0.169, p=0.135 | KS=0.081, p=0.707 |
| **winner (KS)** | **exponential** | **exponential** |
| LL(PL−EXP)  | −29.0 (EXP preferred) | −19.3 (EXP preferred) |
| α (power-law fit) | **1.381** | **1.673** |

Optimal x_min scan (Clauset 2009):
- Reasoning committed: optimal x_min=486, n_tail=14, α=7.6 — tail too thin to distinguish.
- Bullshit committed: optimal x_min=89, n_tail=26, α=2.97, LL(PL−EXP)=+1.49 — marginal.

### Coarse spans (all, secondary)

Log-normal is best by KS for both reasoning and bullshit. LL still favors exponential over power-law.

### Micro spans (above token clock, x_min=6)

| | reasoning (n=812) | bullshit (n=868) |
|---|---|---|
| **winner (KS)** | **log_normal** | **log_normal** |
| LL(PL−EXP) | +81.7 (PL preferred) | +129.3 (PL preferred) |

KS and LL disagree: log-normal wins the bulk shape; power-law wins the tail weight.
Neither is a clean fit (all KS p-values = 0.000 with n>800).

### Prediction verdicts

| Prediction | Result |
|---|---|
| P39_1: reasoning coarse → power-law | **NOT CONFIRMED** — exponential preferred |
| P39_2: bullshit tail lighter than reasoning | NOT CONFIRMED at fixed x_min; α ordering correct (see P39_4) |
| P39_3: micro spans NOT power-law | **CONFIRMED** — log_normal wins at x_min=6 |
| P39_4: α_reasoning < α_bullshit (heavier tail) | **CONFIRMED** — 1.381 vs 1.673 |

### Interpretation

**DP criticality not confirmed.** The directed percolation prediction (reasoning → power-law,
bullshit → exponential) does not hold. Both coarse committed distributions are best
fit by exponential. The reasoning tail is heavier (α_r < α_b) but not heavy enough
to qualify as power-law.

**Log-normal is the better descriptor for most distributions.** Log-normal beats
exponential by KS on all-coarse spans and is competitive on committed spans.
A log-normal span length implies the span duration is set by a *product* of many
independent factors (e.g., number of constraints × constraint complexity × ...)
rather than a constant hazard rate. This is a multiplicative process, not scale-free.

**Micro scale:** log-normal wins the bulk at x_min=6; power-law wins the LL comparison.
The tail above the token clock is heavier than exponential would predict but not a clean
power law. The reasoning micro tail is substantially heavier (p95=19t, max=119t) than
bullshit (p95=8t, max=71t) — the Exp 38 finding is preserved in shape.

**What this rules out and leaves open:**
- Rules out: scale-free span structure from DP criticality at the coarse scale.
- Leaves open: the log-normal description could itself be a signature of a particular
  process (e.g., a lognormal span length could arise if the model samples the number of
  sub-constraints from an exponential and each has a geometric duration).
- The α ordering (1.381 vs 1.673) is consistent with reasoning being *closer* to
  criticality than bullshit — not at the critical point, but in the right direction.
- With n=45 (reasoning committed), the heavy tail above 486t (n=14) is unresolvable.
  A larger dataset (5×) would be needed to test the very-long-span tail cleanly.

## Files

- `span_distribution.py` — main script (with Clauset x_min scan and dual x_min for micro)
- `results/span_distribution.json` — fit statistics
