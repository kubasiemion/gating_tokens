# Exp 23 — State of Discussion (post surrogate)

*Not a pivot. Records the open methodological argument before RTX escalation.*

---

## What the surrogate established

Both S1 and S2 null against AAFT (z ≈ 0, p ≈ 0.5 across all regime splits).
Pre/post differences around gate tokens are fully explained by H(t)'s linear
autocorrelation structure. The Stage 1b dissociation (committed vs leisure) was
instrument artifact, not phenomenon.

## The Version A / Version B question (unresolved but named)

The framework now faces a choice about what the null licenses.

**Version A:** The conjecture made a specific scalar prediction (H pre/post
asymmetry at gate tokens). The README presented P1 and P2 as direct readouts
of binding in H(t), not as a known-lossy projection. The prediction failed
against a proper null. The scalar form of the synchronization claim is falsified.

**Version B:** Synchronization was always a cross-fiber claim. H(t) is a scalar
projection that necessarily collapses cross-fiber correlation. H(t) was never
the right instrument and the null is uninformative.

**Honest accounting:** Version A. The README framed P1 and P2 as observables
in H(t). Retreating to Version B now is the framework moving to harder-to-falsify
ground after the easy instrument returned null. That's allowed once if named as
exactly what it is: a reformulation, not a vindication. RTX inherits none of the
credit from the scalar attempt.

## Open methodological issues (per Opus review)

**1. AAFT does not kill static nonlinearity.**
AAFT produces Gaussian-linear time-reversible surrogates. A monotone concave
transform of a symmetric linear process (which H(t) almost certainly is) will
sit outside the AAFT band with no synchronization. The current null result is
not threatened by this — you cannot have a false-CONFIRMED from a null — but
any future z > 2 finding must be followed by a rank-normalization check before
it can be claimed as evidence. If asymmetry survives AAFT but dies under
rank-transformed H, it was the entropy functional's nonlinearity, not binding.

**2. S2 lag selection must be re-derived per surrogate.**
If Stage 2 uses per-response dominant FFT frequency to set the ACF lag target,
each AAFT surrogate must re-derive its own dominant frequency and measure ACF
at that lag. Picking the lag from observed H and applying it to surrogates gives
the observed series a fitted parameter the null does not have; S2 z-scores
inflate toward false-CONFIRMED.

**3. Multiple comparison correction required.**
S1 and S2 across three regime splits yields ~6 z-tests with an "or" gate.
Uncorrected false-CONFIRMED rate is not 5%. Stage 2 verdict must apply
Bonferroni-Holm or pre-register S1 and S2 as both needing to survive.

## RTX escalation: conditions and surrogate design

### Pre-registered before seeing RTX data

**What is being tested:** whether pairwise attention head correlations at gate
tokens exceed what independently-autocorrelated heads would produce. This is a
cross-fiber claim — the first test of binding that H(t) cannot make.

**The null:** independent heads, each with its own autocorrelation structure,
no cross-head phase binding. Coincidental overlap of per-head dynamics at gate
tokens is the baseline.

**The correct surrogate:** AAFT applied per head independently.
- For each attention head's activation time series: phase-randomize while
  preserving that head's amplitude spectrum and autocorrelation envelope.
- Do NOT destroy per-head structure — that makes the null too easy to beat.
- Destroy only cross-head phase relationships.

Under this surrogate, confirmation requires: pairwise head correlations at gate
tokens exceed the per-head-AAFT distribution, specifically at gate tokens versus
non-gate tokens within the same response.

**Kill condition — explicit and binding:**
If RTX pairwise head correlations at gate tokens do not exceed the per-head-AAFT
surrogate → second null. Two nulls together (H(t) scalar + cross-head pairwise)
mean the synchronization claim as operationalized in this program is not supported
by available data. No third escalation to a finer instrument. The framework
accounts for both nulls and updates the conjecture.

## What is not resolved

- Whether Version B (H(t) was always the wrong instrument) is a legitimate
  physical argument or a post-hoc retreat. It is physically reasonable; it was
  not the design rationale. Both things are true.
- Whether the RTX machine will be stable enough to run a clean experiment.
- Whether attention head activations in the chess/language models accessible
  on RTX are the right fiber proxies at all — the heads-tracing-fibers
  conjecture is corroborated externally (Chessformer) but not confirmed in
  our own models.
