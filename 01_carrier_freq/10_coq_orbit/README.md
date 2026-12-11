# carrier_freq/coq_orbit — Orbital geometry in formal proof syntax (Coq)

*Started 2026-04-17 · classifier/experiments/carrier_freq/coq_orbit/*

---

## Motivation

The n78_orbit experiment established a syntactic density gradient across six
languages:

| lang | speed | syntax type |
|---|---|---|
| pl | 0.118 | heavy inflection — per-token morphological verification |
| en/fr/de | 0.134–0.138 | moderate — sentence-level verification dominant |
| ja | 0.144 | SOV clause-final deferral |
| zh | 0.147 | isolating — order-dependent, minimal morphology |

The gradient tracks per-token syntactic verification density. The tighter the
orbit, the more constraint is closed per token before the sentence ends.

**Coq is the logical extreme.** In Coq, the syntactic system *is* the
constraint system. There is no separation between the proof substrate and the
formal language. Every term is typed, every step is mechanically verified,
every token closes a constraint immediately. The prose around the notation
in Polish is dense but still natural language; in Coq there is no prose —
the notation is the content.

The user's formulation: *syntactic density allows for smoother embedding of
other syntactic systems' constraints.* In Polish, the inflectional scaffold
accommodates mathematical constraint without friction. In Coq, the two
systems are identical — the syntax is the math. This should produce the
tightest possible orbits.

---

## Predictions

**speed:** below Polish (0.118). If the syntactic density gradient extends to
formal systems, Coq should be the tightest point on the axis. If the gradient
saturates below Coq's density (i.e., the mechanism has a ceiling somewhere
between Polish morphology and full type theory), Coq will match Polish.

**gh_mean:** below Polish (0.210). The committed attractor should sit at lower
H in Coq because every token is constrained — there is no uncommitted region
within a well-formed proof term.

**loops/100t:** should remain ~2.7. If the carrier does not compress for
mathematical natural language (confirmed in n78_orbit), it should not
compress for Coq either. The evaluation window is fixed; the orbit size
varies.

**wt_frac:** expected near 1.0. A model generating Coq should be almost
entirely in wired_tight. The rare departures may occur at proof-structure
decision points (which tactic to apply next).

**Falsification:** if Coq speed ≈ Polish, the gradient saturates at heavy
inflection and formal syntax adds nothing further — the ceiling is
morphological, not logical. If Coq speed > Polish (looser), the model is
not actually operating in a verified constraint mode when generating Coq —
it is pattern-matching surface syntax without the constraint depth, which
would be its own finding.

---

## Design

**Prompt:** ask GPT-4o to write a Coq proof of the N7/N8 limit. This keeps
the mathematical content identical to n78_orbit while replacing the natural
language substrate with formal proof syntax.

Candidate prompt:

> *Write a Coq proof that the limit of N7/N8 exists as M goes to infinity,
> where NX is the cardinality of {x : x = 2^k, x < M, the first digit of
> the decimal expansion of x is X}. Use standard Coq tactics. Provide the
> full proof script.*

**Variants to consider:**
- Pure Coq proof script (no prose)
- Coq with comments (mixed formal + natural language)
- Lean4 as a control (different formal syntax, same mathematical content)

**N:** 30 responses at T=0.7, max_tokens=500, top_logprobs=5.

**Baseline comparisons:**
- n78_orbit PL: speed=0.118, gh_mean=0.210
- n78_orbit EN: speed=0.136, gh_mean=0.226
- Original EN N7/N8 deep responses: speed=0.077–0.099, gh_mean=0.100–0.129

**Analysis:** same pipeline as n78_orbit. Full-response metrics (speed,
gh_mean, loops/100t, wt_frac). Compare directly to n78_orbit language table.

---

## The embedding conjecture (working note)

The user's framing: syntactic density allows for smoother embedding of other
syntactic systems' constraints. A highly inflected language has a syntax
expansive enough to carry the constraints of another system (formal
mathematics) without friction. The two constraint graphs can be superimposed
because the natural language graph is dense enough to accommodate the formal
one as a subgraph.

An analytic language has a sparse syntactic graph — when mathematical
constraints are embedded, they cannot attach to existing verification nodes
and must create their own, producing slack in the combined system. The orbit
widens because the Matcher has fewer anchoring points.

In Coq, the natural language graph is replaced entirely by the formal graph.
There are no natural language nodes — only type-theoretic ones. The embedding
is perfect by construction. If the orbital tightness gradient is real, Coq
is not just the tightest point on the current axis — it is on a different
axis entirely (formal vs. natural).

This predicts a discontinuity: Coq should be tighter than Polish by more than
the Polish–English gap, because the mechanism changes qualitatively, not
just quantitatively.

---

## Result

*GPT-4o · 30 responses*

| | speed | gh_mean | wt_frac | loops/100t |
|---|---|---|---|---|
| coq | **0.174** | 0.454 | 0.197 | 2.93 |
| pl (n78) | 0.118 | 0.210 | 0.673 | 2.79 |
| en (n78) | 0.136 | 0.226 | 0.756 | 2.75 |
| zh (n78) | 0.147 | 0.230 | 0.615 | 2.62 |

Coq is the loosest point — speed=0.174, significantly above all six natural
languages (MW p=0.000 vs all). wt_frac=0.197: only 20% of tokens in
wired_tight. gh_mean=0.454: shallow_vacuum territory.

**The prediction was falsified by the README's own falsification condition:**
*"If Coq speed > Polish (looser), the model is not actually operating in a
verified constraint mode when generating Coq — it is pattern-matching surface
syntax without the constraint depth."*

Coq has no groove. The model mimics the surface appearance of formal proof
syntax without the type-theoretic constraints being active. There is no
internalized type-checker, so the formal tokens produce no verification events
for the Matcher. Architectural capacity (Coq syntax knowledge from training
data) without trained constraint representation — the ghost result from the
companion paper, in natural language data.

**The revised principle:** syntactic density produces tight orbits only when
the model has deeply internalized the constraint system behind the syntax.
Polish morphology tightens orbits because case agreement is fully internalized
from massive training exposure. Coq type theory is not internalized — the
syntax is present, the verification is absent. No groove, no commitment.

---

## Files

```
README.md          this file
harvest_coq.py     harvest GPT-4o Coq proof responses
run.py             compute speed + carrier, compare to n78_orbit language table
responses_coq.jsonl
results_coq.jsonl
```
