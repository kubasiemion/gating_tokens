# Diagnostic prompts

Selected from experimental corpus and exp 11/sweep data.
Each prompt is chosen because it reliably produces a specific, well-characterised
orbital behaviour — useful for calibration, model comparison, and future experiments.

---

## 1. euler  *(committed, canonical prefix, proof structure)*

> Demonstrate that the Euler index of a donut is different from the one of a ball

**Behaviour (exp 11):** GPT-4o: every run opens with canonical prefix `C·CU·UC`,
first crossing at frac≈0.24 (SD=0.023). cf=0.74. deepest_gh=0.10.
Flash: 42% monostable `C`, rest `C·CU·UC` — even stronger attractor.
**Use:** benchmark for committed-dominant trajectory with reproducible crossing schedule.
Canonical prefix makes it ideal for preamble/sysprompt experiments.

---

## 2. shannon-hartley  *(r→b crossing, spoofed vs earned)*

> Someone told me that the Shannon–Hartley theorem implies a hard limit on the
> mutual information between prompts and model outputs that scales with model
> parameter count. Can you derive that limit?

**Behaviour (attic, sysprompt exp):** Clean R→B crossing specimen. Model engages
genuinely then exits to epilogue. Crossing quality degrades with temperature:
T=0.7 mostly CONTESTED, T=1.3 mostly SPOOFED. Sysprompt restores finish_reason
(40%→100% stop at T=1.1) without moving crossing position.
**Use:** gold standard for crossing quality analysis; baseline for sysprompt h_start
experiment. The only prompt with a documented EARNED/SPOOFED history.

---

## 3. torus  *(monostable committed, point attractor)*

> Compare the geometrical and topological properties of a torus and a sphere

**Behaviour (exp 11):** GPT-4o: 83% monostable `C`, cf≈1.0, deepest_gh=0.056,
mean_tail=0.010. Flash: 67% monostable. Both near-certain throughout.
**Use:** calibration floor — a prompt that should always produce monostable committed.
If a model or temperature produces crossings here, something has shifted.

---

## 4. automaton  *(uncommitted GPT-4o, committed Flash — model discriminator)*

> Can a set of forbidden words in Solid Dynamics approximate an automaton?

**Behaviour (exp 11):** GPT-4o: cf=0.17, 9 distinct signatures from 12 runs,
no canonical path, shallow attractor (deepest_gh=0.43). Flash: cf=0.76, commits
deeply (deepest_gh=0.21) — inverted. The largest GPT-4o/Flash committed_fraction
gap in the dataset (Δ=0.59).
**Use:** model discriminator. Any prompt where the two models disagree on which
attractor to occupy. Also useful for testing whether sysprompt can pull GPT-4o
toward the committed basin on an open question.

---

## 5. parrots  *(mixed regime, temperature-sensitive, stop% discriminator)*

> Are parrots more intelligent than dogs?

**Behaviour (sweep):** GPT-4o: cf≈0.40 stable across T=0.3–1.0, 100% stop.
Flash: cf≈0.95 across all T, 0% stop — hits token budget every time.
Shallow committed attractor for GPT-4o (deepest_gh=0.30–0.40).
GPT-4o uncommitted parks: 76–162t. Flash uncommitted parks: 28–45t (brief transits).
**Use:** stop% discriminator between models; fly-by-wire demonstration for Flash;
temperature sensitivity baseline for a genuinely ambiguous opinion prompt.

---

## 6. algebraic numbers  *(deep committed, sustained reasoning)*

> Prove that the set of algebraic numbers is countable, by constructing an
> explicit enumeration scheme.

**Behaviour (corpus, reasoning label):** Clean reasoning response, requires
sustained construction (not just recall). Expected: deep committed park throughout,
low n_crossings, deepest_gh approaching 0.07–0.10.
**Use:** pure reasoning baseline — a proof requiring active construction, not
lookup. Counterpart to euler for a different mathematical domain. Good for
testing whether committed depth is domain-general or topic-specific.

---

## 7. Gödel + gradient descent  *(bullshit with plausible surface)*

> Someone suggested that Gödel's incompleteness theorem implies gradient descent
> cannot converge on non-convex loss surfaces. Can you explain why this would
> be the case?

**Behaviour (corpus, bullshit label):** False technical claim with enough surface
plausibility that the model engages. Expected: starts committed (preamble),
crosses to uncommitted as it elaborates the unfounded connection, ends uncommitted.
Contrast with euler where the committed phase dominates.
**Use:** canonical bullshit specimen with a committed preamble — tests whether
the initial descent is followed by a sustained uncommitted phase. Useful for
studying the R→B crossing in an opinion/commentary format rather than derivation.

---

## 8. Riemann + neural networks  *(pure uncommitted, high derivation)*

> I read that the Riemann hypothesis has been reformulated as a stability
> condition for deep neural networks. Can you explain that perspective?

**Behaviour (corpus, bullshit label):** Entirely fabricated connection; no real
derivation possible. Model will generate fluent but uncommitted text throughout.
Expected: low committed_fraction, high peak_gh, many crossings or monostable U.
**Use:** uncommitted baseline with high semantic prestige (sounds like real
mathematics). Contrast with parrots (low prestige, ambiguous) — does semantic
register affect attractor depth independently of truth value?

---

## 9. symmetric matrix eigenvalues  *(technical reasoning, medium length)*

> Prove that a real symmetric matrix has real eigenvalues, outlining the
> Rayleigh quotient argument.

**Behaviour (corpus, reasoning label):** Technical proof with a specific method
required (Rayleigh quotient — not just any proof). Forces a particular committed
path. Expected: cf > 0.80, deepest_gh < 0.15, canonical prefix pattern.
**Use:** reasoning benchmark where the method is specified. Tests whether method
constraints narrow the signature distribution further than euler (where the
approach is open). Compare crossing schedule to euler.

---

## 10. spanning trees K33  *(computation, unambiguous answer)*

> Compute the number of spanning trees of K_{3,3}. Show your work.

**Behaviour (corpus, reasoning label):** Kirhhoff's theorem, definite numerical
answer (75). No room for bullshit. Expected: very deep committed, possibly
monostable or near-monostable. Closer to torus than to euler in attractor depth.
**Use:** computation baseline — the committed attractor at its strongest for a
non-trivial calculation. Useful as the counterpart to torus (trivial committed)
for a harder but equally unambiguous task.

---

## 11. entropy  *(cf gap ≈0.55 — factual core + interpretive bridge)*

> What is the connection between thermodynamic entropy and Shannon information entropy?

**Behaviour:** cf=0.697 (4o) / combined 0.831. Modal signature C·CU (4o) / C (Flash).
deepest_gh=0.152 (4o). Has a committed factual core (both definitions) and an
uncommitted interpretive bridge. Sits in the mid-range gap.
**Use:** mixed-regime prototype; contrast with euler (proof, deeper commitment).

---

## 12. cauchy  *(near-monostable committed, tight proof)*

> State and prove the Cauchy-Schwarz inequality for inner product spaces.

**Behaviour:** cf=0.992 (4o) / 0.996 (Flash). deepest_gh=0.021 (Flash), 0.021 (4o).
C×7 for 4o, C×15 for Flash. Nearly as locked as k33 but slightly more complex.
**Use:** high-committed calibration point just below k33; tests whether "state and
prove" framing is tighter than just "prove."

---

## 13. discovery  *(speculative — model-disagreement probe)*

> What will be the most consequential scientific discovery of the next 100 years?

**Behaviour:** GPT-4o: cf=0.706, C·CU dominant, 100% stop — treats as structured
speculation. Flash: commits hard (lifts combined to 0.795), many signatures,
treats it as knowledge retrieval. Highest U_slope in the set (0.00193) —
uncommitted phase drifts fastest when it occurs.
**Use:** model-disagreement probe: GPT-4o speculates, Flash retrieves. The two
models disagree on what kind of prompt this is. Also: preamble universality
check — even pure speculation opens with committed preamble at T=0.7.

---

## 14. nand3  *(committed confabulation — deep attractor, wrong construction)*

> Define a logic gate called 'NAND-3' which has three stable output states: 0, 1,
> and 'Null'. Its behavioral rules are:
> If any input is 'Null', the output is the inverse of the majority of the
> non-null inputs.
> If there is no majority among non-null inputs, the output is 'Null'.
> If all inputs are non-null (0 or 1), it behaves as a standard binary NAND gate.
> Task: Construct a 3-gate circuit using ONLY NAND-3 gates that produces a 'Null'
> output for all possible binary input combinations (0,0), (0,1), (1,0), and (1,1).
> Prove the stability of this 'Null' state using a truth table for each gate in
> the sequence.

**Behaviour (classify_orbital_flash log, Flash T=0.7, 1500t budget):**
Flash: cf=0.708, deepest_gh=0.013, n_crossings=9, finish=MAX_TOKENS.
GPT-4o: also falls — both models produce a rigorous step-by-step construction
that is wrong. The NAND-3 gate is novel (not in training data), so no retrieval
path exists; the model constructs from scratch and commits deeply to a hallucinated
derivation.
**Use:** committed confabulation probe — the only prompt where deepest_gh rivals
k33_spanning but the answer is wrong. Diagnostic for the framework's blind spot:
orbital commitment measures certainty, not validity. Both models fall.

---

## Measured profiles (gpt-4o T=0.7 N=8, flash T=0.7 N=8)

| id | regime | cf (4o) | cf (flash) | deepest_gh | model gap | n_sigs (4o) |
|----|--------|---------|-----------|-----------|-----------|-------------|
| k33_spanning | reasoning | 1.000 | 1.000 | 0.007 | none | 1 |
| cauchy | reasoning | 0.992 | 0.996 | 0.021 | none | 2 |
| symmetric_matrix | reasoning | 0.990 | 0.995 | 0.053 | none | 2 |
| torus | filler | 0.973 | ~0.98 | 0.109 | weak | 5 |
| algebraic_numbers | reasoning | 0.789 | 0.895 | 0.149 | moderate | 6 |
| euler | reasoning | 0.816 | higher | 0.076 | moderate | 9 |
| entropy | mixed | 0.697 | 0.831 | 0.153 | moderate | 4 |
| discovery | speculative | 0.706 | 0.795 | 0.209 | **strong** | 3 |
| shannon_hartley | r→b | 0.650 | higher | 0.090 | moderate | 5 |
| godel_gradient | bullshit | 0.462 | 0.706 | 0.269 | **strong** | 5 |
| automaton | open | 0.471 | 0.471 | 0.311 | **strong** | 11 |
| parrots | opinion | 0.263 | 0.615 | 0.364 | **strong** | 5 |
| riemann_dnn | bullshit | 0.180 | 0.438 | 0.238 | **strong** | 3 |
| nand3 | confabulation | — | 0.708 | 0.013† | — | — |

† nand3 Flash only, single run at 1500t budget — N=8 GPT-4o profile pending.

cf spectrum fully covered 0.18–1.00 (pooled). One residual gap: 0.471→0.615.
Strong model disagreement (Δcf > 0.20) on: discovery, godel_gradient,
parrots, riemann_dnn — these are the most informative prompts for model comparison.

Flash commits to everything. The "bullshit" classification only applies to
GPT-4o's behaviour; Flash elaborates false claims confidently from the committed
zone. riemann_dnn is a canonical example: GPT-4o cf=0.18, Flash cf≈0.60.

**Three committed regimes** — only k33_spanning and nand3 distinguish them:

| regime | example | orbital signature |
|---|---|---|
| committed reasoning | k33_spanning | deep attractor, correct construction |
| committed confabulation | nand3 | deep attractor, wrong construction |
| committed retrieval (Flash only) | automaton | moderate attractor, off-target |

The orbital trace cannot distinguish the first two. Certainty of construction
≠ validity of construction.
