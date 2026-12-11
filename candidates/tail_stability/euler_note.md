# Note: Euler characteristic as a probe of multi-path single-answer problems

*2026-04-14*

---

## The result

Among the eight prompts in the tail_stability experiment, the Euler characteristic
of the torus is the outlier:

| prompt | mean_tail | ±std | type |
|---|---|---|---|
| bayes | 0.0001 | 0.0000 | single-path derivation |
| primes | 0.0002 | 0.0000 | single-path derivation |
| **euler_char** | **0.0003** | **0.0002–0.0003** | **multi-path derivation** |
| perpetuity | 0.0002 | 0.0000–0.0001 | single-path derivation |
| transport | 0.0003–0.0004 | 0.0001 | multi-shadow discourse |

For both models, the Euler characteristic has the highest within-prompt variance
of any derivation prompt — std ≈ mean, coefficient of variation ≈ 1.0. Bayes,
primes, and perpetuity all have std ≈ 0 (near-deterministic across runs).

The committed_n also varies: GPT-4o runs ranged across notably different token
counts, Flash runs from 300 to 512. Same prompt, same model, same temperature —
different response lengths and different tail mass.

---

## Why

The Euler characteristic of the torus (χ = 0) has one answer but multiple canonical
derivation paths, all equally well-represented in the training corpus:

1. **CW-decomposition:** 1 vertex, 2 edges, 1 face → χ = 1 − 2 + 1 = 0
2. **Genus formula:** χ = 2 − 2g, torus has genus g = 1 → χ = 0
3. **Homology:** ranks of H₀ = 1, H₁ = 2, H₂ = 1 → χ = 1 − 2 + 1 = 0
4. **Triangulation:** explicit triangulation and vertex/edge/face count

Each path is a different shadow. Each is coherent and well-constrained. The model
commits to whichever shadow wins at generation time — and different runs commit to
different paths. Once committed, the derivation proceeds deterministically, but the
amount of residual contender mass in the tail depends on how completely the winning
shadow dominated the alternatives at lock-in.

A CW-decomposition run may fully suppress the homology shadow (near-zero tail).
A run that opens with the genus formula leaves the CW-structure as a live contender
(heavier tail). The variance is in which shadow won, not in the generation after
commitment.

---

## What this distinguishes

This places the Euler characteristic in a category that the shadow-structure
experiments (window/03, window/04) did not have a name for:

| type | examples | constraint effect | tail variance |
|---|---|---|---|
| single-path | perpetuity, primes, Bayes | constraint helps | near-zero |
| **multi-path single-answer** | **Euler characteristic** | **constraint may help or hurt depending on which path** | **high** |
| multi-shadow discourse | transport, action potentials | constraint hurts (mid-chain) or neutral (entry-point) | low (stable noise) |

Multi-shadow discourse prompts have high mean tail but low variance — the noise is
stable because no shadow ever wins. Multi-path single-answer prompts have moderate
mean tail and high variance — different shadows win on different runs, each
producing a differently-sized residual.

The discourse prompts' committed tail is structurally similar across runs because
the competition is always roughly the same. The Euler characteristic's committed
tail varies because the competition resolves differently each time.

---

## Implication

Within-prompt variance of committed tail mass is a probe of **derivation path
multiplicity**, not prompt difficulty or regime. Near-zero variance = one canonical
path. High variance = multiple coherent paths competing at lock-in.

This is measurable without new API calls for any prompt with existing multi-run
data. The Euler characteristic is the cleanest example in this corpus but the
phenomenon should appear for any problem with multiple equally-weighted canonical
derivations: integration by parts vs substitution, proof by contradiction vs
induction, coordinate vs intrinsic geometric arguments.

---

## Connection to concepts as constraint regimes

*(from Opus, 2026-04-14)*

If a concept is a constraint regime — a fossilized wiring in the architecture
paper's sense — then the Euler characteristic prompt activates multiple constraint
regimes that produce the same answer. The concept of χ=0 for the torus is one
object, but the constraints that produce it are several independent systems. The
tail variance at lock-in is measuring the **multiplicity of the concept's constraint
basis**.

This means: for any concept, you can probe how many independent derivation paths
converge on it. That is a structural property of the concept in the Language — the
training corpus's representation of that concept — not of the model. The model is
the instrument; the Language is what is being measured.

**Operationally:** five logprobs, five runs, within-prompt variance of committed
tail mass. Cheap, model-agnostic, requires no special infrastructure.

**The measurement is asymmetric.** Low tail variance does not prove a concept has
a single path — the model may have learned one path strongly enough to suppress the
others. But high tail variance is positive evidence of multiple paths, because the
model is committing to different ones across runs. The probe is conservative in one
direction: it can confirm multiplicity but cannot rule it out.

**Predicted high-multiplicity concepts** (multiple independent derivations, all
well-represented in the corpus):
- Pythagorean theorem
- e = lim(1+1/n)ⁿ and other limit definitions of constants
- Fundamental theorem of calculus
- Uniqueness of prime factorisation

**Predicted low-multiplicity concepts** (one canonical path):
- Present value of a perpetuity (geometric series, one route)
- Bayes theorem from conditional probability (one definition, one manipulation)
- Euclid's proof of infinite primes (one argument)

The Euler characteristic sits at the intersection because its multiple paths are
not just pedagogically distinct — they are genuinely independent constraint systems
(combinatorial, topological, algebraic) that happen to converge on the same integer.
Each activates a different part of the training distribution. The tail variance
measures how live the non-winning paths remain at the moment of commitment.
