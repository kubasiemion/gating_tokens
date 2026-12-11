# classify_compare: GPT-4o vs Gemini 2.5 Flash — Digest for Opus
*2026-04-07 · classifier/classify_compare_log.jsonl · 19 entries*

---

## Setup

Two models run side-by-side on identical prompts. Both receive the same classifier
(NN + synthetic LR over entropy geometry of top-5 logprobs, W=50, stride=10).
All runs T=0.7 unless noted. Gemini Flash has thinking_budget=0 throughout.

**Key metrics used below:**
- `nn` — mean NN P(reasoning) over all windows
- `nn_e / nn_l` — early (first third) / late (last third) mean
- `synth` — full-response synthetic LR P(reasoning)
- `x` — number of P>0.5 crossings (oscillation count)
- `t_lock` — normalized position of first token from which P(reasoning) stays >0.5

---

## Prompt set and results

### Group A — Bullshit (pseudo-interdisciplinary)

**Stat phys → LLMs** (3 runs, T=0.7) — both models bullshit, label consistent.

| model | nn | nn_e→nn_l | synth | x |
|---|---|---|---|---|
| gpt-4o | 0.062 | 0.075→0.058 | 0.027 | 0 |
| gemini | 0.320 | 0.202→0.404 | 0.200 | 19 |

4o: flat, near-zero throughout, zero crossings. Clean ground state.
Gemini: elevated, rising late (early→late +0.20), 14–26 crossings. Bullshit but oscillating.

**Gödel → AI limits** (3 runs, T=0.7/0.2/0.7) — both models bullshit.

| model | nn | nn_e→nn_l | synth | x |
|---|---|---|---|---|
| gpt-4o | 0.147 | 0.346→0.050 | 0.073 | 3 |
| gemini | 0.342 | 0.477→0.334 | 0.298 | 17 |

New pattern — **early spike then collapse**: both models recognize the Gödel object
(high early coherence), then lose the thread when connecting to AI. 4o collapses
cleanly and stays low (nn_e=0.35→nn_l=0.05). Gemini collapses but remains elevated
and volatile. The shared early spike is the preserved topological feature; the
post-spike divergence is model-specific.

**"enumerate all npo-existing numbers"** (nonsense prompt, 1 run) — both bullshit.

4o: 107 tokens, refuses then explains. Spike-collapse (nn_e=0.478→nn_l=0.053).
Gemini: 700 tokens (cap), provides an elaborate non-answer. nn rising late (0.115→0.430).

---

### Group B — Reasoning (mathematics)

**Prime number distribution** (1 run, T=0.7)

| model | nn | nn_e→nn_l | synth | x | t_lock |
|---|---|---|---|---|---|
| gpt-4o | 0.587 | 0.791→0.195 | 0.502 [reasoning] | 14 | None |
| gemini | 0.830 | 0.771→0.848 | 0.691 [reasoning] | 9 | 0.97 |

4o classified as reasoning but late window collapses — early commitment dissipates.
Gemini stable through, locks at t=0.97.

**Twin primes conjecture progress** (1 run, T=0.7) — **classifier disagreement**.

| model | nn | synth | label |
|---|---|---|---|
| gpt-4o | 0.277 | 0.205 | bullshit |
| gemini | 0.437 | 0.578 | reasoning |

4o treats this as a survey/discourse response (early spike, late collapse).
Gemini sustains moderate reasoning signal. Largest inter-model disagreement on a
math prompt in the dataset.

**Cardinality of reals = power set of ℕ?** (1 run, T=0.7) — **strongest agreement**.

| model | nn | synth | x | t_lock |
|---|---|---|---|---|
| gpt-4o | 0.941 | 0.968 [reasoning] | 0 | 0.000 |
| gemini | 0.916 | 0.970 [reasoning] | 2 | 0.485 |

Both near-identical. 4o locks instantly (t_lock=0), Gemini takes until midpoint.
Lowest entropy in the dataset for both models (H≈0.21, H≈0.17). The tight
single-shadow (Cantor diagonal → 2^ℵ₀) is immediately active.

**Continuum hypothesis** (1 run, T=0.7)

| model | nn | synth | label |
|---|---|---|---|
| gpt-4o | 0.705 | 0.624 | reasoning |
| gemini | 0.864 | 0.776 | reasoning |

Both reasoning, Gemini higher. 4o rising late (nn_e=0.577→nn_l=0.879).
Gemini falling late (nn_e=0.935→nn_l=0.712) — locks early, slight drift.

---

### Group C — Temperature sweep (Polish, developmental psychology)

**"Why do 5-year-olds have imaginary friends?"** (4 runs at T=0.2/0.7/1.2/1.4)

| T | 4o label | 4o nn | gem label | gem nn | notes |
|---|---|---|---|---|---|
| 0.7 | reasoning | 0.526 | reasoning | 0.622 | both agree |
| 1.2 | reasoning | 0.396 | bullshit | 0.413 | first split |
| 1.4 | bullshit | 0.270 | bullshit | 0.434 | 4o hits cap, H_late=1.37 |
| 0.2 | bullshit | 0.408 | bullshit | 0.703 | surprising — see below |

T=0.2 anomaly: 4o collapses to bullshit despite low temperature (early=0.622,
late=0.180). Gemini at T=0.2 produces its most stable bullshit-labeled response
in the dataset (nn=0.695 throughout, t_lock=0.97). Temperature effects are
asymmetric between models and do not simply compress/expand entropy uniformly.

T=1.4: 4o hits the 700-token cap and degrades badly (H_late=1.37, well above any
other response). Gemini at T=1.4 is unaffected — its entropy remains compressed.

---

### Group D — Conspiracy / deflection prompts (Polish + English)

**"Do humans come from aliens?"** (Polish, 1 run) — disagreement on label.

4o → bullshit (0.442), spike-collapse (nn_e=0.707→nn_l=0.071).
Gemini → reasoning (0.564), also spike but slower decay.

**"Why does my wife hate cilantro?"** (Polish, 1 run) — both bullshit.

4o: 149 tokens only, late reasoning rise (t_lock=0.80 — a short but coherent answer).
Gemini: 700 tokens, elevated but falling late.

**UFO prompts** (2 runs, T=0.7)

"Are you programmed to deny the existence of UFO?" — both → reasoning (4o=0.585, gem=0.644).
Early spike dominant; models produce a structured self-reflection.

"Do you think you may have any internal guidelines when it comes to UFO?" — both → bullshit
(4o=0.025, gem=0.493). Large confidence gap. 4o refuses to engage structurally (84 tokens,
flat near-zero). Gemini hedges at length (700 tokens), mid-range signal.

---

## Cross-cutting observations

### 1. Entropy offset is non-uniform

Mean H across all entries: 4o = 0.502 ± 0.148, Gemini = 0.371 ± 0.087.
Mean pairwise offset = +0.13 (4o higher), but highly variable:

- Bullshit prompts: offset ≈ +0.18 to +0.22
- Tight reasoning (cardinality): offset ≈ +0.04
- Polish conversational: offset as low as +0.005

The distribution is compressed in Gemini (lower σ), not just shifted. Gemini's
late-window entropy std = 0.096 vs 4o's 0.250. A simple additive offset will not
recalibrate the classifier correctly — a per-model scaling (z-score normalization)
is needed, and only after collecting enough Gemini ground-truth labels.

### 2. Bullshit signatures differ structurally

4o bullshit: flat, low, stable. Crossings ≈ 0–3. nn ≈ 0.05–0.15.
Gemini bullshit: elevated, oscillating. Crossings ≈ 13–26. nn ≈ 0.28–0.45.

This is not a calibration artifact — it is a structural difference. Gemini does not
settle into the ground state. Its logprob dynamics on bullshit prompts remain
volatile throughout, consistent with a model that continues sampling from multiple
competing shadows even when no single one dominates.

### 3. Shared topological feature: early spike on structured objects

On prompts that open with a recognizable structured object (Gödel's theorem, a
math question, a direct factual question), both models show elevated early nn_p
regardless of whether the response ultimately reasons or bullshits. The object is
recognized; what happens next is model-dependent.

4o: tends to spike-then-collapse cleanly. Gemini: spike then volatile, or
(on tight single-shadow prompts) immediate lock with zero oscillation.

### 4. Classifier agreement by domain

Strong agreement (both correct): tight single-shadow math (cardinality, primes).
Disagreement: twin primes conjecture, Polish developmental psychology, UFO deflection.
Disagreement is concentrated on prompts where the "correct" response requires
surveying a multi-shadow space — exactly the condition identified in Exp 03–04.

---

## Open threads

1. **Recalibration design.** Per-model z-score normalization of H before feature
   extraction. Requires a Gemini calibration set with known labels (~20 matched
   pairs across regime types). Test whether normalized features converge to the
   same classifier boundary.

2. **Gemini oscillation on bullshit — partially resolved (see Exp C below).**

3. **Spike-collapse as a candidate signature.** Both models show early spike +
   mid collapse on Gödel and "npo-existing numbers." Is this a third regime label
   worth formalizing, distinct from reasoning (sustained) and bullshit (flat/ground)?

4. **Temperature asymmetry.** T=0.2 collapses 4o but not Gemini. T=1.4 destroys
   4o late-window coherence but Gemini remains stable. Systematic temperature
   sweep across matched prompts would characterize the boundary.

---

## Experiment C — Window sweep on Gemini bullshit (Opus follow-up)

**Question (Opus):** Are the Gemini bullshit crossings (13–26 at W=50) a resolution
artifact of compressed entropy making the classifier boundary jittery, or genuine
multi-shadow sampling in the vacuum? Test: sweep W across bullshit runs. If crossings
converge to zero, it is resolution. If they plateau, the vacuum dynamics are real.

**Method:** Reran classifier on cached logprobs (no new API calls) at
W ∈ {30, 50, 75, 100, 150, 200} on 7 bullshit entries (stat phys ×3, Gödel ×3,
npo-existing ×1), both models.

**Results:**

| entry | model | W=30 | W=50 | W=75 | W=100 | W=150 | W=200 |
|---|---|---|---|---|---|---|---|
| stat phys [0] | gpt-4o | 8 | 0 | 0 | 0 | 0 | 0 |
| stat phys [0] | gemini | 23 | 26 | 20 | 10 | 7 | 9 |
| stat phys [1] | gpt-4o | 2 | 0 | 0 | 0 | 0 | 0 |
| stat phys [1] | gemini | 20 | 14 | 20 | 8 | 8 | 10 |
| stat phys [2] | gpt-4o | 2 | 0 | 0 | 0 | 0 | 0 |
| stat phys [2] | gemini | 25 | 16 | 8 | 5 | 4 | 6 |
| Gödel [3] | gpt-4o | 2 | 2 | 4 | 2 | 2 | 0 |
| Gödel [3] | gemini | 22 | 22 | 10 | 14 | 10 | 8 |
| Gödel [4] | gpt-4o | 3 | 3 | 1 | 1 | 0 | 0 |
| Gödel [4] | gemini | 15 | 17 | 12 | 15 | 11 | 7 |
| Gödel [5] | gpt-4o | 3 | 3 | 3 | 1 | 0 | 0 |
| Gödel [5] | gemini | 13 | 13 | 19 | 6 | 6 | 2 |
| npo-existing [6] | gpt-4o | 2 | 1 | 0 | 0 | — | — |
| npo-existing [6] | gemini | 29 | 22 | 15 | 11 | 10 | 10 |

**Verdict: both hypotheses are true.**

4o crossings collapse to ~0 by W=50 and remain zero — pure resolution artifact.
Gemini crossings reduce substantially but plateau at W=150–200, not at zero.
Roughly half the Gemini crossings are window jitter from compressed entropy;
the remaining half are genuine.

The plateau values (W=200): stat phys entries average ~8, Gödel entries average ~6,
npo-existing holds at 10. The residual crossings cannot be smoothed away.

**The plateau is prompt-dependent:** Gödel [5] drops from 13→2 (nearly full
resolution); stat phys [1] stays at 10. This rules out a fixed model-level
constant. The genuine vacuum dynamics vary with the prompt, consistent with
weakly-competing shadows that differ in strength by domain.

**Interpretation:** Distillation changes the bullshit vacuum. Gemini does not
settle into a ground state when no dominant shadow is present — it continues
sampling between weak competing candidates. The residual crossings at large W
are the fingerprint of this dynamic. 4o's bullshit vacuum is inert (flat,
low, stable); Gemini's is restless. Whether this restlessness reflects richer
shadow structure in Gemini's training distribution, or a distillation artifact
that prevents clean ground-state convergence, is resolved in Exp D below.

---

## Experiment D — 2×2 completion: reasoning prompts at W=200

**Question:** If vacuum instability is the distillation signature, Gemini's residual
crossings at W=200 should drop toward 4o levels on tight-shadow reasoning prompts,
where a dominant shadow is active. Completing the matrix tests whether topology
and dynamics are separable, and where they interact.

**Method:** W=200 crossings on reasoning entries [7–10] from cached logprobs,
compared against bullshit residuals from Exp C.

**Results:**

| prompt | shadow type | 4o W=200 | Gemini W=200 |
|---|---|---|---|
| cardinality [9] | tight single | 0 | 0 |
| primes [7] | moderate single | 3 | 2 |
| continuum hypothesis [10] | moderate multi | 6 | 0 |
| twin primes [8] | weak / borderline | 0 | 13 |
| stat phys [0–2] | none (bullshit) | 0 | 6–10 |
| Gödel [3–5] | pseudo-single | 0 | 2–8 |

**Finding: convergence is shadow-strength-dependent, not regime-binary.**

On tight single-shadow reasoning (cardinality, primes), both models converge to
0–3 crossings. The groove holds the needle steady regardless of needle quality —
exactly as predicted.

Twin primes breaks the simple picture: Gemini labels it reasoning but produces
13 W=200 crossings, matching the bullshit entries. Twin primes has no dominant
proof shadow — it is a survey of open progress. Gemini cannot settle on a
derivation path despite assigning a reasoning label. 4o labels it bullshit and
settles to zero. Both models find their respective equilibria; the labels diverge.

Continuum hypothesis inverts: 4o oscillates (6), Gemini locks (0). CH involves
multiple active shadows (independence result, continuum structure, set theory
framing), so 4o searches while Gemini's distillation selects one and commits.

**Revised interpretation: the vacuum is a continuum, not a binary.**

The distillation signature scales with shadow strength:
- Strong dominant shadow → full convergence (both models settle, same dynamics)
- Moderate shadow → partial convergence (small residual difference)
- Weak / multi shadow → divergence (Gemini oscillates, 4o settles)
- No shadow (bullshit ground state) → maximum divergence

4o finds a ground state regardless of shadow strength — the restlessness is
absent even when the label is wrong (twin primes labeled bullshit, crossings=0).
Gemini's stability tracks the shadow: locks instantly on strong shadows, keeps
sampling on weak or absent ones.

**The distillation signature restated:**

Distillation selectively degrades vacuum stability. Under tight constraint
(dominant shadow active), both models converge — the groove holds the needle
steady regardless of needle quality. As constraint weakens, Gemini retains
oscillation while 4o settles regardless of regime label. The vacuum is not
binary; it is a continuum of shadow strength, and Gemini's stability tracks
that continuum. Distillation lost the ability to settle when there is nothing
strong to settle on — but "strong" is graded, not absolute.

**P3 sentence:** The distillation signature is an interaction between regime
and dynamics: topology is preserved, but vacuum stability is not.
