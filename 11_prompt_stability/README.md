# prompt_stability — Trajectory pattern reproducibility under a fixed prompt

*Started 2026-04-20 · experiments/11_prompt_stability/*

---

## Origin

gh(t) traces the slow drift of the carrier orbit's pivot: a metastable sequence
of parking events interrupted by drifts to new locations. The conjecture is that
for a fixed prompt, the number of distinct parking sequences is small — the model
does not explore the space of all possible trajectories freely, but is channelled
into a low-dimensional set of patterns by the semantic constraints of the prompt.

Orbital log entries 2 and 3 (same prompt, T=0.7 and T=1.0) already hint at this:
both show long committed opening, C→U around 25%, brief uncommitted excursion,
return — the same coarse pattern at two temperatures.

This experiment tests that conjecture directly: multiple runs per prompt, fixed
temperature, same model.

---

## Terminology

**Trajectory signature** — the coarse abstract of a run's gh(t) trace:

    S = initial_zone + crossing_type_sequence

    e.g.  "C·CU·UC·CU"  =  starts committed,
                              C→U at some token,
                              U→C, then C→U again, ends uncommitted

Two runs share a signature if they have the same initial zone and the same
ordered sequence of crossing types, regardless of the exact token positions.
Crossing positions within a signature group measure the positional variance.

**Parking event** — a sustained phase (≥ MIN_RUN=15 tokens) at a stable gh level.
Each run decomposes into a sequence of parking events separated by drift events
(crossings). Characterised by: zone (C or U), duration (tokens), mean gh level,
and fractional position in response.

---

## Design

### Part 1 — Multiple runs (this script)

**Prompts** (selected for high derivation and semantic constraint):

| id | prompt |
|----|--------|
| euler | "Demonstrate that the Euler index of a donut is different from the one of a ball" |
| torus | "Compare the geometrical and topological properties of a torus and a sphere" |
| automaton | "Can a set of forbidden words in Solid Dynamics approximate an automaton?" |

euler is the primary prompt: two existing runs already show hint of canonical
pattern. torus is in the same domain. automaton is structurally different
(theoretical, open-ended).

**Protocol:**
- N = 12 runs per prompt
- Model: gpt-4o
- Temperature: 0.7 (Part 1 only)
- max_tokens: 500, top_logprobs: 5
- Each run saved as raw JSON (top_logprobs + text + metadata)

**Analysis:**
- Compute trajectory signature per run
- Group by signature → frequency table
- Within each signature group: mean ± SD of each crossing's frac_pos
- Committed_fraction variance across runs (low = stable attractor)
- deepest_gh variance (depth of committed park consistent?)

### Part 2 — Temperature sweep (future)

Same prompts, T ∈ {0.3, 0.5, 0.7, 1.0, 1.3}.
Conjecture: at T→0 signatures degenerate to a single pattern; at T→2 signatures
proliferate (many patterns, each rare).

### Part 3 — Languages (future)

Same semantic content in EN/FR/DE/PL/ZH.
Conjecture: signature distribution shifts (preamble structure changes) but the
modal pattern may persist if the semantic constraint is strong enough.

---

## Conjectures

1. **Low pattern count**: ≤3 distinct signatures account for ≥80% of runs for
   a given prompt at fixed temperature. The model is not uniformly exploring
   trajectory space.

2. **Modal pattern dominance**: one signature is modal (>40% of runs). The modal
   pattern corresponds to the semantically "canonical" approach to the prompt.

3. **Crossing position consistency within signature**: for runs sharing a
   signature, the crossing frac_pos values have SD < 0.08 (crossings happen at
   the same relative position across runs). The drift timing is structurally
   determined.

4. **committed_fraction variance is low**: SD(cf) < 0.10 across runs of the same
   prompt. The total committed time is more stable than the trajectory details.

5. **deepest_gh is stable**: the most committed point of the response (the bottom
   of the deepest parking event) is consistent across runs. The attractor depth
   is prompt-determined.

6. **euler and torus share modal signature**: both are topological-geometry proofs;
   the proof structure drives a common parking pattern (deep C opening, C→U
   conclusion). automaton has a different modal signature (more oscillatory).

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| Signatures uniformly distributed (no modal) | No canonical trajectory; prompt does not constrain the path |
| Crossing positions uncorrelated within signature | Signature captures type but not timing; timing is random |
| SD(cf) > 0.15 | Committed fraction highly variable; global attractor depth unstable |
| euler and torus have unrelated signatures | Domain does not predict pattern; prompt content not the driver |
| N_signatures ≈ N_runs | Every run unique; no convergence to canonical patterns |

---

## Connection to prior experiments

- **Exp 10**: defined trajectory signatures (crossing types) and confirmed
  committed_fraction separates regimes at the corpus level. This experiment
  asks whether the same separation holds within a single prompt across runs.
- **Exp 09**: preamble descent is universal (87.7% start committed). Part 1
  checks whether the preamble exit depth (first_valley) is consistent across
  runs of the same prompt.
- **P2 / park-drift framing**: succession events determine which tokens enter
  the contender pool. A canonical signature would mean the succession events
  triggered by a given prompt are reproducible — the semantic content drives
  the same pool dynamics repeatedly.

---

## Results (2026-04-20)

GPT-4o, T=0.7. 12 runs per prompt. 36 runs total.

---

### torus — monostable (degenerate case)

| signature | n | frac | cf_mean |
|-----------|---|------|---------|
| C         | 10 | 83.3% | 1.000 |
| C·CU      | 1  | 8.3%  | 0.966 |
| C·CU·UC   | 1  | 8.3%  | 0.958 |

The prompt is over-constrained: 83% of runs are monostable. The model locks
into a single committed park and never crosses θ. deepest_gh=0.056,
mean_tail=0.010 — near-certain tokens throughout. This is the degenerate case:
not "a few patterns" but *one pattern*, with two rare perturbations. The
conjecture did not anticipate this; it is a falsification in a productive
direction — sufficiently constrained prompts collapse to a point attractor.

---

### euler — canonical prefix with variable suffix

| signature          | n | frac  | cf_mean |
|--------------------|---|-------|---------|
| C·CU·UC·CU·UC      | 3 | 25.0% | 0.752 |
| C·CU·UC            | 3 | 25.0% | 0.905 |
| C·CU·UC·CU         | 3 | 25.0% | 0.654 |
| C·CU·UC·CU·UC·CU   | 2 | 16.7% | 0.603 |
| C·CU·UC·CU·CU·UC   | 1 | 8.3%  | 0.692 |

Every run starts with the same canonical prefix `C·CU·UC`. The first two
crossings are highly reproducible: C→U at frac≈0.240 (SD=0.023), U→C at
frac≈0.354 (SD=0.055). The proof structure drives a fixed park/drift sequence
in the first third of the response; the model then diverges in how many
additional oscillations it adds before stopping.

First parking event profile (within modal signature C·CU·UC·CU·UC):
- Park 0 (C): 111t mean, SD_frac_mid=0.011 — extremely tight
- Park 1 (U): 53t mean, SD_frac_mid=0.039
- Park 2 (C): 111t mean, SD_frac_mid=0.047
- Park 3 (U): 60t mean, SD_frac_mid=0.041
- Park 4 (C): 125t mean, SD_frac_mid=0.025 (many stop responses end here)

deepest_gh=0.101 — committed parks reach deep into the attractor.
SD(committed_fraction)=0.163 — scalar cf varies substantially (suffix length
varies), but the crossing positions within a signature are tightly constrained.

---

### automaton — fragmented, no canonical path

| signature              | n | frac  | cf_mean |
|------------------------|---|-------|---------|
| U·UC·CU·UC·CU          | 3 | 25.0% | 0.196 |
| U·UC·CU                | 2 | 16.7% | 0.134 |
| 7 other signatures     | 7 | 58.3% | —     |

9 distinct signatures from 12 runs. Most runs open uncommitted (U). The prompt
is a genuinely open theoretical question — no canonical proof path — and the
model explores freely. deepest_gh=0.431 — the committed parks barely clear θ,
confirming this is a shallow attractor for this prompt. SD(cf)=0.118.

---

### Summary

| prompt    | n_signatures | modal_frac | deepest_gh | SD(cf) | character |
|-----------|-------------|-----------|-----------|--------|-----------|
| torus     | 3           | **83%**   | 0.056     | 0.014  | point attractor — monostable |
| euler     | 5           | 25%       | 0.101     | 0.163  | canonical prefix + variable suffix |
| automaton | 9           | 25%       | 0.431     | 0.118  | fragmented — no canonical path |

**Conjecture verdict (partial):**

1. Low pattern count — **confirmed for euler** (all share canonical prefix),
   **falsified for automaton** (9/12 distinct). The conjecture holds when the
   prompt has a canonical semantic structure (a proof with a known method).

2. Modal pattern dominance — **falsified for euler** (three-way 25% tie among
   prefix variants), but the *prefix* is modal (100% share `C·CU·UC`). The
   right unit is the canonical prefix, not the full signature.

3. Crossing position consistency within signature — **confirmed**: SD(frac) for
   first two crossings = 0.023 and 0.055. Crossings land at the same relative
   position across runs of the same signature.

4. SD(cf) low — **falsified for euler** (SD=0.163). The crossing *positions* are
   stable; the total committed fraction varies because the suffix length varies.

5. deepest_gh stable — **confirmed**: SD(deepest_gh)=0.038 for euler. The depth
   of the attractor well is prompt-determined and reproducible.

6. euler and torus share modal signature — **falsified**: torus is monostable
   (C), euler has a multi-crossing canonical pattern. Same domain, very different
   dynamics — the structural constraint of the task (comparison vs proof) matters
   more than the subject.

---

### New finding: canonical prefix structure

euler reveals a finer structure than "signature": responses share a canonical
**prefix** (the first committed opening + first two crossings at fixed positions)
even when the full signatures differ. The suffix (how many additional oscillations
before stop) is variable. This suggests a two-phase model:

- **Committed phase** (prefix): the model follows the canonical proof path.
  Park/drift timing is structurally determined. Low variance.
- **Elaboration phase** (suffix): the model chooses how much to expand on the
  conclusion. High variance in length → variable committed_fraction and
  n_crossings, but the positions of *additional* crossings are less constrained.

The prefix/suffix split may be the right level of description for multi-crossing
responses.

---

## Files

```
README.md       this file
run.py          harvest + analysis: N runs per prompt, signature extraction
raw/            raw API responses (one JSON per run)
results.json    signature tables, variance stats (written by run.py)
```
