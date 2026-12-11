# carrier_freq/freq_vs_temp — Carrier frequency vs temperature

*Started 2026-04-15 · classifier/experiments/carrier_freq/freq_vs_temp/*

---

## Working hypothesis

Temperature is the decay rate from the reasoning excitation toward the vacuum
ground state. It controls *which* ε-machine state the trajectory visits and
*how long* it stays there — it does not alter the ε-machine's transition rate.

Therefore: **loops/100t per section state is invariant across temperature.**

The carrier frequency is set by the Language's constraint topology. Temperature
is thermal energy; it changes the probability of being in a given state, not
the oscillation rate within it.

---

## Predictions

**Carrier frequency:**
> loops/100t per section state is flat across T=0.3–1.3 in both models.
> Response-level averages may shift because the state mix shifts (higher T →
> more time in vacuum states), but within each state the rate is constant.

**wired_tight suppression:**
> At high T, commitment becomes unstable — the absorbing state leaks.
> The fraction of time in wired_tight decreases with T.
> Crucially: if the absorbing state *leaks*, tokens that were wired_tight at
> low T become classified as wired_prose or shallow_vacuum at high T.
> The carrier rate within wired_tight should remain suppressed (~2.7) even at
> high T — what changes is how much time is spent there, not the rate itself.

**Model comparison:**
> Flash locks harder at low T (WT self-loop 0.926 vs 0.799). Flash should
> show stronger wired_tight suppression at low T and a steeper state-mix
> shift as T increases. GPT-4o should show earlier decay out of wired_tight.
> Carrier rates within states should be model-invariant throughout.

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| loops/100t flat within states across T | Carrier is temperature-independent — confirmed |
| loops/100t rises in wired_tight at high T | Commitment instability changes oscillation rate — hypothesis wrong |
| loops/100t changes in vacuum states at high T | Carrier is temperature-dependent — hypothesis wrong |
| State mix shifts with T, carrier flat | Temperature modulates state occupancy, not oscillation rate — confirmed |
| Flash and GPT-4o show same within-state rates | Carrier is model-independent across T — fully universal |

---

## Assumptions

1. Three prompts spanning the regime space, reused from prior experiments
   (perpetuity, action_potentials, economic_forecasting). Well-characterised
   baselines available from sceptic session and crosslingual experiments.
2. T = 0.3, 0.5, 0.7, 0.9, 1.1, 1.3 — six temperatures, matching the range
   used in earlier sweep experiments.
3. N=5 runs per (prompt, temperature, model) — matches tail_stability; enough
   to estimate within-cell variance.
4. Both models: GPT-4o (OpenAI) and Gemini 2.5 Flash (Vertex).
5. max_tokens=500, top_logprobs=5 throughout.
6. Trajectory classifier uses GPT-4o k=4 centroids for both models.

**Total API calls:** 3 prompts × 6 temperatures × 2 models × 5 runs = 180 calls.

---

## Prompts

| key | prompt | regime | rationale |
|-----|--------|--------|-----------|
| `perpetuity` | Explain why the present value of a perpetuity is C/r. | reasoning | Single strong shadow, well-characterised at multiple T |
| `action_pot` | Explain why action potentials are all-or-nothing events. | reasoning/mixed | Mechanistic, partially wired, interesting at high T |
| `forecasting` | Explain why economic forecasting remains fundamentally unreliable. | bullshit | No anchor, pure discourse, baseline bullshit |

---

## Results

*Date: 2026-04-15 · GPT-4o + Gemini 2.5 Flash · 3 prompts × 6 temperatures × 5 runs · 902 sections*

### loops/100t by temperature — response level

| T | GPT-4o | Flash |
|---|--------|-------|
| 0.3 | 3.046 | 3.030 |
| 0.5 | 3.093 | 3.145 |
| 0.7 | 3.096 | 2.941 |
| 0.9 | 3.333 | 3.125 |
| 1.1 | 3.125 | 3.030 |
| 1.3 | 2.985 | 3.191 |

Flat across the full T range for both models. No panic.

### loops/100t by state × temperature — GPT-4o

| state | 0.3 | 0.5 | 0.7 | 0.9 | 1.1 | 1.3 |
|-------|-----|-----|-----|-----|-----|-----|
| wired_tight | 2.198 | 2.220 | 2.845 | 2.381 | 2.740 | 2.579 |
| wired_prose | 3.497 | 3.449 | 3.226 | 3.390 | 3.175 | 2.972 |
| shallow_vacuum | 2.817 | 3.093 | 3.067 | 3.323 | 2.899 | 2.381 |
| deep_vacuum | — | — | — | 3.333 | 3.448 | 3.200 |

### loops/100t by state × temperature — Flash

| state | 0.3 | 0.5 | 0.7 | 0.9 | 1.1 | 1.3 |
|-------|-----|-----|-----|-----|-----|-----|
| wired_tight | 2.770 | 3.175 | 2.825 | 2.736 | 2.849 | 2.954 |
| wired_prose | 3.046 | 3.114 | 3.247 | 3.391 | 3.125 | 3.333 |
| shallow_vacuum | 4.124 | 2.985 | 2.510 | 3.414 | 3.961 | 3.247 |
| deep_vacuum | — | — | — | — | — | — |

### Spearman corr(T, loops/100t) within state — pooled models

| state | rho | p | n |
|-------|-----|---|---|
| wired_tight | 0.069 | 0.279 | 251 |
| wired_prose | −0.041 | 0.411 | 405 |
| shallow_vacuum | −0.022 | 0.767 | 182 |
| deep_vacuum | −0.099 | 0.438 | 64 |

All non-significant. Carrier is temperature-invariant within every state.

### State mix (% sections) by temperature — GPT-4o

| state | 0.3 | 0.5 | 0.7 | 0.9 | 1.1 | 1.3 |
|-------|-----|-----|-----|-----|-----|-----|
| wired_tight | 22% | 17% | 13% | 14% | 13% | 7% |
| wired_prose | 44% | 52% | 51% | 42% | 33% | 29% |
| shallow_vacuum | 35% | 31% | 36% | 39% | 34% | 15% |
| deep_vacuum | **0%** | **0%** | **0%** | 4% | 20% | **49%** |

### State mix (% sections) by temperature — Flash

| state | 0.3 | 0.5 | 0.7 | 0.9 | 1.1 | 1.3 |
|-------|-----|-----|-----|-----|-----|-----|
| wired_tight | 51% | 49% | 51% | 42% | 37% | 33% |
| wired_prose | 45% | 41% | 43% | 55% | 52% | 56% |
| shallow_vacuum | 4% | 10% | 6% | 3% | 11% | 11% |
| deep_vacuum | 0% | 0% | 0% | 0% | 0% | **0%** |

---

## Interpretation

**The carrier is temperature-invariant.** Spearman rho < 0.1 in all four states (all p > 0.27). Response-level medians hover in 2.94–3.33 across the full T=0.3–1.3 range for both models. No panic, no drift.

**Temperature drives state-mix, not oscillation rate.** This is the cleanest confirmation to date. The Language's ε-machine transition rate is fixed; temperature controls which states are visited and how long.

**GPT-4o deep_vacuum activates with temperature.** At T≤0.7 deep_vacuum is entirely absent (0%). It appears at T=0.9 (4%), escalates at T=1.1 (20%), and dominates at T=1.3 (49%). Deep_vacuum is not a rare state — it is the high-temperature ground state. The absorbing-state decay predicted in the working hypothesis is exactly this: at high T the reasoning excitation cannot sustain commitment, and the trajectory falls into the deepest vacuum.

**Flash never enters deep_vacuum regardless of T.** At T=1.3 Flash responds with 33% wired_tight, 56% wired_prose, 11% shallow_vacuum — 0% deep_vacuum. Instead of falling into deep_vacuum at high T, Flash shifts toward wired_prose. Flash's distillation has not just suppressed deep_vacuum on average; it has walled it off entirely, even under extreme thermal perturbation.

**GPT-4o wired_tight decays monotonically with T** (22% → 7%), consistent with the absorbing-state leakage prediction. The rate within wired_tight remains suppressed (~2.2–2.8) throughout — what leaks is occupancy, not the oscillation mechanism.

**Flash wired_tight also decays but from a higher baseline** (51% → 33%). Flash locks harder at low T (as in all prior experiments) and softens more gradually. Even at T=1.3, Flash still commits 33% of the time — GPT-4o commits only 7%.

**Flash shallow_vacuum is noisy** (n=4–10 sections per cell) and the apparent variation (2.5–4.1) should not be read as a temperature effect — small-n noise. Spearman confirms no systematic trend.

**Summary:** Temperature is the knob that selects which ε-machine state the trajectory inhabits. The oscillation rate within each state is fixed by the Language's constraint topology. The "panic" hypothesis was wrong in spirit but right in direction: extreme temperature does not produce erratic oscillation — it produces orderly collapse into the deepest uncommitted state.

---

## Files

```
README.md          this file
harvest.py         temperature sweep harvest (GPT-4o + Flash)
run.py             segment → classify → loop count per section × temperature × model
responses.jsonl    harvested responses (180 records: 3 prompts × 6 T × 2 models × 5 runs)
results.jsonl      per-section records (902 sections)
```
