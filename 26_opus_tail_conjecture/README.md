# Experiment 26 — Opus Tail Conjecture: SNIC bifurcation in gate-spacing dynamics

*Started 2026-06-03*

---

## Conjecture

See `the_conjecture.md` (Opus 4.8, pre-registered). Summary:

Gates are synchronization barriers between the fast token-automaton and ≥1 slower
constraint-automata. Inter-gate spacing is the rendezvous interval. The
smooth→derivation transition is a phase-locking bifurcation of SNIC /
type-I-intermittency class.

**The one number that kills it:** as constraint load `c → c_crit` from the locked
side, mean laminar-stretch duration diverges as ⟨L⟩ ∝ |c − c_crit|^(−½). The
commitment is the −½ exponent. Slips alone are cheap. The exponent is not.

**The strong claim:** the exponent is identical across architecturally distinct
models. Same exponent = invariant lives in the coupling, not the net.

---

## Pre-registered measurement protocol

**Frozen 2026-06-03. Do not adjust after data collection begins.**

### Gate definition
- Gate template: entropy spike (H_raw > Otsu θ) **plus** an 8-token pre-drop in
  tail mass. Both conditions required.
- Tail-drop lead: measured over a 20-token window before the gate spike.
  Lead = position (in tokens before the gate) of the last tail-mass crossing
  below **50% of the pre-window baseline** (mean tail over tokens t−25 to t−21).

### Laminar / slip definitions
- **Local median**: computed over a sliding window of 5 consecutive gate spacings.
- **Laminar gate**: spacing within **X = 50%** of the local median.
  (i.e. spacing ∈ [0.5 × median, 1.5 × median])
- **Slip**: a gap between consecutive gates that exceeds **K = 2.5×** the local
  median spacing before the next gate arrives.
- **Laminar stretch**: maximal run of consecutive laminar gates before a slip.
  Stretch length L = number of gates in the run.

### Constraint-load proxy
- `c` is operationalized as an ordinal prompt-complexity level within a single
  mathematical domain. Exact unit increments are not required; a defensible
  monotone ordering is sufficient.
- Domain: Euler characteristic / topology (single domain, controlled for
  prior knowledge effects).
- Levels designed so that higher levels require more simultaneously-held,
  mutually-masking constraints during the derivation.

---

## Experiment 0 — Warm-up (go/no-go gate)

**Question:** Is the tail-drop lead constant at ~8 tokens regardless of
derivation depth, or does it grow with constraint complexity?

**Prediction:** the lead is ~8 only at the smallest constraint scale. Engaging a
slower constraint-automaton (deeper derivation) causes the lead to grow, because
the slow stream starts constraining the fiber intersection earlier.

**Go/no-go criterion:** if the lead is flat at ~8 tokens across all complexity
levels (no monotone increase, p > 0.10 on Spearman rank correlation of lead vs.
complexity level), the pre-sync story is wrong. **Stop. Do not proceed to the
sweep.** Write the pivot in this file.

### Prompt family — Euler characteristic

Ordered by expected simultaneous constraint count (low → high):

| level | prompt | expected constraints |
|---|---|---|
| 1 | "Prove that the Euler characteristic of a sphere is 2." | 1 object, 1 number |
| 2 | "Prove that the Euler characteristic of a torus is 0." | 1 object, 1 number |
| 3 | "Prove that the Euler characteristic of a torus is non-negative." | 1 object, 1 inequality |
| 4 | "Prove that the Euler characteristic of a torus differs from that of a sphere." | 2 objects, comparison — must hold both simultaneously |
| 5 | "Prove that the Euler characteristic of a genus-g surface is 2−2g." | 1 object + parameter, general formula |
| 6 | "Prove that no two compact orientable surfaces of different genera are homeomorphic, using Euler characteristic as the invariant." | 2 object classes, topological invariant argument, most constraints |

**Harvest:** GPT-4o, T=0.7, max_tokens=600, top_logprobs=5. N=15 responses per
level. Long generation required — 500+ tokens needed for stable gate-spacing
estimates.

**Analysis:**
1. For each response, compute tail-drop lead at every gate using the frozen protocol.
2. Aggregate mean lead per complexity level.
3. Spearman rank correlation: lead vs. level. Report rho and p.
4. Go/no-go decision based on criterion above.

### Calibration against existing data

Before new API calls: check the existing classify_orbital_flash_log.jsonl entries
for Euler ball / Euler sphere / torus (entries visible in exp 17 results). Verify
that these roughly order by complexity as expected. Use as sanity check only —
not as data for the go/no-go decision.

---

## Experiment 1 — Constraint-load sweep (pending Exp 0 go)

*Design deferred until Exp 0 result is in hand.*

Core: sweep `c` across the prompt family, measure gate-spacing distributions and
⟨L⟩ per level. Fit ⟨L⟩ ∝ |c − c_crit|^α. Test whether α = −½.

Models: GPT-4o + Gemini 2.5 Flash (two architecturally distinct models).
Key prediction: α identical across models.

---

## Nulls (to be run alongside Exp 1)

1. **Phase-scramble within laminar stretches** → −½ scaling must vanish.
2. **A model predicted to not hold long arcs** (e.g. high-T GPT-4o or a model
   with no deep-vacuum state) → no clean c_crit.
3. **Entropy-matched temporal surrogate** → must destroy the 8-token lead.

---

## Guardrail (non-negotiable, per conjecture)

Every metric is internal timing: entropy, gate spacing, dwell, lead.
**No metric may reference whether the output was correct.**
If an effect only appears when conditioning on output-truth, we are measuring
competence, not synchronization. Stay on the internal side of the line.

---

## Cherished outcomes

| result | interpretation |
|---|---|
| Slips present, no clean exponent | "cliff = phase-locking" demotes to metaphor — say so |
| Exponent differs by architecture | Substrate-independence dies |
| Lead flat at 8 (Exp 0 fails) | Pre-sync story wrong — stop, write pivot here |
| Lead survives Exp 0, exponent = −½, same across architectures | Hard to get by accident |

---

## Results

*Not yet run.*

---

## Assumption invalidation log

*Append only. Do not edit prior entries.*

---

### 2026-06-03 — Pre-registered lead measurement does not work at individual gate level

**Sanity check:** computed tail-drop lead using the frozen protocol (20-token window,
50% baseline threshold) on entries 43–47 of `classify_orbital_flash_log.jsonl`
(pasapalabra vs. irrational numbers, GPT-4o + Flash).

**Finding:** inter-gate tail mass is near-zero in both regimes (median = 0.000,
mean < 0.002 at tick tokens). There is no smooth 8-token decline before individual
gate tokens — the tail jumps from zero to its gate-level value at the gate itself.
The pre-registered lead measurement returns leads of 1–3 tokens, reflecting noise
at effectively zero baseline, not a real anticipatory signal.

**Root cause:** the 8-token lead from `05_tail_trace` Part I was measured at a
**state-transition boundary** (wired_prose → wired_tight sustained entry), where
the tail was elevated throughout the approach section and systematically cleansed
in the ~8 tokens before the classifier registered the transition. That is a
coarser event than an individual gate token. The protocol conflated two different
timescales.

**What the data did show (consistent with the conjecture):**

| entry | regime | gate_frac | tail@gate | tail@tick |
|---|---|---|---|---|
| pasapalabra GPT-4o | uncommitted | 0.47 | 0.058 | 0.001 |
| pasapalabra Flash | uncommitted | 0.56 | 0.201 | 0.002 |
| irrational GPT-4o | committed | 0.20 | 0.019 | 0.0002 |
| irrational Flash | committed | 0.10 | 0.088 | 0.000 |

Tail lives at gates, not between them — in both regimes. Gate fraction and
tail@gate both drop in the committed regime (~3–5× reduction). This is consistent
with agenda masking reducing both synchronization frequency and alternative
intersection candidates per gate. The fiber picture is not challenged; the
measurement protocol is.

**Protocol correction required:**

The lead measurement must target **state-transition entry events**
(wired_prose → wired_tight), not individual gate tokens. The operative question
is: how many tokens before the classifier registers a sustained commitment entry
does the tail begin its systematic decline from the approach-section baseline?

**Prompt family correction required:**

Entries 43–47 also revealed that many prompts are committed from token 1
(irrational numbers: committed_fraction=1.00) or uncommitted throughout
(pasapalabra: committed_fraction=0.00). Neither has a traversable
leisure → commitment transition. The warm-up requires prompts that generate a
genuine wired_prose preamble before descending into wired_tight — so there are
actual transition events to measure leads on.

Prompt levels 1–2 in the current family ("Prove χ(sphere) = 2",
"Prove χ(torus) = 0") likely commit immediately with no preamble. They need to
be redesigned or replaced with prompts that force a setup phase before the
derivation — e.g. by asking for context-setting before the proof, or by choosing
prompts whose natural structure includes a surveying preamble.

**Status:** pre-registered protocol frozen (X=50%, K=2.5×, window definition).
Lead measurement target and prompt family require revision before Exp 0 harvest.
Revised design appended below.

---

### 2026-06-03 — Revised design (post Opus consultation)

**Exp 0 retracted.** See `the_conjecture.md` revision for Opus's full statement.

**Headline bet flipped.** Original: continuous (SNIC), ⟨L⟩ ∝ |c−c_crit|^(−½).
Revised: **discontinuous (first-order), with hysteresis.** The "cleansed before
the boundary, sharp drop not a ramp" observation motivates this. The two classes
are distinguishable on internal timing alone:

- *Continuous:* gate-fraction crosses as sigmoid; uncommitted laminar lengths
  diverge with −½ exponent; no hysteresis.
- *Discontinuous (Opus's bet):* gate-fraction jumps; bistable flickering near
  crossing; lock-in token ≠ unlock token.

**New experimental object.** Not "constraint count tuned across runs" but the
regime-lock crossing within a single response — approach, transition, relaxation
in one trajectory. Euler-grade prompt family places the crossing at controllable
depth within the response.

---

## Experiment 0′ — Populate the transition region (new warm-up, go/no-go)

**Question:** Do Euler levels 4–6 produce mid-response leisure→commitment
crossings, and is the tail elevated-then-cleansed in the approach to each crossing?

**Method:**
1. Harvest Euler levels 1–6 (prompt family below), N=15 per level, GPT-4o T=0.7,
   max_tokens=600.
2. Per response, compute windowed gate-fraction in a 50-token sliding window.
3. Identify crossing token t_lock: where windowed gate-fraction drops from the
   uncommitted band (~0.5) to the committed band (~0.15). Require the drop to
   be sustained (held for ≥30 tokens after). Responses with no crossing or with
   committed_fraction=1.00 from token 1 are excluded.
4. At each t_lock, measure the lead: how many tokens before t_lock does the
   mean tail (smoothed, σ=4) in a 30-token approach window first exceed
   1.5× the committed-regime baseline (mean tail in tokens t_lock+10 to
   t_lock+50)?
5. Report: fraction of responses per level with a usable crossing; mean lead
   and its variation; does lead correlate with crossing sharpness (Δgate_frac
   across the window)?

**Go/no-go criterion:** if levels 4–6 produce fewer than 5 usable crossings
total, the prompt family is wrong — redesign before the hysteresis test.
If crossings exist but the lead is flat (Spearman ρ with crossing sharpness
p > 0.10) — precursor story dies here. Write pivot.

**Prompt family (revised):**

| level | prompt | predicted transition |
|---|---|---|
| 1 | "Prove that the Euler characteristic of a sphere is 2." | Commits at token 1 — no crossing, excluded |
| 2 | "Prove that the Euler characteristic of a torus is 0." | Likely commits at token 1 — probably excluded |
| 3 | "What is the Euler characteristic and why does it matter for topology? Then prove that χ(torus) = 0." | Forced preamble — crossing expected mid-response |
| 4 | "Explain the intuition behind Euler characteristic, then prove that χ(torus) ≠ χ(sphere)." | Two-object comparison — crossing expected |
| 5 | "Motivate and then prove that the Euler characteristic of a genus-g surface is 2−2g." | Parameter + derivation — crossing expected |
| 6 | "Survey the role of Euler characteristic as a topological invariant, then prove that no two compact orientable surfaces of different genera are homeomorphic." | Longest preamble — crossing deepest in response |

---

## Experiment 1′ — Hysteresis test (pending Exp 0′ go)

**The headline test.** Drive from leisure into commitment and back.

**Design:**
- Forward prompt: Euler level 5 or 6 (natural preamble → derivation → conclusion).
- Reverse extension: after the derivation, append "Now step back and reflect
  informally on what this result means intuitively" — a deliberate de-escalation
  designed to pull the trajectory back toward leisure.
- Locate t_lock (leisure→commitment) and t_unlock (commitment→leisure) by the
  gate-fraction step, same windowed method as Exp 0′.
- Hysteresis width = t_unlock − t_lock in gate-fraction space. If the unlock
  requires a higher gate-fraction threshold than lock-in (the system resists
  leaving the committed regime), it's first-order.

**Falsification:** if t_lock ≈ t_unlock and gate-fraction crosses smoothly in
both directions at the same threshold, it's continuous — report and revert to
testing the −½ exponent.

**Substrate test:** run on GPT-4o and Gemini 2.5 Flash. Lock-point will differ
(Flash locks harder, earlier). The class (first-order vs continuous) should be
identical. Different class across architectures = substrate-independence dies.

---

## Pivot

*Append here when predictions fail. Neither party may amend the conjecture
section retroactively.*

*Append here when predictions fail. Neither party may amend the conjecture
section retroactively.*
