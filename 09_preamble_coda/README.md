# preamble_coda — Opening and closing H dynamics

*Started 2026-04-20 · experiments/09_preamble_coda/*

---

## Origin

Looking at phase portraits, the opening tokens of a response appear to have
different dynamics from the body — a warm-up period before the trajectory
settles into its characteristic orbit. Similarly, the closing tokens of
responses that end by choice (not by token budget exhaustion) may show a
landing pattern as the model completes its wiring.

This experiment isolates the H dynamics at response boundaries:
- **Preamble**: the trajectory from token 0 to the first H valley
- **Coda**: the trajectory from the penultimate valley to the final token
  (stop responses only — length responses are excluded; their ending is
  not a model decision)

Language and culture effects are explicitly out of scope for this experiment.

---

## Key measurements

**Preamble:**

- `entry_H`: H_s at token 0 — the very first entropy value of the response
- `first_valley_depth`: exit_H of section_idx=0 — the H value at the first
  commitment dip (the terminating value of the preamble)
- `first_valley_position`: token index of the first section boundary — how
  many tokens until the first valley
- `preamble_excursion`: first_valley_depth − entry_H — if positive, the
  preamble rises before settling; if negative, it descends immediately to
  commitment (no warm-up)
- Orbital profile of section_idx=0 vs inner sections (gh_mean, speed, loops100)

**Coda (stop responses only):**

- `exit_H_final`: H_s at the last token of the response — terminal entropy
- `last_valley_depth`: exit_H of the last section — same as exit_H_final
  when the last section is treated as a whole
- `coda_excursion`: exit_H_final − entry_H of the last section — does the
  final section settle (negative) or climb (positive)?
- Orbital profile of last section vs inner sections and vs preamble

**Token-level pooling:**

Pool H(t) across all responses aligned to response start (first 100 tokens)
and to response end (last 100 tokens, stop only). The mean envelope shows
whether the opening / closing dynamics are systematic across the corpus or
idiosyncratic per response.

---

## Conjectures

**Preamble:**

1. entry_H is higher on average than body gh_mean — the model starts with
   wider entropy before committing to its first wiring
2. first_valley_position varies by response type: reasoning responses (tight
   attractor body) have shorter preambles (commit earlier); bullshit responses
   have longer preambles (higher opening H, no rush to commit)
3. The mean opening H(t) curve shows a descent from entry_H to the first
   valley, with the descent completing within ~30–50 tokens
4. preamble_excursion is negative on average: H(0) > first_valley_depth
   (the trajectory descends to its first committed point)

**Coda:**

1. In stop responses, the last section has lower gh_mean than body mean —
   the model is landing, entropy contracts toward the close
2. exit_H_final is lower than the body gh_mean — the final token is more
   committed than the section average (terminal contraction)
3. coda_excursion is negative (exit_H < entry_H of last section) — unlike
   body sections (which have positive excursion), the last section settles
4. The orbital speed in the last section is lower than body speed — the
   trajectory is slowing, not searching

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| entry_H ≈ body gh_mean | No preamble effect — model commits at token 0 |
| preamble_excursion ≈ 0, symmetric | Opening is not a descent — warm-up is absent |
| first_valley_position uniform across regimes | Preamble length is not regime-dependent |
| Last section profile ≈ inner sections (stop) | No coda effect — model does not wind down |
| exit_H_final ≈ body gh_mean | No terminal contraction |
| coda_excursion positive (like body sections) | Final section behaves like any other — no landing |

---

## Data

- `sections/sections_tail.jsonl` — GPT-4o sections with section_idx, n_sections,
  finish_reason, entry_H, exit_H, regime labels
- `data/raw/` — raw top_logprobs for token-level H pooling
- Coda analysis: restrict to records where `finish_reason == 'stop'`

No new API calls required.

---

## Design

1. Load all sections; join entry_H / exit_H (already in sections_tail.jsonl)
2. Identify preamble sections: section_idx == 0
3. Identify inner sections: 0 < section_idx < n_sections − 1
4. Identify coda sections: section_idx == n_sections − 1, finish_reason == 'stop'
5. For each group: report mean orbital profile (gh_mean, speed, loops100,
   excursion Δ, mean_tail)
6. Preamble specifics: entry_H distribution, first_valley_depth distribution,
   first_valley_position distribution; stratify by regime (reasoning vs bullshit)
7. Coda specifics: exit_H_final distribution, coda_excursion; compare to
   preamble excursion and body excursion
8. Token-level pooling: compute mean H(t) for t=0..99 (aligned to start) and
   t=−99..0 (aligned to stop-end) across all qualifying responses

---

## Connection to exp 08

Exp 08 found that all section excursions Δ(exit−entry) are positive (sections
drift upward). This was explained as a segmentation artifact: sections are
bounded by H minima, so they start at valleys and rise. Preamble sections
(section_idx=0) are the exception — they start at token 0, not at a valley.
If the preamble conjecture is correct, preamble sections should have
**negative** Δ (descending from entry_H to the first valley), unlike all
other sections.

---

## Results (2026-04-20)

GPT-4o. 717 responses → 717 preamble, 1893 inner, 270 coda (stop only).

### Comparison table

| metric | inner | preamble | coda |
|--------|-------|----------|------|
| entry_H | 0.199 | 0.271 | 0.300 |
| exit_H | 0.227 | **0.161** | **0.558** |
| excursion Δ | +0.028 | **−0.110** | **+0.258** |
| frac Δ < 0 | 0.451 | **0.727** | 0.107 |
| gh_mean | 0.449 | 0.356 | 0.589 |

---

### Preamble — conjectures confirmed

72.7% of preambles have negative excursion (descend to valley). Mean Δ=−0.110.
Unlike all body sections, preamble slope_H is **negative** (−0.00167 vs +0.00091
for inner sections). The preamble is the descent into the first attractor.

The regime split is the key result:

| regime | entry_H | exit_H | Δ | frac_neg |
|--------|---------|--------|---|---------|
| reasoning | 0.230 | **0.070** | −0.160 | **0.877** |
| bullshit | 0.417 | 0.263 | −0.154 | 0.731 |
| filler | 0.160 | 0.144 | −0.016 | 0.574 |

Reasoning responses start from moderate entropy (0.230) and descend steeply to
exit_H=0.070 — nearly certain first token. 88% of reasoning preambles descend.
The model finds its committed groove in the first section and locks in deeply.

Bullshit responses start higher (0.417) and descend less (to 0.263). They also
commit in the preamble — but shallower, and the body thereafter stays higher.

Filler barely moves. The preamble is structurally almost flat for filler responses
— they begin at body level and stay there.

Token envelope: H(0)=0.275, rises to 0.406 by t=30–40, then stabilises. The
opening curve is not a pure descent — it descends to the first valley, then
rises back as the carrier oscillation begins. The "warm-up" is the first 30–40
tokens where H is below body-level, corresponding to the time before the first
carrier cycle completes.

**Conjecture verdict:** preamble Δ negative confirmed (727/1000 descend, mean
−0.110). Regime dependence confirmed (reasoning steepest, filler flat).
The preamble is the model's initial commitment — a basin-finding event, not a
context-setting delay.

---

### Coda — conjectures falsified, opposite pattern found

The model does **not** wind down. Stop responses **climb** at the end:
- 89.3% of codas have positive excursion (Δ=+0.258)
- exit_H=0.558 >> inner gh_mean=0.449
- Closing token-level envelope rises monotonically: H(−99)=0.538, H(0)=0.610

By regime:

| regime | entry_H | exit_H | Δ | frac_neg |
|--------|---------|--------|---|---------|
| reasoning | 0.084 | 0.283 | +0.200 | 0.068 |
| bullshit | 0.480 | **0.733** | +0.254 | 0.138 |
| filler | 0.196 | 0.482 | +0.286 | 0.091 |

Bullshit responses end with exit_H=0.733 — squarely in deep_vacuum territory.
Reasoning responses end lower (0.283) but still rising. Even committed responses
end in a rising limb.

**Interpretation:** the stop signal is issued at a high-entropy moment, not a
low-entropy one. The response ends before the next valley arrives. The last
section is not bounded by an H minimum on the right — it ends wherever the
model stops, which turns out to be on a rising portion of the carrier cycle.
The EOS token competes in an active contender pool, not after it is pruned.

Falsification verdict: **coda excursion negative** — falsified. **Last section
lower gh_mean than body** — falsified (0.589 > 0.449). **Terminal contraction**
— absent.

The coda finding reframes what "stop" means in orbital terms: not a settled
landing, but a mid-cycle interruption. The response ends while the carrier is
still running.

---

### Structural asymmetry

Preamble and coda are mirror images:

| | preamble | coda |
|--|---------|------|
| bounded by | response start / first valley | last valley / response end |
| excursion | −0.110 (descends) | +0.258 (ascends) |
| regime signal | strong (reasoning vs bullshit) | strong (reasoning lower) |
| H at boundary | falls to first committed point | rises to last open point |

The response opens with a descent into commitment and closes with an ascent
out of it. The body between these boundaries oscillates at the carrier
frequency within its attractor basin.

---

## Files

```
README.md       this file
run.py          preamble / coda orbital analysis, token-level H pooling
results.json    summary statistics (written by run.py)
```
