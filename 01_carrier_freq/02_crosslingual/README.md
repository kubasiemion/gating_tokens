# carrier_freq/crosslingual — Carrier frequency across languages

*Started 2026-04-15 · classifier/experiments/carrier_freq/crosslingual/*

---

## Motivation

The carrier frequency experiment confirmed ~3.0 loops/100t as a Language-level
property, suppressed only by wired_tight (absorbing single-shadow state). The
crosslingual experiment (window/02) established that the grooves exist in FR and
DE training data — mean_H ordering is language-invariant — but that h_start
varies by rhetorical convention.

The question here is sharper: is the **carrier frequency itself** invariant
across languages, once section state is controlled?

If the carrier is an ε-machine property of the Language (as conjectured), it
should be the same in French, German, and English at the section-state level.
The state mix may differ — FR spends more tokens in wired_prose early (the
declarative preamble finding) — but within each state the oscillation rate
should be flat.

---

## Working hypothesis

> loops/100t per section state is invariant across EN/FR/DE. Response-level
> averages may differ because the state mix differs by language. State-stratified
> rates do not.

**Corollary:** the rhetorical convention (FR preamble, DE moderate opening, EN
immediate commitment) manifests as a different state-sequence at the start of
a response, not as a change in the carrier rate within any state.

---

## Assumptions

1. GPT-4o is the model throughout — same model, same tokenizer, different
   surface language. This isolates language from model effects.
2. EN responses are reused from `responses_consolidated.jsonl` — no new API
   calls. One response per prompt, selected by longest n_tokens (most
   information for segmentation).
3. FR and DE prompts are translated idiomatically by GPT-4o with an explicit
   instruction to preserve the rhetorical register of the original. Literal
   translation is actively discouraged — the FR preamble is a feature, not a bug.
4. N=1 run per (prompt, language) for the dry check. Can expand to N=3 after
   confirming the signal is present.
5. 50 prompts sampled from labeled records in `responses_consolidated.jsonl`,
   balanced across regimes (~17 reasoning, ~17 bullshit, ~17 filler), filtered
   for n_tokens ≥ 100.
6. max_tokens=500, T=0.7, logprobs=True, top_logprobs=5 — matching the
   consolidated corpus parameters.
7. Trajectory classifier uses GPT-4o k=4 centroids throughout (same state
   space as the carrier_freq experiment).

---

## Design choices

**Why reuse EN responses?** Cost and consistency. The EN responses in the
corpus were generated with the same model and parameters. Generating fresh EN
runs would add noise without adding information for this question.

**Why idiomatic translation?** The FR preamble finding is the most interesting
crosslingual result to date. A literal translation would suppress it. We want
the model to respond to prompts that *sound natural* in each language — so the
rhetorical convention activates as it would in the wild.

**Why 50 prompts?** Enough sections for state-stratified analysis (~200–300
sections per language after segmentation), manageable cost (~100 API calls for
FR+DE responses, ~100 for translations).

**Why N=1 first?** Carrier frequency variance within a state is low (std ~0.9).
A single run per prompt should be sufficient to see the between-language
signal. Expand to N=3 if state cell counts are thin.

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| loops/100t flat across languages within each state | Carrier is language-invariant — confirmed |
| loops/100t varies by language within states | Carrier is language-dependent — hypothesis wrong |
| Response-level averages differ, state-level rates flat | State-mix shift only — rhetorical convention changes entry, not frequency |
| wired_tight suppression weaker in FR/DE | Commitment strength is language-dependent |

---

## Results

*Date: 2026-04-15 · GPT-4o · 50 prompts × 3 languages · 698 sections*

### loops/100t by language — response level

| lang | n_sec | median | mean | std |
|------|-------|--------|------|-----|
| en | 234 | 3.125 | 3.035 | 1.069 |
| fr | 240 | 3.125 | 3.069 | 0.877 |
| de | 224 | 3.057 | 3.066 | 0.923 |

Kruskal-Wallis H=0.047  **p=0.977** — no language effect at response level.

### loops/100t by state × language — KEY TABLE

| state | EN | FR | DE |
|-------|----|----|-----|
| wired_tight | 2.753 | 2.837 | 2.703 |
| wired_prose | 3.333 | 3.191 | 3.196 |
| shallow_vacuum | 3.270 | 3.280 | 3.279 |
| deep_vacuum | 3.030 | 2.500 | 3.875 |

### Within-state language effect

| state | H | p |
|-------|---|---|
| wired_tight | 1.866 | 0.393 |
| wired_prose | 1.786 | 0.410 |
| shallow_vacuum | 0.575 | 0.750 |
| deep_vacuum | 0.413 | 0.520 |

All non-significant. The carrier is flat within every state across languages.

### State mix by language

| state | EN | FR | DE |
|-------|----|----|-----|
| wired_tight | 32.5% | 35.0% | 30.8% |
| wired_prose | 31.2% | **42.9%** | **49.1%** |
| shallow_vacuum | 26.5% | 20.8% | 19.2% |
| deep_vacuum | **9.8%** | 1.2% | 0.9% |

---

## Interpretation

**The carrier is language-invariant.** Response-level p=0.977 — EN, FR, DE
are statistically identical. Within-state rates are flat across languages in
every state (all p > 0.39). The ε-machine transition rate is a property of
the Language independent of surface vocabulary.

**Rhetorical convention manifests as a state-mix shift, not a frequency shift.**
FR and DE spend substantially more time in wired_prose (43% and 49% vs EN 31%)
and almost none in deep_vacuum (1% vs EN 10%). The French declarative preamble
— and German's moderate equivalent — produces more constrained descriptive
prose sections, not more uncommitted searching. The entry point into the
ε-machine differs; the machine's transition rate does not.

**Deep_vacuum near-absent in FR and DE**, mirroring the Flash finding. Three
independent routes to the same absence: distillation (Flash), rhetorical
convention (FR/DE), and prompt structure. The state is real but requires
specific conditions — English mathematical discourse at moderate temperature —
to activate reliably.

**The wired_tight suppression is language-invariant:** 2.70–2.84 across all
three languages, consistent with the GPT-4o monolingual result (2.727) and the
Flash result (2.542). The absorbing-state mechanism is universal.

---

## Flash replication

*Date: 2026-04-15 · Gemini 2.5 Flash · 50 prompts × 3 languages · 717 sections*

Same pipeline, GPT-4o k=4 centroids. Same 48 translated prompts reused from the
GPT-4o harvest — no new translations.

### loops/100t by language — Flash

| lang | n_sec | median | mean |
|------|-------|--------|------|
| en | 237 | 3.077 | 3.005 |
| fr | 231 | 2.857 | 2.805 |
| de | 249 | 2.894 | 2.742 |

Kruskal-Wallis H=10.1  **p=0.006** — language effect present at response level.

### loops/100t by state × language — Flash

| state | EN | FR | DE |
|-------|----|----|-----|
| wired_tight | 2.564 | 2.609 | 2.679 |
| wired_prose | **3.402** | 3.226 | 3.125 |
| shallow_vacuum | **3.226** | **2.778** | **2.941** |
| deep_vacuum | absent | absent | absent |

### Within-state language effect — Flash

| state | H | p |
|-------|---|---|
| wired_tight | 0.635 | 0.728 |
| wired_prose | 8.156 | **0.017** |
| shallow_vacuum | 4.819 | 0.090 |

### State mix by language — Flash

| state | EN | FR | DE |
|-------|----|----|-----|
| wired_tight | 49.8% | 50.6% | 48.6% |
| wired_prose | 36.3% | 39.4% | 36.5% |
| shallow_vacuum | 13.9% | 10.0% | 14.9% |
| deep_vacuum | 0% | 0% | 0% |

### GPT-4o vs Flash delta (medians)

| state | lang | GPT-4o | Flash | delta |
|-------|------|--------|-------|-------|
| wired_tight | en | 2.753 | 2.564 | −0.189 |
| wired_tight | fr | 2.837 | 2.609 | −0.228 |
| wired_tight | de | 2.703 | 2.679 | −0.024 |
| wired_prose | en | 3.333 | 3.402 | +0.069 |
| wired_prose | fr | 3.191 | 3.226 | +0.034 |
| wired_prose | de | 3.196 | 3.125 | −0.071 |
| shallow_vacuum | en | 3.270 | 3.226 | −0.044 |
| shallow_vacuum | fr | 3.280 | 2.778 | **−0.502** |
| shallow_vacuum | de | 3.279 | 2.941 | **−0.338** |

---

## Flash interpretation

**wired_tight confirmed language-invariant** (p=0.728). The absorbing-state
suppression holds across languages in Flash as in GPT-4o. Carrier rate 2.56–2.68,
consistently below GPT-4o (delta −0.02 to −0.23) — consistent with Flash's
stronger locking.

**wired_prose shows a language effect in Flash** (p=0.017) absent in GPT-4o.
EN wired_prose cycles faster (3.40) than FR/DE (3.13–3.23). This is the first
within-state language signal observed. It may reflect Flash's sensitivity to
surface rhetorical structure within the wired_prose state — a state where GPT-4o
is indifferent to language but Flash is not.

**shallow_vacuum drops sharply in Flash for FR/DE** (−0.50 and −0.34 vs GPT-4o).
The "restless vacuum" that cycles faster in Flash's free states (vs GPT-4o) is
language-dependent: the cycling slows in FR and DE. Flash may be partially
stabilised by FR/DE rhetorical structure in the vacuum state — less restless
when operating in a language with stronger conventional scaffolding.

**State mix is flat across languages in Flash** — 49/36/14% in all three. The
GPT-4o rhetorical convention signal (FR/DE shifting toward more wired_prose) is
entirely absent. Flash does not pick up the French declarative preamble convention
or the German moderate opening as a state-mix shift. The linguistic convention
exists in the surface text but does not propagate into Flash's section dynamics
the way it does in GPT-4o.

**Deep_vacuum absent throughout** — consistent with all prior Flash results.

---

## Files

```
README.md                             this file
harvest_crosslingual.py               sample prompts, translate, harvest FR/DE responses (GPT-4o)
harvest_crosslingual_flash.py         harvest Flash responses using same translated prompts
run_crosslingual.py                   segment → classify → loop count per section × language (GPT-4o)
run_crosslingual_flash.py             same pipeline for Flash
responses_crosslingual.jsonl          GPT-4o responses (150 records: 50 × EN/FR/DE)
responses_crosslingual_flash.jsonl    Flash responses (150 records: 50 × EN/FR/DE)
results_crosslingual.jsonl            GPT-4o per-section records (698 sections)
results_crosslingual_flash.jsonl      Flash per-section records (717 sections)
```
