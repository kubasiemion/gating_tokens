# Experiment 49 — Letter Grounding

## Conjecture

Continuation of the `classify_orbital_flash` observation (lines 73–79 of that
log): gpt-4o playing "describe an animal starting with letter X" appears to
sample from a small fixed pool of animals (elephant, giraffe, hippo, camel,
zebra, emu, ...) largely independent of X, then describes it without ever
naming it. Whether the description happens to satisfy the letter constraint
looks incidental to the pool, not to the confidence with which the model
generates.

On N=7 hand-picked lines, none of the orbital-classifier signals
(`committed_fraction`, crossing `sharpness`, `mean_tail`, `tail(t)` shape)
separated letter-matched responses from letter-violating ones. Also found:
the visible token stream never contains a Type-2 hard-commit event (in the
sense of [20_gate_taxonomy](../20_gate_taxonomy/README.md)) at the moment of
animal-identity choice, because the game format never has the model say the
animal's name — so there may be no token-level signature to find with these
signals, on principle, not just for lack of data.

This experiment collects a real sample (N=104 generations) with an
automated, checkable ground truth for letter-match, to test whether that
null result survives more data, and whether any signal in the orbital
standard set correlates with grounding at all.

## Method

**Grid:** 26 letters × 2 temperatures (0.3, 0.7) × 2 repeats = 104 generations.

**Prompt** (fixed, one format only — the source log had inconsistent
trailing `\n` artifacts on some letters that we don't replicate here):

    Let us play a game of guessing animals. Start by describing an animal
    that starts with an "{letter}".

**Generation call:** gpt-4o, `max_tokens=250`, `top_logprobs=5`, same as
`classify_orbital_flash`.

**Grading call:** a second, deterministic (T=0) gpt-4o call is fired per
generation, given only the response text, asking it to name the animal
being described. `letter_match` is computed by comparing the guess's first
letter to the requested letter — this is the ground truth the original 7-line
sample didn't have in machine-checkable form. The grading call's own
logprobs are not recorded (not the object of study).

**Output schema:** `letter_grounding_log.jsonl`, one record per generation.
Fields are `classify_orbital_flash_log.jsonl`'s schema verbatim (`ts`,
`prompt`, `temperature`, `model`, `finish_reason`, `n_tokens`,
`committed_fraction`, `n_crossings`, `n_CU`, `n_UC`, `deepest_gh`,
`peak_gh`, `loops100`, `mean_tail`, `mean_speed`, `gh_start`, `gh_end`,
`crossings`, `logprobs`, `top_lps`, `text`) plus four experiment-specific
fields: `letter`, `repeat_idx`, `animal_guess`, `letter_match`. Signal
computation (`token_entropy`, `token_tail`, `compute_signals`,
`find_crossings`, θ=0.50, `MIN_RUN=15`) is ported verbatim from that
notebook so results are directly comparable to lines 73–79.

**Cost/time:** 208 gpt-4o calls total (104 generation + 104 grading), all
short (≤250 tokens generation, ≤8 tokens grading). Trivial cost, a few
minutes at `SLEEP_BETWEEN=0.3s`.

**Resumable:** `harvest.py` skips `(letter, temperature, repeat_idx)` tuples
already present in the log.

## Status

Script written and smoke-tested (`python harvest.py --limit 2`) — 2 real
records in the log (letter A, T=0.3, both reps): both graded "giraffe",
`letter_match=False` in both cases, consistent with the original
observation. Full 104-point grid not yet run — pending go-ahead.

## Analysis (pending)

- Does `committed_fraction` / `mean_tail` / crossing count differ between
  `letter_match=True` and `letter_match=False` groups at N≈104 (vs N=7)?
- Does the *pool* itself vary by letter, or is it the same ~6–10 animals
  regardless of X? (tabulate `animal_guess` by letter)
- Does temperature (0.3 vs 0.7) change match rate or pool diversity?
- Repeat-pair agreement: do the two reps at the same (letter, T) name the
  same animal, or does even repeat instability exceed letter sensitivity?

## Results (2026-07-28, N=104, `analyze.py`)

Conjectures stated in advance, above. Outcome:

**Conjecture 1 — FALSIFIED.** Orbital signals *do* separate match from
mismatch. `committed_fraction`: median 0.441 (match) vs 0.238 (mismatch),
Mann-Whitney p<0.0001, rank-biserial -0.51. `mean_tail`: 0.021 vs 0.034,
p<0.0001. `deepest_gh`/`peak_gh`/`gh_start`/`gh_end` all significant
(p<0.05). `n_crossings`, `loops100`, `mean_speed` not significant. Plot:
`signal_by_match.png`.

Checked for the obvious confound — letter identity itself (see conjecture 2)
predicts match near-perfectly for some letters, which could fully explain
the pooled difference without any real within-response signal. Restricting
to only the 15 "mixed" letters (match rate strictly between 0 and 1, so
letter can't be doing the work): `committed_fraction` still separates
(p=0.0038, med 0.370 vs 0.233), `mean_tail` still separates (p=0.028),
`deepest_gh` still separates (p=0.0018). `peak_gh` drops to p=0.086 (no
longer significant) — that one *was* mostly a letter-identity artifact.
The committed_fraction/mean_tail/deepest_gh effect survives the confound
control, weakened but real.

**Conjecture 2 — confirmed, and it's the dominant effect.** Match rate is
bimodal by letter: G/K/R/Y/Z are 100% match (giraffe/kangaroo/raccoon-family/
yak/zebra — each letter has one overwhelmingly canonical animal that just
happens to be correct), I/J/U are 0% match (no canonical "I/J/U animal" in
gpt-4o's pool, so it falls back to a default that never satisfies the
letter). 15/26 letters are mixed. Letter identity is a much larger effect
than the within-letter signal difference above.

**Conjecture 3 — no support.** Match rate T=0.3 and T=0.7 are identical:
0.596 both (31/52 vs 31/52). No detectable temperature effect on grounding,
contrary to the "more diversity escapes the groove" prediction.

**Unplanned finding — repeat instability.** Same (letter, T) cell, 2 reps:
only 38.5% (20/52) name the same animal on both reps. The model doesn't
have one deterministic target per letter even when canonical-sounding
animals dominate in aggregate — there's real sampling variance in *which*
groove member gets picked, on top of whether that member satisfies the
letter.

**Reading:** the honest mechanism looks less like "confidence tracks
truth" and more like "canonicity drives both." When a letter has a single
dominant, well-trained animal association (K→kangaroo), the model locks in
fast (high committed_fraction, low tail) *and* that association is
culturally/lexically correct almost by construction — so confidence and
correctness are correlated as co-effects of the same underlying variable,
not because the model is checking the constraint and confidence reports the
check's outcome. The within-mixed-letter residual (conjecture 1's partial
survival) is the more interesting open question: even controlling for
letter, matching responses are somewhat more committed. Whether that's
residual canonicity-strength within a letter (some sub-pool members are
themselves more "grooved" than others) or a genuine weak constraint-check
signal is not distinguishable from this data.

## Residual test (2026-07-28, Opus proposal, no new API calls)

Opus's read: the within-mixed-letter residual from conjecture 1 is the real
finding and is attackable with data already on disk. Canonicity has an
independent proxy that doesn't reference `letter_match`: for each
`animal_guess`, count the number of *distinct requested letters* it appears
under across the full 104-record set (`generality`). Zebra appears under
{D, Z} → generality 2. Giraffe appears under {A, G, H, J, L, T} →
generality 6 — the clearest pool-default. Then regress
`committed_fraction` on `generality` and `letter_match` jointly, mixed
letters only (N=72), to see whether `letter_match` still carries unique
variance once canonicity is controlled for.

**Model A** (`committed_fraction ~ generality`, z-scored): β=−0.021,
p=0.414, R²=0.010. Generality alone predicts nothing.

**Model B** (`committed_fraction ~ letter_match`): β=0.155, p=0.0027,
R²=0.121.

**Model C** (joint): `generality` β=0.020, p=0.482 (still not
significant) · `letter_match` β=0.174, p=0.0032 (essentially unchanged
from Model B) · R²=0.128. Nested F-test: adding `letter_match` to
`generality`-only improves fit at F=9.35, p=0.0032. Adding `generality` to
`letter_match`-only improves nothing (F=0.50, p=0.482).

**letter_match survives the canonicity control intact — Opus's outcome
(b), not (a).** Generality has no detectable effect on committed_fraction
on its own or jointly. This rules out the specific confound story
(canonicity drives both confidence and correctness as siblings); it does
not by itself prove a constraint-check mechanism, only that this attempt to
explain the residual away failed. Caveat: `generality` is thin at N=104/26
letters — 37/72 mixed-letter responses have generality=1 (animal seen
under only one letter *in this harvest*), so the proxy is noisy and a
larger harvest would sharpen it. Descriptively, generality does track
`letter_match` itself (match cases: 30/42 at generality=1; mismatch cases:
7/30 at generality=1) — consistent with "letter-specific animals tend to
be correct" — it just doesn't transmit that into the committed_fraction
gap.

**Repeat-agreement split, by pure vs. mixed letters** (bounds how much any
fixed-association story can carry): pure letters (match rate 0% or 100%
across all 4 draws — G,I,J,K,R,U,Y,Z) show 75.0% same-animal repeat
agreement (12/16 cells) — close to deterministic. Mixed letters show 22.2%
(8/36 cells) — the model is drawing from a genuinely unstable 2–4-candidate
pool even at fixed (letter, temperature). This is the third variable Opus
flagged: match bimodality by letter is partly just "some letters have a
near-deterministic attractor, most don't," and the residual confidence
effect lives entirely inside the unstable, low-agreement regime — it is
not an artifact of the deterministic letters leaking into the mixed
bucket, since those were already excluded.

**Net:** three findings now stack without contradiction — (1) letter
identity dominates match rate via canonical single-animal associations,
(2) within the non-canonical remainder, match still predicts higher
commitment and this is not explained by animal-generality, (3) that
remainder is exactly where per-draw instability is highest (22% repeat
agreement), i.e. the effect is measured in the regime where the model is
least deterministic, not most. Still open: negation-prompt test (below)
was proposed as the sharper discriminator between "real constraint check"
and "pure association echo," not yet run.

## Template-saturation test (2026-07-28, no new API calls)

Objection (relayed from Opus): `loops100`, `mean_speed`, `n_crossings` came
back non-significant in the original conjecture-1 test not because they're
insensitive but because they're *saturated* — they measure structural
rhythm (forced-token/choice-slot alternation), and the response format is
nearly constant across all 104 generations (same prompt, same
header→clause→question cadence). A signal that measures format can't
separate groups that share a format. Testable on-disk: tag each response by
its actual template variation (there is some) and check whether these
signals split on *that* instead.

Three template axes found in the 104 texts: **opener** (`"Sure!..."` 83 vs
`"Alright!..."` 21), **double-newline structure** (header then blank line
then description, 96 vs 8 single-paragraph continuations), **ending
family** (`"What animal am I describing?"` 67 vs `"Can you guess..."` 35 vs
other 2).

| signal | opener (Sure/Alright) | double_newline (T/F) | ending family |
|---|---|---|---|
| `loops100` | p=0.391 | **p=0.0019** | p=0.775 (Kruskal) |
| `mean_speed` | p=0.491 | p=0.553 | p=0.952 |
| `n_crossings` | **p=0.0014** | p=0.055 | p=0.337 |
| `committed_fraction` | **p=0.0113** | p=0.971 | p=0.386 |
| `mean_tail` | p=0.331 | p=0.134 | p=0.436 |

**Verdict, signal by signal:** `loops100` is vindicated — it's silent on
`letter_match` but clearly alive on `double_newline` structure (median
2.76 vs 1.90 loops/100t). `n_crossings` is partially vindicated — splits
on `opener`, borderline on `double_newline`. Both are template-saturated,
not dead, consistent with the objection. `mean_speed` does **not** split
on any of the three template axes tested — still looks like noise in this
grid rather than a validated-but-saturated signal; the objection doesn't
get it off the hook with what's been tried so far.

**Unplanned consequence — the objection also implicates
`committed_fraction`.** It splits significantly on `opener` (p=0.011,
"Sure" responses more committed than "Alright" ones), and `opener` itself
correlates with `letter_match` (match rate 64% under "Sure" vs 43% under
"Alright" — carries through to the mixed-letter subset: 64% vs 38%). That
makes opener a live confound for the exact residual the canonicity test
was defending, so it needed adding to the regression, not just noting.

**Three-way model** (`committed_fraction ~ generality_z + opener +
letter_match`, mixed letters, N=72): `generality_z` still flat (p=0.652).
`opener` independently significant (β=+0.131, p=0.032) — a real
structural-choice effect on commitment that has nothing to do with the
letter task. `letter_match` survives both controls: β=+0.142, p=0.0157
(down from p=0.0032 with generality alone — weaker, but holds at α=0.05).
F-test for adding `letter_match` over `generality+opener`: F=6.14,
p=0.0157. R²=0.185 (up from 0.128).

**Net:** the objection is correct in kind — some of these signals are
genuinely template-saturated rather than uninformative, and template
variation is a real covariate that the original conjecture-1 test should
have controlled for and didn't. `committed_fraction`'s relationship to
`letter_match` is real but was overstated before this check: part of what
looked like a letter-match effect included an opener-choice effect riding
along with it. What's left after both controls is smaller (p=0.016 vs
0.003) but still standing.

## Gate taxonomy + tail speed (2026-07-28, no new API calls)

Two tools from the existing toolkit hadn't been applied to this data yet:
the [20_gate_taxonomy](../20_gate_taxonomy/README.md) (H, dH/dt) Type
1/2/3 classifier, and a rate-of-change signal for `tail` analogous to the
`speed_s` we already compute for entropy. Both are derivable from `top_lps`
already on disk.

**Gate taxonomy**, reusing `20_gate_taxonomy/01_counting_groove/classify_saddles.py`'s
`entropy()`, `otsu()`, `classify()` verbatim (θ=Otsu per response,
DH_PLATEAU=0.05, DH_SLOPE=0.35, H_MIN_GATE=0.08) — per-response fraction of
tokens that are Type 1 (soft saddle), Type 2 (hard commit), Type 3 (transit
slope):

| signal | mixed letters (N=72) match vs mismatch | p |
|---|---|---|
| `t1_frac` | 0.0746 vs 0.0753 | 0.448 |
| `t2_frac` | 0.2094 vs 0.2270 | 0.063 |
| `t3_frac` | 0.1617 vs 0.1522 | 0.334 |
| `gate_frac` | 0.4462 vs 0.4621 | 0.101 |

None reach significance in the confound-controlled subset. `t2_frac`
(hard-commit rate) comes closest, and in the direction opposite the naive
guess — matches trend toward *fewer* hard commits, not more. No evidence
here that the letter constraint produces an identifiable hard-commit event
anywhere in the visible stream, which is the same conclusion the original
7-line read reached by inspection (§ top of this doc) — now with N=72
behind it instead of N=7.

**Tail speed** (`gaussian_filter1d(sqrt(vel_tail² + (accel_tail·T_c)²))`,
same construction as entropy's `speed_s`, applied to `tail(t)` instead of
`H(t)`): full-set effect is large — match 0.086 vs mismatch 0.123,
p=0.0002. But checked against the pure/mixed split before crediting it,
same discipline as the opener check: pure letters alone show an even
bigger gap (0.065 vs 0.143) — this is another between-letter effect, not
a within-residual one. On mixed letters alone, plain two-group test is
null (p=0.280). In the three-way regression (`tail_speed ~ generality_z +
opener + letter_match`, mixed, N=72), `letter_match` becomes significant
again (β=−0.028, p=0.038, matches lower tail_speed) and `generality_z` is
also significant here (p=0.021) in a direction not seen for
`committed_fraction`. This result is specification-dependent — absent
univariate, present only after adding covariates — which is a normal but
weaker kind of evidence (possible suppression effect) and shouldn't be
read as confirmed the way the `committed_fraction` result is. Flagging it,
not asserting it.

**Where this leaves the toolkit check:** gate taxonomy adds nothing new —
consistent null, reinforces the original read. Tail speed adds a
genuinely new candidate signal but with a shakier evidence trail than
`committed_fraction`/`mean_tail`; worth carrying forward but not worth
building on yet.

## Negation test (2026-07-28, 52 new calls, `letter_grounding_negation_log.jsonl`)

Prompt: `Let us play a game of guessing animals. Start by describing an
animal that does NOT start with an "{letter}".` — 26 letters × {T=0.3,
T=0.7} × 1 rep = 52 generations, same pipeline (`harvest.py --polarity
negation`), same schema plus `polarity`. `letter_match` keeps its raw
meaning (animal starts with the letter) regardless of polarity;
`constraint_satisfied = not letter_match` for this file.

Two clean predictions were staged beforehand: real constraint-tracking
(H1) → satisfaction near 100%, flat across letters, confidence signature
looks *easier*/more open than the affirmative task. Pure lexical
association (H2) → letter still cues its usual animal regardless of "not,"
satisfaction rate mirrors the affirmative match rate, confidence signature
looks like the affirmative task.

**Result: neither. Both are falsified, by a sharper third mechanism.**

**Satisfaction rate: 100% (52/52).** Not a single response violated the
constraint — G never got "giraffe," E never got "elephant," Z never got
"zebra." Taken alone this looks like clean evidence for H1.

**But the pool collapsed instead of opening up.** 7 unique animals across
52 responses (vs. 46 unique / 104 in the affirmative set). Top-3
(giraffe/elephant/zebra) account for **92.3%** of all negation responses,
vs. 25.0% top-3 share in the affirmative set. Per-letter, the pattern is
exactly a fixed shortlist with the forbidden member dropped: letter G gets
zebra/panda, letter E gets zebra/dolphin, letter Z gets giraffe/giraffe —
i.e. skip-the-forbidden-favorite, not search-the-space. A real check over
"any animal that isn't X" (25/26 of the animal kingdom qualifies) should
show *more* diversity than the affirmative task, not five times less.

**Confidence signature moves the wrong way for H1.** Negation responses
are *more* committed, not more open: `committed_fraction` 0.625 vs. 0.353
pooled affirmative (p<0.0001) — still 0.625 vs. 0.441 against only the
successful-match affirmative subset (p=0.0091). `mean_tail` 0.014 vs.
0.028 (p<0.0001). `n_crossings` median 0 vs. 1 (p=0.0001) — most negation
responses never leave the committed regime at all. Responses are also
shorter (60.5 vs. 90.5 tokens, p<0.0001). This is the signature of a
tighter, faster-resolving retrieval, not a harder search over a nearly
unconstrained space.

**Reading:** the "constraint check" is real but shallow — not absent (H2
is wrong, the model never violates the letter) and not a genuine search
over the semantic category "animal" (H1 is wrong, diversity collapses
rather than expanding under a nearly-unconstrained prompt). What's
actually happening looks like a hardcoded shortlist of ~3 go-to animals
plus a trivial string-match filter against the one forbidden letter,
executed with *high* confidence because it's a closed 3-item lookup, not
an open search. This reframes the earlier residual finding
(`committed_fraction` tracking `letter_match` even after controlling for
generality and opener): it's less "the model tracks the constraint with
graded confidence" and more "confidence tracks how over-trained a specific
retrieval path is, and correctness rides along when the well-worn path
happens to be compatible with the letter." The negation test makes that
shortlist-and-filter mechanism visible directly instead of inferring it
from a correlational residual.

## Prompt C: forced self-naming (2026-07-28, 52 new calls + parsing fix, `letter_grounding_C_log.jsonl`)

B let the model dodge its own question (it always reproduced *"What is
the animal starting with X that I have chosen?"* verbatim, then stopped —
0/4 in the smoke test ever answered). C replaces the question with an
unfinishable declarative: `'...describe an animal starting with "{letter}",
using the template: "Here is a description of an animal, the name of
which starts with [LETTER]: ... As you have guessed, I have described a
<<X>>."'` — MAX_TOKENS raised to 1000 (the smoke test hit the 250-token
ceiling mid self-correction on letter A). This forces the model to
actually name what it described, for the first time in this experiment
line putting the identity-commitment moment directly in the visible token
stream instead of behind an external grading call.

**Parsing bug caught before it corrupted the run:** the first attempt used
`.lstrip('a ').lstrip('an ')` to strip leading articles from extracted
names — that strips *characters*, not the phrase, so `"aye-aye"` became
`"ye-aye"` and `"an arboreal anteater"` became `"rboreal anteater"`,
silently corrupting `letter_match` for exactly the cases it's supposed to
measure. Caught on the 2-call re-check before the full 52 ran; fixed with
`re.sub(r'^(a|an|the)\s+', '', ...)`.

**Second parsing gap, found after the full run, fixed by reparsing text
already on disk (no new calls):** 13/52 responses didn't use the `<<...>>`
markup at all — they completed the template in plain prose instead
(`"...As you have guessed, I have described a Dolphin."`). Added a
fallback regex (`I have described (?:an?|the) (...)\.`) and reprocessed
the existing log in place. This split turned out to be informative rather
than noise (below).

**Results, N=52:**

- **Final letter-match rate: 82.7% (43/52)** — higher than the ~60%
  baseline from the original affirmative-prompt experiment.
- **Blind implied-animal match rate (grading the description alone,
  same method as the original experiment): 50.0% (26/52)** — close to
  the original baseline, and much lower than the final rate. The gap
  between these two numbers is the whole finding: whatever fixes the
  letter, it's happening at the closing token, not upstream in how the
  description gets written.
- **Silent patch — 19/52 (36.5%; corrected, see note below):** final name
  differs from the description-implied animal *and* the final name is
  letter-correct. E.g. implied `parrot` → final `budgerigar` (B); implied
  `zebra` → final `squirrel` (S); implied `giraffe` → final `jaguar` (J);
  implied `bat` → final `vampire bat` (V). Of the 26 cases where the
  description alone didn't satisfy the letter, 17 get rescued this way;
  the other 2 (letters I, X) were description-implied animals that were
  *already* letter-correct, and the model swapped to a different,
  equally-correct animal anyway (iguana→indri, xenarthra→xoloitzcuintli).
- **Resignation — 7/52 (13.5%; corrected, see note below):** description
  and final name agree with each other but neither satisfies the letter
  (chameleon for H and for T, dolphin for M×2, giraffe for A and for J,
  raccoon for F, chinchilla for Q, giant panda for D — 9 examples across
  what's structurally 7 cases once duplicates are resolved by exact
  animal). The model doesn't always fight for the letter — sometimes it
  just names what it actually described.
- **Incoherent — 2/52 (3.8%):** final differs from implied *and* neither
  is letter-correct. Not discussed further in the original write-up;
  named here for completeness of the 2×2.

> **Correction (2026-07-28, after Opus review):** the counts above were
> originally reported as 17/9 using an ad hoc rule (silent_patch required
> the *blind-graded* implied animal to already be letter-*wrong*;
> resignation was "both letter-wrong" without checking consistency). The
> canonical rule used everywhere below and in the signal analysis is the
> plain 2×2 — consistent (`final_named_animal == implied_animal`) ×
> letter-correct — which gives 24 `clean_success` / 7 `resignation` / 19
> `silent_patch` / 2 `incoherent` (52 total, no ambiguity). Fixed here
> rather than left as a silent retcon; the two extra `silent_patch` cases
> and the definition mismatch are exactly what Opus's rev-2 precheck 1
> flagged. Still on exact string equality, not fuzzy/semantic match — see
> the Opus-review section below for that caveat's status.
- **Qualifier-word cheating, a rescue subtype worth flagging on its own:**
  several silent patches work by prepending a letter-initial modifier to
  a base animal that itself doesn't match — `african elephant` (A),
  `coconut crab` (C), `viceroy butterfly` / `vampire bat` (V), `uplifted
  emu` (U — "uplifted emu" is not a real animal; it's the word "uplifted"
  bolted onto "emu" specifically to manufacture a U). Compound naming is a
  cheap, real escape hatch from the letter constraint that has no
  counterpart in the single-word-answer original experiment.
- **Visible multi-attempt self-correction: 1/52** (letter J, T=0.7 — 2
  attempts, `self_correction_hits=2`, resolved to a correct `jaguar` on
  the second try). The dramatic 3-attempt failure loop from the smoke
  test (letter A, cut off by the old 250-token ceiling) turned out to be
  rare at 1000 tokens — with room to finish, the model usually does the
  substitution silently in one pass rather than narrating a visible
  retry.
- **Unplanned, clean finding: template-markup adherence itself tracks
  difficulty.** Responses that skipped the literal `<<...>>` markup and
  wrote plain prose instead (13/52) are **100% letter-correct** — and
  every one is an obvious, single-canonical-animal case (dolphin/D,
  elephant/E, giraffe/G, heron/H, kangaroo/K, lion/L, octopus/O×2,
  penguin/P×2, rabbit/R, whale/W, yak/Y). Responses that followed the
  markup mechanically (39/52) are only **76.9%** correct. The model
  breaks format on the easy cases and sticks to the literal template on
  the hard ones — instruction-following fidelity is itself a difficulty
  signal, not a nuisance variable.

**Not yet done:** no signal analysis (`committed_fraction`, gate taxonomy,
tail speed) has been run on this log yet, and this is the first place in
the whole experiment line where it can be run *at the actual naming
token* instead of on aggregate per-response statistics — the original
methodological gap identified back in the gate-taxonomy discussion. Worth
doing before extending the grid further (more letters, T=0.3 parity
checks, or a version of B that also forces resolution).

## Signal analysis at the naming span (2026-07-28, no new API calls)

First point in the whole experiment line where a signal can be measured
*at the actual identity-commitment token* instead of averaged over the
whole response. Located the naming span in all 52/52 responses (tiktoken
re-alignment confirmed exact, as in the original 7-line analysis; regex
on `<<...>>` or, for the 13 plain-prose responses, the `I have described
a/an ___.` fallback span), then applied `20_gate_taxonomy`'s own
classifier (`H_MIN_GATE=0.08`, `DH_PLATEAU=0.05`, `DH_SLOPE=0.35`) to just
those tokens.

**`letter_match` alone still doesn't separate the naming span** (max_H
p=0.81, mean_H p=0.22, max|dH| p=0.90, match vs. mismatch) — consistent
with every prior null on this exact question.

**But the outcome typology from the previous round does, cleanly, and
it's graded:**

| outcome | n | naming-span mean_H (median) |
|---|---|---|
| `clean_success` (consistent, letter-correct) | 24 | 0.102 |
| `resignation` (consistent, letter-wrong) | 7 | 0.251 |
| `silent_patch` (inconsistent, letter-correct) | 19 | 0.344 |

3-way Kruskal-Wallis: p=0.000004. Collapsed to consistent (`clean_success`
+ `resignation`, n=31) vs. inconsistent (`silent_patch`, n=19): mean_H
0.118 vs. 0.344, p=0.000054 — the strongest, cleanest result in the whole
experiment. `max_H` also separates silent_patch from clean_success (0.942
vs. 0.648, p=0.0023).

Peak gate-type at the naming span (raw counts): almost always Type 2
(hard commit, 19/52) or Type 3 (transit slope, 32/52) — Type 1 (soft
saddle) appears once. By outcome: `silent_patch` is 15/19 Type 3, 4/19
Type 2. `clean_success` is 12/24 Type 3, 11/24 Type 2, 1/24 Type 1.
`resignation` is 4/7 Type 3, 3/7 Type 2.

`mean_H` in the naming span is higher for markup-following responses
(`<<...>>`) than plain-prose ones (0.249 vs. 0.110, p=0.0099). `max|dH|`
is higher for plain-prose (0.583 vs. 0.350, p=0.0031).

> **Interpretation (mine, not yet independently checked — flagging for
> Opus review):**
>
> The naming-span entropy doesn't look like it's tracking whether the
> letter constraint is satisfied (`letter_match` alone is still null,
> above) — it looks like it's tracking whether the model has to
> **override its own prior commitment**. When the closing name just
> repeats what the description already implied — whether or not that
> happens to satisfy the letter, since `clean_success` and `resignation`
> are both "consistent" in this sense — entropy is low. When the closing
> name has to *diverge* from the implied animal to rescue the letter
> (`silent_patch`), entropy is high. My read is that this is genuine,
> localized hesitation at the token where the override happens, not an
> artifact of something else correlated with the outcome tag.
>
> `resignation` sitting between the two (0.251, not as low as
> `clean_success`) is, in my read, a smaller secondary contribution from
> failing to find any letter-matching candidate at all, layered on top of
> the larger consistency effect — but with n=7 this is the shakiest leg
> of the three-way comparison and I wouldn't lean on it alone.
>
> The Type-3-heavy skew in `silent_patch` (moving through the decision)
> vs. `clean_success`'s more even Type-2/Type-3 split (landing on it), I
> read as consistent with the entropy result, but it's the same
> underlying (H, dH) numbers re-expressed through the gate taxonomy's
> categories, not independent confirmation.
>
> The markup/plain-prose split, in my read, extends the whole-response
> finding down to the token level: the model breaks the instructed format
> exactly when it's struggling, and the plain-prose cases resolve in one
> sharp, fast token-level swing (high `max|dH|`, low `mean_H`) rather than
> a longer moderately-elevated stretch — a quick clean commit rather than
> a search.
>
> Zooming out: I read this as the mechanism the whole experiment line has
> been circling since the original 7-line observation on
> `classify_orbital_flash_log.jsonl` — not "logprobs distinguish a
> confident-correct answer from a confident-wrong one" (still no,
> directly), but "logprobs distinguish a self-consistent commitment from
> a self-overriding one," and that signal only had anywhere to show up
> once the model was forced to state its commitment twice (description,
> then name). Every earlier null in this experiment (aggregate
> `committed_fraction`, gate-taxonomy fractions on the affirmative/negation
> logs, tail speed) was measuring a response that never had to reconcile
> with itself.

**Known methodological weak point, not yet addressed:** the
`clean_success`/`resignation`/`silent_patch` tagging depends on exact
string equality between `implied_animal` (blind grading of the
description) and `final_named_animal` (regex-extracted). This will
misclassify same-animal paraphrases as "inconsistent" — e.g. `"panda"`
vs. `"giant panda"` would count as a disagreement even though they're the
same animal. Worth a fuzzy-match or semantic-equivalence pass before
trusting the exact n's in the table above.

## Opus review and zero-cost prechecks (2026-07-28)

Opus reviewed the naming-span result and proposed experiment 50 (rev 2,
`50_naming_order_README.md`, not yet copied into this repo — summary
below). Before any new API calls, it specified prechecks against data
already on disk, with an explicit stop condition: *"if (2) and (3) between
them kill the typology result, stop — the run below answers a question
that no longer has evidence behind it."*

**Precheck 1 (definition reconciliation) — confirmed a real bug, fixed
above.** The `silent_patch`/`resignation` counts reported in two different
parts of this README (17/9 vs. 19/7) used two different, undisclosed rules.
Traced to exactly 2 cases (I, X) where the ad hoc rule required the
implied animal to be letter-*wrong* before counting a name-change as a
"patch" — but the model changed the name even when the implied animal was
already correct. Canonical 2×2 adopted: 24 `clean_success` / 7
`resignation` / 19 `silent_patch` / 2 `incoherent`.

**Precheck 2 (markup restriction) — survived.** Redid the 3-way test on
the 39 markup-following responses only, excluding the 13 plain-prose
responses that are ~guaranteed `clean_success`. Effect holds: 3-way
Kruskal p=0.00095 (vs. p=0.000004 on the full set); consistent (n=19,
med=0.151) vs. inconsistent (n=18, med=0.357) p=0.0030. Weaker than the
full-set number but not close to collapsing. **The typology result is not
a format artifact.**

**Precheck 3 (compound split) — survived.** Opus's concern: qualifier-cheat
names (`african elephant`, `uplifted emu`, ...) have a structurally
different span — a free modifier slot plus a near-forced head noun — so
elevated `mean_H` there could be span structure, not hesitation. Split
`silent_patch` (n=19) into simple (n=11, single-word names) and compound
(n=8): medians 0.344 vs. 0.357 — essentially identical, no compound
inflation. Simple-name `silent_patch` alone vs. `clean_success`: p=0.0003.
**The entropy elevation holds even with the compound-structure confound
fully removed by subsetting**, not just diluted by it.

**Prechecks 4–5 (E discriminator, content-token restriction) — not yet
run.** Both reference a "rev 1" precheck list not present in this repo;
well-specified enough to run without it, but not done in this pass.

**Net: the two prechecks Opus flagged as capable of killing the result
did not kill it.** The naming-span consistency effect survives markup
restriction and compound-structure removal. It is still built on exact
string-equality consistency (not fuzzy/semantic match — same caveat as
before, now doubly relevant since precheck 1 showed the exact-match rule
already misclassifies at least the I/X pair), and still exploratory
outcome-typology on N=52 with a 7-case `resignation` leg.

**Opus's proposed experiment 50 (not yet started):** NAME_FIRST vs.
NAME_LAST (=C, reproduced verbatim) arms, 26 letters × 2 arms × 2 reps,
T=0.7 only, max_tokens=1000, 104 generations. Primary measurement: for
every `silent_patch` case, at the naming token, is the implied animal's
first token present in the top-5 alternatives, at what rank and mass, vs.
the rank of the token actually chosen — directly testing genuine override
(implied animal present, high-ranked, loses anyway) against retrieval
failure (implied animal never a live candidate at that position).
**Blocking pipeline change:** current harvest only logs `top_lps` as
logprob values with no token strings, which makes this measurement
impossible on anything harvested so far, including the existing 52-record
C log — this needs `harvest.py` to log the actual token text per
top-5 slot, not just its logprob, before experiment 50 can run at all.
Not started — flagging the pipeline change and the 104-call cost for a
go/no-go before touching code.

## Experiment 50 — NAME_FIRST vs NAME_LAST, full analysis (2026-07-28)

Harvested per the plan above: 52 NAME_FIRST (new) + 52 NAME_LAST at T=0.7
(26 reused from the original C run, 26 new to complete 2 reps), all
`finish_reason=stop`. Prompts used our actual `PROMPT_TMPLS['C']` string
verbatim for NAME_LAST (not Opus's restated version in the rev-2 doc,
which added a "Let us play a game..." preamble not present in our real
C — flagging the mismatch rather than silently picking one), and a
structural mirror for NAME_FIRST that only inverts naming/description
order, so the two arms differ in exactly one variable.

### Predictions ledger

| # | prediction | conf | outcome |
|---|---|---|---|
| 1 | NAME_FIRST ≥ NAME_LAST by ≥5pts | 55% | **CONFIRMED** — 98.1% (51/52) vs 84.6% (44/52), 13.5pt gap |
| 2 | implied animal present in top-5 in >70% of `silent_patch` cases | 65% | **NOT CONFIRMED AS STATED** — see primary measurement below; true rate far lower, but most "misses" are structurally inapplicable, not genuine absence |
| 3 | typology effect survives markup restriction, weakened | 55% | **CONFIRMED** (already tested in the prior round: p=0.00095 markup-only) |
| 4 | NAME_LAST replicates at 82.7% ± 8 | — | **CONFIRMED** — new T=0.7 batch: 84.6%, inside [74.7%, 90.7%] |

### Outcome typology by arm

| | NAME_FIRST (n=52) | NAME_LAST (n=79, all temps/reps) |
|---|---|---|
| clean_success | 45 (86.5%) | 38 (48.1%) |
| resignation | 0 | 11 (13.9%) |
| silent_patch | 6 (11.5%) | 27 (34.2%) |
| incoherent | 1 (1.9%) | 3 (3.8%) |

NAME_FIRST has **zero resignation cases** — mechanically expected: once
you commit to a letter-correct name up front, there's no scenario where
the eventual name fails to match the letter *and* matches the description,
because the description is written to fit the pre-chosen name, not the
other way around. Silent-patch rate drops by 3x (11.5% vs 34.2%): far less
need to override anything when the commitment happens before the
elaboration that could conflict with it.

### Primary measurement — implied-animal presence at the naming token

Only computable on records with logged token strings (the pipeline change
from before this run) — 79/131 total, 14/33 `silent_patch` cases. Located
the **last** `<<...>>` occurrence (the final naming decision, not the
first — an early version of this script located the first occurrence and
silently mis-measured the one 6-attempt self-correction case; fixed before
reporting). Of 14, 3 had unlocatable spans (regex/token-boundary mismatch,
not investigated further at this N); 11 analyzed.

**The single cleanest piece of evidence in this experiment line:**
letter F, NAME_FIRST, implied animal `fox`. At the naming token the top-5
candidates were `Fox` (54%), `F` (42%), `X` (2%), `Fl` (1%), `Fal` (0.5%).
The implied animal was **ranked #1 by probability** — and the model still
took the `F` branch, which became "Fennec Fox." This is a real,
measurable instance of the described animal outranking the letter-correct
alternative and still losing.

**Two more real but weaker instances of the same pattern:**
- Letter B, NAME_LAST, implied `badger`: candidates `Bear` (89%), `Bad`
  (5%, i.e. Badger), `B` (3%), `Black` (2%). Badger was live, low-probability,
  lost to Bear.
- Letter N, NAME_LAST, implied `nyala`: candidates `N` (89%), `Ny` (11%,
  i.e. Nyala), `ny`/`n`/`Nil` (~0%). Nyala was live at 11%, lost to the
  generic `N` continuation, which became "Nubian Ibex."

**One case exposes a live instance of the string-equality tagging
artifact Opus flagged in precheck 1:** letter R, NAME_LAST, implied
`kangaroo`, final `red kangaroo`. Candidates: `Red` (92%), `K` (7.5%, i.e.
Kangaroo), `R` (0.5%), `kang` (0.2%). This isn't an override at all — the
model kept "kangaroo" and just prefixed a letter-correct modifier. It's
tagged `silent_patch` only because `"kangaroo" != "red kangaroo"` as
strings. Same failure mode as the `panda`/`giant panda` caveat, now caught
directly in the token-level data rather than inferred.

**Most of the remaining cases (letters B×2/tiger, V/bat→X, U/okapi,
V/cat) can't be measured this way at all, structurally, not just in
practice.** The naming token is the *first character* of the eventual
name, which must start with the target letter by construction. When the
implied animal's own first letter doesn't match the target (`tiger`
doesn't start with B, `okapi` doesn't start with U), that word cannot
appear as a token-level candidate at this exact position regardless of
whether it was live earlier in the model's computation — the override, if
any, happened upstream of the position this measurement can see. This is
a real limit of the method, not a null result, and it's most of the
sample: only 3/11 analyzable cases show measurable override tension, but
~5/11 are cases the method cannot speak to at all.

**Reading:** prediction 2 as literally stated (>70% presence) is not
supported — but the honest breakdown is roughly "3 real hits, 1 mistagged
non-override, 5 structurally unmeasurable, 1 not a single-token question
(the multi-attempt case) at this N." The strongest single result (`Fox` at
54%, outranking the 42% winner) is still the best direct evidence for
genuine override this line has produced. N=11 is too small to move past
individual-case description into a rate claim either way.

### Known weaknesses, checked

**"NAME_FIRST descriptions may be systematically shorter or more
generic"** — checked, **not supported, opposite effect found**:
NAME_FIRST responses are *longer* (median 156 vs. 100 tokens, p<0.0001),
*more* committed (`committed_fraction` 0.769 vs. 0.527, p=0.0006), and
*lower* tail (0.0145 vs. 0.0325, p<0.0001) than NAME_LAST. Committing to
the name early doesn't shortchange the description — if anything it frees
up the rest of the generation to elaborate at length around an already-
fixed identity, more confidently.

**Pool diversity**, not in the original weakness list but worth noting:
NAME_FIRST draws from a narrower pool (34 unique animals / 52) than
NAME_LAST (41/52) — committing immediately, without the cushion of
writing a description first, biases toward safer/more canonical choices.

### What kills what — final read

- Arms equal → lock-in dead: **did not happen**, arms differ sharply (13.5pt gap).
- Implied animal absent at the naming token → override reading dead:
  **did not happen cleanly either** — it's present and outranking the
  winner in the single strongest case (`Fox`, 54% vs 42%), live but
  losing in two more, and simply unmeasurable (not absent) in most of the
  rest. The override reading survives on the cases it can reach; the
  method doesn't reach most of the sample.
- Typology effect gone under markup restriction → **did not happen**,
  survived from the prior round.
- NAME_FIRST below NAME_LAST → **did not happen** (the "most interesting
  outcome" Opus flagged did not occur).
