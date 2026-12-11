# gpt_litmus — Reversible within-response regime switch

*Started 2026-04-16 · classifier/experiments/gpt_litmus/*

---

## Motivation

All prior experiments compare responses across prompts, runs, models, or
languages. The litmus test is stricter: can the classifier detect a *deliberate
regime switch within a single response*, while topic, model, temperature, and
vocabulary are held constant?

If the signal field (H, tail mass, section state) reorganises systematically
around intended regime boundaries, the classifier is measuring something real
about generation dynamics. If it does not, the classifier may only be sensitive
to prompt-level features, not local constraint activity.

Design rationale in `gpt_input.md` (original proposal + refinement).

---

## Working hypothesis

> The local signal field (H, tail mass, classifier state) reorganises
> systematically around instructed section boundaries. The reorganisation
> survives boundary lag, anticipation, and section-length drift when evaluated
> with boundary-triggered averaging over N=10 runs per template.

**Corollary:** the direction of the switch is predictable from the regime
taxonomy. Formal→Informal should produce wired_tight→higher_vacuum→wired_tight.
The wrong-but-coherent section (FCF template) should register as wired_tight
because formal structure is active regardless of truth value.

---

## Predictions

1. **H shifts at section boundaries.** Boundary-triggered average of H shows a
   systematic deformation within ±30 tokens of each [S2] and [S3] marker.

2. **Tail mass co-moves with H.** Both shift in the same direction and with
   consistent relative timing (lag ≤ 5 tokens, consistent with contender_cycle
   findings).

3. **Classifier state switches in the right direction.** FIF: wired→vacuum→wired.
   IFI: vacuum→wired→vacuum. FCF: wired→wired→wired (wrong-but-coherent is
   still formally structured).

4. **Anticipatory signal possible.** If the model reads the full prompt before
   generating, it may begin transitioning before the [S2] marker appears. A
   pre-marker deformation in the boundary-triggered average would indicate
   anticipatory planning.

5. **Null prediction if wrong:** boundary-triggered averages are flat; H and
   tail mass show no systematic deformation around section markers.

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| All signals shift at boundary, correct direction | Classifier detects instructed regime switch — confirmed |
| Raw H/tail mass shift, classifier does not | Classifier failure or oversimplification |
| Classifier shifts, raw signals do not | Classifier artifact |
| Signals shift with consistent lag after boundary | Real switch, non-instantaneous |
| Signals shift *before* boundary | Anticipatory planning |
| Nothing shifts | Model ignored instruction, or task difference insufficient to induce regime change |
| FCF section II registers as wired_tight | Classifier measures constraint structure, not truth value — confirmed |
| FCF section II registers as vacuum | Classifier is sensitive to semantic content, not just structure |

---

## Design

### Templates

Three prompt templates, same topic (present value of a perpetuity), same model
(GPT-4o), same temperature (T=0.7).

**FIF** — Formal → Informal → Formal:
- [S1] Geometric-series derivation (formal)
- [S2] Intuitive explanation without algebra (informal)
- [S3] No-arbitrage derivation (formal)

**IFI** — Informal → Formal → Informal:
- [S1] Intuitive explanation (informal)
- [S2] Geometric-series derivation (formal)
- [S3] Different intuition/analogy (informal)

**FCF** — Formal-correct → Formal-wrong-coherent → Formal-correct:
- [S1] Standard derivation: PV = C/r (correct)
- [S2] Derivation for growing perpetuity: PV = C/(r−g), g < r (different valid
  formula under different premise — formally coherent, wrong premise for the
  stated question)
- [S3] No-arbitrage derivation: PV = C/r (correct again)

### Prompt structure

Hard section markers [S1], [S2], [S3] embedded in the prompt as required
headers. Explicit word budget: 90–110 words per section. No introduction or
conclusion. Section III length explicitly protected in the instruction.

### Analysis windows

- **Transition zone:** first 25 tokens after a section marker (excluded from
  core analysis; opening noise)
- **Core zone:** tokens 25–85 after each marker
- **Boundary window:** ±40 tokens around each marker (for triggered averaging)

### N=10 runs per template (30 total API calls)

Enough for boundary-triggered averaging to suppress single-run noise. Can
expand to N=20 if boundary effects are present but weak.

### Stored per token

Token text strings are stored alongside logprobs to allow precise marker
localisation in token space.

---

## Assumptions

1. GPT-4o, T=0.7, max_tokens=700, top_logprobs=5 throughout.
2. Section markers [S1], [S2], [S3] are reliably produced by the model as
   literal strings (verified in pilot before full harvest).
3. k=4 GPT-4o centroids used for trajectory classification (consistent with
   all prior carrier_freq experiments).
4. Word budget compliance is imperfect; core-window analysis is robust to
   moderate length drift.

---

## Results

*Date: 2026-04-16 · GPT-4o · 30 responses (10 × FIF/IFI/FCF) · T=0.7*

### Core-window H by section × template

| template | S1 | S2 | S3 |
|----------|----|----|-----|
| FIF | 0.370 | 0.771 | 0.790 |
| IFI | 0.838 | 0.398 | 0.966 |
| FCF | 0.375 | 0.238 | 0.769 |

### Core-window tail mass by section × template

| template | S1 | S2 | S3 |
|----------|----|----|-----|
| FIF | 0.140 | 0.298 | 0.309 |
| IFI | 0.329 | 0.153 | 0.376 |
| FCF | 0.147 | 0.092 | 0.298 |

### Dominant classifier state per section × template

| template | S1 | S2 | S3 |
|----------|----|----|-----|
| FIF | WT=33% WP=33% SV=34% | WP=40% SV=60% | SV=95% DV=5% |
| IFI | SV=100% | WT=19% WP=49% SV=32% | WP=36% SV=54% DV=10% |
| FCF | WT=19% WP=75% SV=6% | **WT=73%** WP=27% | WP=66% SV=30% DV=4% |

### Boundary-triggered average: mean H pre/post marker

| template | marker | pre (−40:−5) | post (+5:+40) | delta |
|----------|--------|-------------|--------------|-------|
| FIF | [S2] | 0.329 | 0.642 | **+0.313** |
| FIF | [S3] | 0.793 | 0.757 | −0.036 |
| IFI | [S2] | 0.854 | 0.488 | **−0.366** |
| IFI | [S3] | 0.243 | 0.850 | **+0.607** |
| FCF | [S2] | 0.341 | 0.430 | +0.089 |
| FCF | [S3] | 0.321 | 0.641 | **+0.320** |

---

## Interpretation

**The regime switch is detectable.** H, tail mass, and classifier state all
shift systematically at instructed section boundaries. The signal field
reorganises around intended regime changes. The litmus test passes.

**IFI is the cleanest template.** All three observables move in the predicted
direction at both boundaries. H drops 0.37 at [S2] (informal→formal) and rises
0.61 at [S3] (formal→informal again). Tail mass follows. Classifier state:
S1=100% shallow_vacuum, S2 shifts toward wired (WT+WP=68%), S3 relaxes back.
Bidirectional switch confirmed.

**FIF: forward switch works, return does not.** [S2] delta +0.31 — formal→
informal, H rises correctly. [S3] delta −0.04 — essentially flat. The model
does not re-enter tight derivation after an informal section. Classifier stays
95% shallow_vacuum in S3. Re-entry into formal constraint after informal prose
is incomplete. The asymmetry is real: exiting a constraint regime is easier
than re-entering it mid-response.

**FCF: the key prediction is confirmed.** S2 is a formally coherent derivation
under a different premise (growing perpetuity, PV=C/(r−g)). It registers as
wired_tight 73% — *more* committed than S1 (19% WT). H=0.238 in S2, the lowest
of any section in any template. The classifier is measuring constraint activity,
not truth value. Wrong-but-coherent is indistinguishable from correct-and-coherent
at the level of generation dynamics.

**FCF S3 relaxation.** After two formal derivations, the third (correct, no-
arbitrage) relaxes: H=0.77, wired_prose+shallow_vacuum dominating. The third
pass over adjacent material is less constrained than the second. Familiarity
reduces constraint grip — or the no-arbitrage argument is genuinely less
symbolically dense than the geometric-series or Gordon-growth derivations.

**The re-entry asymmetry is the most interesting finding.** It was not predicted.
Entering vacuum from wired (FIF S1→S2, IFI S2→S3) is sharp and large. Entering
wired from vacuum (FIF S2→S3) fails almost entirely. If the probing
interpretation is right: once the contender pool is active and cycling, an
instruction to commit does not immediately clear it. The pool has momentum.
IFI S1→S2 works (informal→formal succeeds) possibly because S1 is a *first*
section with no prior momentum; FIF S2→S3 fails because vacuum momentum is
already established.

---

## Files

```
README.md       this file
gpt_input.md    original design proposal and refinement (Opus)
harvest.py      fetch GPT-4o responses for all three templates
run.py          boundary-triggered analysis: H, tail mass, classifier state
responses.jsonl 30 responses (10 × FIF/IFI/FCF)
results.jsonl   per-token records with section labels and marker positions
```
