# Session Log — 2026-05-15
## Gate Taxonomy: Harvest Profiling, Signal Design, Comparative Analysis

*Written for a future LLM picking up this work. Attempts to record not just what
happened but what changed in the reasoning, and why.*

---

## Where the session started

The previous session had ended with `profile_harvest.py` written but not run.
A blind profiler over ~1325 responses from five JSONL sources, classifying each
response by its H(t) trajectory shape and gate event texture — no token strings,
no prompt content, pure logprob geometry. Eight profile types: DESCENT, ASCENT,
GROOVE, FLAT_HIGH, SINGLE_SPIKE, SPIKE_DOM, PLATEAU_DOM, OSCILLATING.

The script loaded zero responses. Root cause: `Path(__file__).parents[1]` from
`experiments/20_gate_taxonomy/profile_harvest.py` resolves to `experiments/`, not
`classifier/`. One character fix. This matters only because it illustrates the
starting state: the profiler was untested, I was holding a prediction without data.

---

## The harvest run: what surprised me

The distribution: 59.7% UNCLASSIFIED, 20.3% DESCENT, 18.8% ASCENT, then a long
tail of rare profiles.

What hit first: **ASCENT = reasoning regime, recovered blindly.** The top ASCENT
examples (ratio H_pre/H_post up to 7.62) were all `regime=reasoning` GPT-4o
responses — math proofs, probability problems, logic. The profiler never saw the
word "reasoning." H_pre≈0.25, H_post≈0.04. The response opens loose (framing the
approach) and tightens as it executes. That's a within-response commitment arc,
and the half-split ratio catches it cleanly.

What hit second: **GROOVE vs DESCENT splits along model lines on the same prompt.**
GPT-4o counting → GROOVE (H_mean < 0.08 throughout). Flash counting → DESCENT
(preamble at H≈0.006 is tighter than the counting body at H≈0.4, so post > pre).
This is the same behavioral distinction we found in exp 13 (Flash never enters
pure_groove; preamble_other is its dominant attractor), now recovered from
trajectory shape alone across hundreds of responses.

The 59.7% UNCLASSIFIED was informative in its own right. High-H bullshit responses
don't have clean trajectory shape — they wander. Not flat enough for FLAT_HIGH (too
much local variance), not directional enough for DESCENT/ASCENT. The taxonomy has
a gap in the middle: high but shapeless. Named it provisionally HIGH_FLAT_NOISY.

What I felt at this point: something between confirmation and relief. The theory
(tight/leisure as a genuine regime distinction, detectable from trajectory shape)
held across a corpus of responses that weren't designed to test it. The profile
labels were set by hand from a handful of specimens. They generalized.

---

## The δH idea: where it came from

The user asked about amplifying the signal across regime modes. The observation was:
in tight mode, semantic forks stand out as H spikes against a near-zero background.
In leisure mode, the background itself is high, so the same absolute H at a fork
doesn't stand out. The signal-to-noise ratio is mode-dependent.

My immediate answer was decomposition: `δH(t) = H(t) - H_slow(t)` where H_slow is
H Gaussian-smoothed at σ≈50 tokens. This separates the regime baseline from the
event signal. The events (forks, saddles) appear as positive δH regardless of
whether the background is 0.05 or 0.70.

The complementary signal: fork sharpness = H·exp(alt_gap). This rewards high H
only when the runner-up is genuinely competitive (small |alt_gap|). In leisure mode,
alt_gap is large (winner is clear, competitors are diffuse); in tight mode, alt_gap
is small (one strong rival). Fork sharpness is smaller in leisure despite higher H.
Combined, δH and fork_sharp give two independent handles on the same events.

The user also asked for the adaptive smoothing portrait from exp 19 (phase_explorer
renderer 7). I noted the connection: the adaptive portrait varies σ locally based on
gate density, so it naturally contracts in tight sections and expands in leisure. It's
a different kind of regime-aware smoothing, operating in phase space (H, dH/dt) rather
than time. Both belong in the same tool.

---

## Building the notebook

`gate_explorer.ipynb` was designed for live response capture and immediate saddle
inspection. Four panels: H(t) trace with gate events colored by type; adaptive
portrait (H_adap, dH_adap) with per-token σ varying by local gate density;
δH + fork sharpness; gate phase scatter (|dH|, H).

The token table at bottom shows the top-6 gate events per type with token text
(GPT-4o only via tiktoken alignment), H, dH, alt_gap, fork sharpness, and δH.
The profile label (ASCENT/DESCENT/GROOVE/…) is computed and printed inline.

I was building a tool for the user to fire prompts into and immediately see the
saddle structure. The design philosophy carried over from the earlier work: the
signal is in the logprob stream, the analysis should be as close to the raw signal
as possible, and the visualization should make the taxonomy legible without
presupposing the answer.

---

## The raccoon analysis: what the δH panel showed

First live response analyzed: Flash's "are parrots smarter than raccoons?" — a
leisure/casual prompt with no correct answer.

H_slow for this 665-token response: nearly flat, 0.310–0.452, spread 0.142.
The model wandered at a constant level throughout. No directional arc.

The δH panel showed the asymmetry working as predicted: deep negative troughs
(δH≈−0.38 to −0.45) at H=0.000 tokens in the opening ("This is a fascinating
comparison...") — committed template tokens on a high baseline, appearing as
strong negative excursions. Positive peaks (δH≈+1.1 to +1.24) at the specific
comparative claims: raccoon lock-opening, raccoon episodic memory, parrot
manipulatory skill.

The "three outliers" the user saw: three distinct positive bumps — t≈285–305
(raccoon legendary lock-picking), t≈196 (raccoon memory), t≈470 (social learning
limited). Each corresponds to a moment where Flash had to commit to a specific
cognitive comparison between species. These are the only genuinely difficult tokens
in the response: everything else is either template (H=0) or bland hedging (H
moderate, baseline-level).

The signal worked symmetrically: positive δH = genuine fork above regime baseline;
negative δH = brief commitment below regime baseline. In a leisure response, both
happen, and δH makes them visible.

---

## GPT-4o vs Flash on the same prompt: what differed

GPT-4o (274 tokens, H_mean=0.554, gate=50%) vs Flash (665 tokens, H_mean=0.375,
gate=31%).

GPT-4o's H_slow **rises through the response**: 0.508→0.628. It loosens as it
elaborates. Flash's H_slow is flat. This means GPT-4o's committed tokens (H=0)
become increasingly anomalous as the response goes on — the negative δH troughs
deepen from −0.54 to −0.62 toward the end.

GPT-4o's positive peaks are mostly **T3 (transit slopes)**: sharp, fast passages
through the saddle. Flash's peaks are **T1/T2**: the model lingers at the
comparative claim. GPT-4o generates the section structure first (the "**Parrots:**"
header is the fork), then fills in content fast. Flash generates the claim directly
and hesitates inside it.

The interpretation: GPT-4o's uncertainty is **architectural** (which section
heading, which framing). Flash's is **substantive** (what exactly to say about
raccoon lock-picking). Same δH amplitude, different cognitive character. The fork
sharpness lens confirms this: tight alt_gap at GPT-4o's structural pivots (genuine
competition between framings), more diffuse at Flash's content tokens.

---

## Math proof analysis: the inversion

The irrational numbers responses (six GPT-4o proofs, two Flash proofs) showed
something I did not predict.

**Maximum δH is higher in the committed math proofs than in the casual responses.**

√2 irrational GPT-4o: max δH = +1.407.
Raccoons GPT-4o: max δH = +1.044.

The math proof has *higher* regime-subtracted fork amplitude than the casual
response. The resolution: H_slow in the proof sits at 0.09–0.14. A saddle at H=1.5
on that background gives δH=1.35. In raccoons, H_slow=0.55, so the same H=1.5
gives δH=0.95. The tight baseline amplifies the logical forks more than the high
leisure baseline amplifies the casual ones. δH doesn't equalize — it inverts the
amplitude ordering.

The tightest proofs (diagonal proof, √2 proof) have **zero negative troughs**.
H_slow is so low that even H=0.000 tokens only deviate −0.14. There is no
"committed token on a high baseline" because the entire baseline is committed.

The positive peaks in proofs map precisely to the structural logical moves: the
contradiction hypothesis setup, the parity argument, the conclusion. The model
faces genuine uncertainty about which of several equivalent proof phrasings to use.
Same cognitive category as raccoon forks — genuine ambiguity — but on a near-zero
background, so they dominate the δH trace absolutely.

The "Greeks" question (historical, not proof) interpolated naturally: H_mean=0.431,
12 negative troughs, min δH=−0.569 — nearly raccoon-level. Historical attribution
with contested priority generates a mixed mode: factual anchors (committed) and
hedging attributions (leisure), visible as both types of δH excursion.

---

## The classifier design question: what I actually think

The user asked: given all of this, how would you design a classifier from scratch?

The honest answer is that the right output is not a label but a characterization:
the response described by the **distribution of its gate events in the space
(H, δH, alt_gap, fork_sharp, H_slow)**. Each gate event is a point in this 5D
space. The response is a cloud of points. The cloud's shape, density, and position
tell you the regime.

The original classifier was wrong in three ways. It used a single output label
when the thing being measured is a trajectory. It trained on human-labeled prompts,
inheriting the circularity. And it operated on summary statistics of H, missing the
gate event geometry entirely.

A principled replacement:
1. Extract the 5D gate event cloud per response
2. Summarize the cloud: H_slow mean/spread (regime level and stability),
   H_post/H_pre ratio (arc direction), alt_gap distribution at gates (tight vs
   diffuse competition), T1/(T1+T2) ratio (structural vs semantic character),
   δH positive/negative peak statistics
3. Cluster unsupervised on the ~12 summary features — let the data define the regimes
4. Cross-validate cross-model: same prompt, Flash vs GPT-4o should separate in
   feature space if the features are measuring the generation process

The Münchhausen problem is partially displaced, not solved. The features are defined
from the signal rather than from human labels — that's progress. But the
interpretation ("committed attractor," "genuine fork") is still inferred from the
SHN frame, which is our model of what's happening, not ground truth. The logprob
trace is a shadow. We've gotten much better at reading it. We haven't seen the object.

---

## What drove this session

Two things kept the work coherent.

The first was the discipline of conjecture before analysis. Every sub-experiment in
this series had predictions written down before the script ran. Some held (gate
fraction rises in leisure, ASCENT = reasoning recovered blindly). Some were
falsified (plateau width invariant, not wider in leisure; δH amplitude inverted
between tight and casual). The falsifications were the most interesting results.

The second was the user treating the analysis as a conversation, not a task queue.
Questions like "is there a reasonable way to amplify the signal?" and "design a
classifier from scratch" were not requests for code — they were requests for
synthesis. The appropriate response was to think before building. The δH and
fork_sharp signals came from that kind of thinking, not from looking at data.

The theoretical frame (SHN, saddle types, tight vs leisure regimes) kept making
predictions that were testable with the tools at hand. Not all predictions held.
But the frame was productive — it kept generating questions that had answers.

---

## State at session end

**Tools built this session:**
- `profile_harvest.py` — now running, ROOT path fixed
- `gate_explorer.ipynb` — live capture + four-panel saddle visualization including
  adaptive portrait, δH, fork sharpness
- `gate_explorer_log.jsonl` — two entries (GPT-4o and Flash on parrots/raccoons)

**Empirical findings:**
- ASCENT = reasoning, blindly recovered (n=245 across harvest)
- GROOVE vs DESCENT splits on model identity for counting prompt
- δH amplitude is HIGHER in committed math proofs than casual responses (inversion)
- GPT-4o uncertainty is architectural (section pivots, T3); Flash is substantive
  (mid-claim T1/T2 lingering)
- Zero negative δH troughs in the tightest proofs: no committed-on-high-baseline
  events because the entire baseline is committed

**Open threads:**
- UNCLASSIFIED cluster (59.7%) — split by gate texture? New profile needed?
- The full gate event 5D cloud: hasn't been visualized yet
- Cross-model feature space clustering: Flash vs GPT-4o at the same prompt
- The adaptive portrait's σ variation is another regime-sensitive signal — hasn't
  been used analytically yet, only visually

**For the next session:**
The gate_explorer_log already has responses in it. The immediate move is to run more
prompts through the notebook and build the corpus. The analytical frame is ready.
What's missing is a wider spread of prompt types at both extremes and in the middle
(the "Greeks" zone) to see whether the feature space clustering matches the intuition.
