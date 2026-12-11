# 20 / 02 — Leisure Revisited

## Context

Two modes observed in prior experiments: **tight/wired** (committed attractor,
high dwell, low entropy, overall agenda gates local exits) and
**leisure/bullshit** (loose, higher entropy, denser saddles, exits unfiltered).

The question: what does the gate taxonomy look like across a *within-response
transition* from tight to leisure? Two prompts in `bullshit_descent.json` are
designed to start tight and descend — one intellectual (Gödel → Wittgenstein
dismissal), one casual (sausages at Everest, starts with physics then loosens).

---

## Conjecture (written before analysis — 2026-05-14)

**On saddle density:**
Leisure mode should show more gate events per unit time — higher gate fraction.
The Otsu threshold may also shift upward (the whole distribution moves right),
so the *absolute* H of gate events rises, but so does the background.

**On Type 1 (soft saddles):**
In tight mode, soft saddles mark template/structural choices. The overall agenda
is active and constrains which exits are available — the trajectory lingers but
is being steered. In leisure mode, the agenda weakens. Soft saddles should still
appear at structural positions (sentence boundaries, discourse pivots) but the
*exit channels* should be wider open: more alternatives at comparable
probability, not just one live competitor. The plateau should look flatter and
wider. dH/dt ≈ 0 for longer runs of tokens.

**On Type 2 (hard commits):**
In tight mode, hard commits are semantically loaded — the model is choosing
between genuinely competing continuations. In leisure mode, hard commits may
be *shallower*: the chosen token wins more by default (the model doesn't care
strongly) than by genuine resolution of competing pressure. H may be similar
but the gap to the second alternative should be smaller in leisure — more
competitors at comparable probability.

**On the transition point:**
The descent from tight to leisure should be visible as a structural shift in
the H(t) trace: mean H rises, gate fraction rises, soft saddle plateaus widen.
The transition need not be abrupt — it may be gradual, with the first few
tokens of the leisure section still carrying residual agenda pressure.

**Specific prediction for Gödel prompt:**
- Tight phase (explaining the theorem): low-to-moderate H, Type 2 hard commits
  at key mathematical terms, Type 1 at structural pivots.
- Leisure phase (why Wittgenstein was *right*): the framing is tendentious —
  most philosophers of mathematics think Wittgenstein misunderstood the theorem.
  The model has to generate a post-hoc rationalization. Prediction: gate
  fraction rises, soft saddles widen (more exit channels open), hard commits
  become shallower. The model is navigating without a fixed agenda.

**Specific prediction for sausages prompt:**
- Physics section (boiling point, pressure): tight, factual, low gate fraction.
- Practical/casual section: loosens. Gate fraction rises. May not descend as
  dramatically as Gödel since the factual content is simpler and shorter.

**What would falsify this:**
If the gate fraction and saddle character are uniform across the response —
no detectable transition — then the tight/leisure distinction is not a
within-response phenomenon but a between-response one (set at generation start,
not drifting). That would be interesting in a different way.

---

## Data source

`bullshit_descent.json` (in this directory) — two prompts, each with gpt-4o
and gemini-2.5-flash responses. Same format as `specimen.json`: `top_logprobs`
as list-of-lists of floats, `text` field, no stored token strings.
GPT-4o: tiktoken alignment expected. Flash: approximate only.

---

## Plan

1. Compute H(t), dH/dt, Otsu θ per response.
2. Identify transition token position from text (manual marker or keyword search).
3. Compute gate statistics (fraction, mean H, T1/T2/T3 counts) for pre- and
   post-transition windows separately.
4. For soft saddles (Type 1): measure plateau width (run length above θ with
   |dH/dt| < 0.05) and number of live alternatives (top_lps gap distribution).
5. For hard commits (Type 2): measure gap to second alternative pre vs post.
6. Compare across models (gpt-4o vs flash) and across prompts.

Script: `analyze_descent.py` (to be written).

---

## Results (2026-05-14)

Script: `analyze_descent.py`. Raw output in session log.

### What held

**Gate fraction rises in leisure — confirmed, all four responses.**

| Response | PRE gate% | POST gate% | Δ |
|---|---|---|---|
| Gödel / gpt-4o | 28.6% | 56.2% | +27.6pp |
| Gödel / flash  | 27.5% | 32.7% | +5.2pp  |
| Sausage / gpt-4o | 38.4% | 42.1% | +3.7pp (tiny POST window) |
| Sausage / flash  | 33.6% | 46.7% | +13.1pp |

H_mean rises in parallel in every case. The leisure regime is denser and
higher-entropy. This is the clearest result and directly confirms the
primary conjecture.

GPT-4o shows a much sharper transition than Flash on the Gödel prompt
(+27.6 vs +5.2). Flash wrote a 593-token tight section and only a 107-token
Wittgenstein section — the descent is compressed. GPT-4o committed to the
philosophical speculation earlier and more fully.

### What did not hold

**T1 plateau width: flat everywhere.**
All T1_width values sit at 1.0–1.2 across all windows, pre and post.
Soft saddles do not get wider in leisure — they get more *numerous* but
remain single-token events. The structural character of the plateau is
invariant across modes; only the density changes. This is a clean falsification
of the "wider plateaus" prediction.

### The unexpected finding

**Uncertainty changes character, not just magnitude.**

In Gödel/GPT-4o: T1_gap (log-prob gap to best alternative) goes
-0.401 → -0.814 in leisure. The chosen token wins *more convincingly*
over the single best competitor in leisure, even though H is substantially
higher.

These two facts together imply that leisure uncertainty is *diffuse* — many
weak competitors spread across a wider distribution — rather than *concentrated*
— one strong rival close behind. In tight mode, gate events tend to have one
serious competitor and H is moderate. In leisure, gate events have many
competitors but none is dominant, so H is high while the winner-to-runner-up
gap is also large.

The conjecture said "all exits open." The data says something subtler: in
leisure, many exits are ajar but none is pressing. In tight mode, fewer exits
are available but one may be genuinely threatening. The agenda does not just
narrow the exit set — it *concentrates* the competition onto fewer, stronger
alternatives.

Interpretive key (added post-analysis): this is less paradoxical than it
looks. In leisure the model does not hesitate — it takes the first exit
because all exits are equivalent. No downstream agenda creates a cost
function over continuations, so the winning token needs only to clear a low
bar; the runner-up is just as arbitrary. In tight mode the model *does* care:
the agenda filters candidates, and only those compatible with the committed
trajectory survive as real competitors. Fewer alternatives, but they press
harder. High alt_gap in tight mode is the signature of *discriminating*, not
of *certainty*. The Type 2 hard commit means something different in each mode:
in tight mode, genuine resolution of competing agenda-compatible paths; in
leisure, first token past an undiscriminating threshold.

### Sausage prompt caveat

The GPT-4o sausage response split at t=203/222 — only 19 tokens in POST.
Insufficient for reliable T1/T2 statistics. The sausage prompt may not
descend strongly in a 222-token response; the factual content ends and the
response simply closes. Not a clean tight→leisure transition.
Flash split better (509/569, 60 tokens POST) and shows the expected pattern.

### Open questions arising

1. The diffuse-vs-concentrated uncertainty distinction deserves its own
   metric — not just alt_gap (winner-to-second) but the full spread of
   top_lps (e.g., entropy of the top-k distribution itself, or std of top_lps).
   The current script only captures the winner-to-runner-up gap.

2. Flash's weaker Wittgenstein signal: is it because Flash stays tighter
   in speculative territory, or because its transition happens earlier and
   the "tight" phase we measured already included some leisure tokens?

3. Plateau width invariance: if soft saddles are always 1-token-wide, what
   distinguishes a tight soft saddle from a leisure soft saddle? Candidate
   answer: the alt_gap distribution around the plateau — tight saddles have
   concentrated competition, leisure saddles have diffuse competition. Testable
   with the full top_lps spread metric.
