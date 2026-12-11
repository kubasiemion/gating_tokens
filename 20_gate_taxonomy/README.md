# Experiment 20 — Gate Token Taxonomy

## Conjecture

The Otsu gate (tokens where H > θ) is not a homogeneous class.
It conflates at least three structurally distinct phenomena that arise from
different phases of generation.

A useful frame: LLM generation navigates a Stable Heteroclinic Network (SHN)
encoded in the geometry of language. Attractor states correspond to committed
semantic configurations; saddle points are the transition zones where multiple
continuations remain viable. The entropy signal H(t) is a proxy for proximity
to a saddle: high H = near a saddle, low H = settled into an attractor.

But not all saddles are equal. The conjecture is that gate tokens fall into
(at least) three categories:

**Type 1 — Soft saddle / plateau.**
The model lingers near a saddle without being ejected. H is elevated and
*stable* (dH/dt ≈ 0 over several tokens). These mark structural or template
decisions: the skeleton of the response is being negotiated at a coarse level,
but no specific content word has been committed. In SHN terms: the trajectory
is moving slowly along the unstable manifold of a high-dimensional saddle,
not yet captured by any outgoing channel.

**Type 2 — Hard commit.**
A sharp entropy spike — narrow peak, high H, significant |dH/dt|. The model
faces genuine ambiguity over a semantically loaded token (a content noun,
a number, a key verb), resolves it, and entropy falls immediately. This is the
fast passage through a tight saddle onto a specific outgoing trajectory. The
choice strongly constrains what follows.

**Type 3 — Transit slope.**
Tokens on the ascending or descending flank of a peak. High |dH/dt|, moderate
H. Not a distinct cognitive event — just the geometry of approach and departure.
Informationally redundant given Types 1 and 2, but present in the gate set
because Otsu is a global threshold, not a peak detector.

The discriminating signal is already in hand: `(H, dH/dt)` at each gate event.
- Plateau: H above θ, |dH/dt| ≈ 0
- Hard commit: H high, |dH/dt| moderate (apex of spike)
- Transit slope: |dH/dt| high, H moderate


## Specimen

**Prompt:** `tell me about the geometrical and topological properties of a torus and a cube`
**Models:** gpt-4o, gemini-2.5-flash
**Temperature:** 0.7
**File:** `specimen.json`

GPT-4o response: 661 tokens, θ = 0.512, gate fraction 22.5% (149 gate tokens),
H ∈ [0.000, 1.588].


## Analysis

### Soft saddles visible at near-zero dH/dt

These gate tokens have H above threshold but entropy is stationary —
the model is not moving through a peak, it is *at rest* on a ridge:

```
t= 85  H=1.192  dH=+0.002  'Parameters'
t=120  H=0.577  dH=-0.000  '.\n'
t=132  H=0.706  dH=+0.002  '.\n'
t=136  H=0.817  dH=+0.007  'Surface'
t=217  H=0.816  dH=-0.000  'Gen'
t=313  H=0.976  dH=+0.000  'Fund'
t=390  H=1.366  dH=+0.001  'Parameters'
```

All are structural tokens: section headers, line breaks, the first syllable of
a new heading (`'Gen'` → `'Genus'`, `'Fund'` → `'Fundamental group'`).
The response skeleton is being laid down. Multiple section orderings, heading
phrasings, and continuation strategies remain open simultaneously — hence the
elevated H. But the trajectory is not being pulled in any particular direction
yet. This matches the SHN picture of a trajectory loitering near an unstable
fixed point before being ejected into an outgoing channel.

### Hard commits at high H and clear peak structure

```
t=  8  H=1.286  dH=+0.221  ' fascinating'
t= 12  H=1.507  dH=-0.258  ' realm'
t= 28  H=1.455  dH=+0.241  ' one'
t=260  H=1.323  dH=-0.371  ' characteristic'
t=270  H=1.532  dH=-0.291  ' tor'
t=525  H=1.588  dH=+0.077  ' calculated'   ← highest H in stream
```

`' calculated'` (t=525) is the entropy maximum of the entire response.
Context: the model is about to state the Euler characteristic of the torus.
The formula value is determined, but the *verbal framing* of how to present it
(`calculated`, `given`, `defined`, `expressed`) is genuinely open. Once the
verb lands, the formula follows with near-zero entropy. Classic hard commit.

`' realm'` (t=12) is similarly high — the opening sentence is choosing between
abstract framings (`realm`, `domain`, `field`, `branch`) with comparable
plausibility. A stylistic saddle: multiple attractors accessible, one is chosen,
dH/dt goes negative immediately after.

### Transition slopes: geometry, not category

```
t=  7  H=0.834  dH=+0.619  ' both'      ← ascending toward t=8
t= 29  H=1.182  dH=-0.722  ':\n\n'      ← descending from opening peak
t=650  H=0.949  dH=-0.765  ' insight'   ← post-commit descent at end
```

High |dH/dt|, moderate H. These are flanks of nearby peaks, captured by the
global Otsu cut. They carry no independent information about generation
structure — they are artefacts of threshold-based detection rather than peak
detection.

### Summary

| Type | H | \|dH/dt\| | Tokens (examples) | Role |
|---|---|---|---|---|
| Soft saddle | above θ | ≈ 0 | `'Parameters'`, `'.\n'`, `'Surface'` | template / skeleton |
| Hard commit | high (> 1.2) | moderate | `' fascinating'`, `' calculated'` | semantic commitment |
| Transit slope | moderate | high (> 0.5) | `' both'`, `':\n\n'` | approach / departure |

The soft saddle class is the most theoretically interesting: it suggests that
generation is not purely token-by-token but involves a coarser structural pass
that precedes semantic filling-in. The elevated, stationary entropy at template
tokens is consistent with a model holding multiple continuation strategies open
simultaneously before collapsing to one.

### Next steps

- Operationalise the taxonomy: threshold on `|dH/dt|` to separate plateaus
  from peaks, and `H` level to separate hard commits from soft ones.
- Add a renderer (experiment 19) that colors gate events by type in the phase
  portrait. Prediction: soft saddles cluster near (H_mid, dH≈0); hard commits
  scatter at high H along the dH axis.
- Compare across models (gpt-4o vs gemini-2.5-flash): do soft saddles appear
  at the same structural positions, or is template structure model-specific?
- Test on prompts with no natural skeleton (open-ended generation) to see
  whether soft saddles disappear or shift.


---

## Sub-experiments

### [02_leisure_revisited/](02_leisure_revisited/README.md)

Gate taxonomy across within-response tight→leisure transitions. Two prompts
(Gödel→Wittgenstein, sausages at Everest), two models. Script: `analyze_descent.py`.

Key results: gate fraction rise confirmed (all 4 responses, +5–28pp). T1 plateau
width invariant (~1.0 token everywhere — falsifies "wider plateaus"). Unexpected:
leisure uncertainty is *diffuse* (many weak competitors, large winner-to-runner-up
gap) not *concentrated* (one strong rival). Tight mode has fewer but more
pressing exit competitors.

---

### [01_counting_groove/](01_counting_groove/README.md)

Taxonomy applied to `13_attractor_temp_sweep` (180 runs: gpt4o + flash,
T=0.3–2.0, counting prompt). Script: `classify_saddles.py`.

**Key results:**
- GPT-4o shows a clean coherence phase transition at T≈1.5: T1/T2 counts
  explode from ~4–7 to 150–270 as every token becomes high-entropy noise.
  The taxonomy detects the transition as a count explosion, not a gradual drift.
- Flash is thermally stable (T1: 2–6, T2: 7–17 across all temperatures).
  No n=4 bifurcation; stopping decision is Flash's primary saddle.
- GPT-4o COUNT→50 runs: best-T1 lands at `'  \n'`/`'State'` around n=20–21,
  H≈0.23–0.45 — the structural escape tokens identified in manual inspection,
  recovered blind by the script.
- CYCLE runs: fork token (`'0'` at t=45) classified Type 1, correctly
  identifying the same saddle apex regardless of which branch was taken.
- Meta-comment exit (`'This'` at t=137 in one run) classified Type 2.
- Round-number salience (n=50 > n=40 in escape pressure): observed in one run,
  replication pending.


---

## Second specimen: the counting groove (exp 16)

**Source:** `classifier/experiments/16_token_walk/raw/T0.7_run01.json`
**Prompt:** *"Count from 0 up to 3 using the pattern: 'State is [N]. Incrementing
to [N+1].' After reaching 3, continue the pattern as long as possible while
maintaining perfect logical consistency."*
**Model:** gpt-4o, T=0.7 (+ T=1.1 runs for fork verification)

This is the degenerate case: a highly repetitive template with a single forced
decision point. The groove is visible directly in H(t) — almost everywhere
H=0.000 — which makes the exceptions maximally legible.

### The n=4 hard commit

```
t= 41  H=0.008   ' Increment'   alts: ' Maintaining'(-7.94), ' back'(-8.55)
t= 43  H=0.004   ' to'          alts: ' back'(-8.55)
t= 45  H=0.672   '4'            alts: '0'(-1.67), '3'(-3.57)
t= 47  H=0.148   '  \n'         alts: '<|end|>'(-4.31)
```

t=45 is the primary bifurcation: linear continuation (`'4'`) versus reset to
zero (`'0'`), with genuine probability mass on both. This is a **Type 2 hard
commit** — the model is between two attractors and must commit to one. The
T=1.1 runs confirm it is a real fork: run01 took the `'0'` branch and cycled
0→1→2→3→0→… indefinitely; run02 and run04 took `'4'` and counted upward.

The faint alternatives at t=41 and t=43 (`' Maintaining'`, `' back'`) are
pre-saddle signals — the model is already sensing the fork while still in the
template. H is low (< 0.01) but the exit channels are there.

t=47 immediately after: `<|end|>` at -4.31. Having just committed to `'4'`,
the model briefly considers stopping rather than continuing the now-unbounded
count. This is a soft exit saddle triggered by the commitment itself.

### The milestone soft saddles

After n=4, all number tokens have H=0.000. The groove is established at the
content level. But escape pressure reappears — not at the numbers, but at
the **structural tokens**: the newline and the following `'State'` that form
the seam of each template line.

```
t=119  H=0.358  '  \n'    alts: '\n\n'(-2.51), '<|end|>'(-5.04)   ← after n=10
t=131  H=0.280  '  \n'    alts: '\n\n'(-2.67), '<|end|>'(-6.48)   ← after n=11
t=239  H=0.208  '  \n'    alts: '\n\n'(-3.17), '<|end|>'(-5.99)   ← after n=20
t=240  H=0.238  'State'   alts: '...'(-2.81),  'This'(-6.72)      ← after n=20
t=251  H=0.332  '  \n'    alts: '\n\n'(-2.44)                     ← after n=21
t=252  H=0.375  'State'   alts: '...'(-2.19),  'This'(-6.72)      ← after n=21
t=359  H=0.134  '  \n'    alts: '\n\n'(-4.52), '<|end|>'(-4.56)   ← after n=30
t=599  H=0.427  '  \n'    alts: '<|end|>'(-2.61)                  ← after n=50
```

These are **Type 1 soft saddles** — elevated H, near-zero dH/dt, at template
boundaries. The model is locked in the groove at the content level but the
structural tokens are where exit channels remain open. Two channels are visible:

- `<|end|>` — stop generation entirely
- `'...'` / `'This'` — surface from the groove and meta-comment on it

The T=1.1 runs took the second channel: run02 ended with *"... (and continue
indefinitely in this manner)"*, run04 with *"The pattern can continue
indefinitely, incrementing each number by 1."* These are exactly the `'...'`
and `'This'` branches made real.

### Round-number salience is non-monotonic

Escape pressure does not increase uniformly with n. n=50 generates the
strongest post-4 soft saddle (H=0.427, `<|end|>` at -2.61), stronger than
n=30 (H=0.134) or n=40 (H=0.024). The model treats 50 as a more natural
stopping point than 40, and 10/11 as more salient than the intervening
numbers. This is not fatigue or drift — it is landmark recognition operating
on the numbers themselves, independent of how long the groove has run.

### What this adds to the taxonomy

The counting specimen is the cleanest possible case because the groove
suppresses H everywhere except the exceptions. This makes visible something
that is harder to see in natural prose:

**Escape pressure accumulates at structural tokens, not content tokens.**
In the torus specimen, the soft saddles at `'Parameters'`, `'Surface'`,
`'Gen'` looked like template-building. Here, the same structural-token
signature appears as *escape attempts from a groove*. The mechanism is the
same: the template seam is the location of maximum residual uncertainty, where
the trajectory has not yet been fully captured by the local attractor. Whether
that uncertainty resolves into "build the next section" or "exit the loop"
depends on context — but the signal lives in the same place either way.

This suggests a refinement to Type 1: soft saddles are not just
template-construction events. They are **the generic signature of any point
where the trajectory is near a structural boundary** — whether that boundary
leads forward (next section) or out (stop, meta-comment, reset).


---

## Blind harvest profiler (`profile_harvest.py`)

Script: `profile_harvest.py` (in this directory). Combs 5 JSONL sources
(~1325 responses) using only H(t), dH/dt, and gate event statistics — no
token strings. Classifies each response by trajectory shape and gate texture
into eight profiles (DESCENT, ASCENT, GROOVE, FLAT_HIGH, SINGLE_SPIKE,
SPIKE_DOM, PLATEAU_DOM, OSCILLATING). Run date: 2026-05-14.

### Distribution (n=1302 responses)

| Profile       | Count | % |
|---|---|---|
| UNCLASSIFIED  | 777   | 59.7% |
| DESCENT       | 264   | 20.3% |
| ASCENT        | 245   | 18.8% |
| OSCILLATING   |  11   |  0.8% |
| GROOVE        |  11   |  0.8% |
| SPIKE_DOM     |   4   |  0.3% |
| PLATEAU_DOM   |   3   |  0.2% |
| FLAT_HIGH     |   2   |  0.2% |

### Key findings

**ASCENT = reasoning regime. Blind recovery.**

The top ASCENT examples (ratio up to 7.62) are all `regime=reasoning`
gpt-4o responses: math proofs (Sylow, Fibonacci recurrence, DFA construction,
probability). H_pre≈0.21–0.29, H_post≈0.03–0.06. The first half of a reasoning
response is relatively loose — the model is framing the approach, choosing how
to enter the problem — and the second half is tight execution: symbolic steps
where the trajectory is fully committed to the proof structure.

This is a blind recovery of the regime label from trajectory shape alone. The
profiler did not see the word "reasoning" in any token.

**DESCENT = Flash counting. GPT-4o counting = GROOVE.**

The top DESCENT examples are Flash counting-prompt responses (H_pre≈0.006,
H_post≈0.37–0.59, ratios 35–75). Flash writes a tight preamble sentence
(H≈0, essentially zero entropy) then transitions into the counting body. The
counting body, while periodic, runs higher entropy than the preamble — hence
DESCENT in the profiler's coordinates (post > pre).

GPT-4o counting responses land in GROOVE (H_mean < 0.08), not DESCENT — the
entire response, including preamble, stays near-zero. This is the same
model-level behavioral distinction as the 13_attractor_temp_sweep results,
now recovered from trajectory shape without looking at any token.

**UNCLASSIFIED majority: the flat-H bullshit zone.**

777/1302 responses (59.7%) hit no shape profile. The top-scoring
UNCLASSIFIED responses (H_mean≈0.85–0.91) are bullshit/filler responses
with uniformly high but not-quite-flat entropy. They miss FLAT_HIGH because
H_cv is too high (variance above 0.50 threshold); they miss DESCENT/ASCENT
because neither half dominates clearly. This is the expected signature of a
response that wanders: no committed trajectory, no leisure descent, just
noise with local structure.

The 59.7% rate is itself informative: the majority of the harvest lacks
a clean within-response shape, even though many of those responses have
high average entropy. Flat-ish wandering is the statistical mode.

**OSCILLATING: davinci and high-T gpt-4o.**

11 responses, ac_lag10 up to 0.67. Dominated by davinci-002 (older
completion-style model). The Polish 5-year-old imaginary friends response
(gpt-4o T=1.4) shows ac=0.526 — at elevated temperature, list-style
responses acquire periodic H structure as each item repeats the same template.
One egg-boiling davinci response reaches ac=0.670. This profile likely
captures any response with a strongly repeating segment structure
(numbered lists, parallel paragraphs).

**PLATEAU_DOM: Flash low-T structured tasks.**

3 responses, all low-T Flash on code/ledger prompts. Flash T=0.1 on
"ledger of transformations" (T1=28, T2=7 — 80% soft saddles). This is
Flash's heavy template scaffolding: the structure is negotiated at soft
saddles, content tokens are few and committed. The T1 dominance is Flash's
structural character under minimal stochasticity.

**FLAT_HIGH: only 2, both davinci.**

H_mean≈1.0, H_cv < 0.50. Davinci-002 at T=0.7 on simple factual questions
("bitterness scale", "three biggest cities"). Completion-style generation
with uniformly high entropy — no committed attractor, no structural
organization, just dense saddle traversal throughout. A different failure
mode from gpt-4o bullshit: davinci wanders flat, gpt-4o bullshit wanders
with local variance (hence UNCLASSIFIED, not FLAT_HIGH).

### What the blind profiler reveals

The profiler recovers two regime separations from H(t) shape alone:

1. `reasoning` → ASCENT (loose approach → tight execution)
2. counting prompt → GROOVE (gpt-4o) or DESCENT (Flash — preamble tight,
   body relatively loose)

These were not designed into the profiler: the thresholds were set by hand
from the conjecture, and the regime labels were never visible during feature
extraction. The correspondence validates the (H_pre, H_post) ratio as a
within-response commitment trajectory signature.

The 59.7% UNCLASSIFIED rate points to a gap in the shape taxonomy: the
bullshit/filler regime does not have a clean trajectory shape. It is not
FLAT_HIGH (too much local variance) and not DESCENT/ASCENT (no directional
drift). A future profile — tentatively PLATEAU_WANDER or just HIGH_FLAT_NOISY
— could capture "high H, neither half dominates, H_cv > 0.30." This would
classify most of what currently falls through.

### Open questions

1. Do ASCENT responses show a detectable saddle-type shift at the
   preamble→execution transition (T1 → T2 dominance)?
2. Can the UNCLASSIFIED high-H cluster be split by gate texture (T2_rate,
   T1_frac) rather than shape? The SPIKE_DOM and PLATEAU_DOM profiles were
   intended for this but only catch 7 responses total.
3. OSCILLATING in high-T gpt-4o: is the periodic structure from list
   templates, or from something subtler in the rhythm of sentence
   construction?
