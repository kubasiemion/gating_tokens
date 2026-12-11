# Gate Bestiary — Exp 31

Append-only field notes. Each entry is earned from a specific specimen.
Synthesis deferred. Names are working labels, not final taxonomy.

---

## Type 1 — Structural Boundary Gate

**Specimen:** line 46 (gpt-4o, "Demonstrate that irrational numbers exist."), t=153 `'(\\'`

**Signature:**
- Paragraph / section break in the token immediately before the approach (`').\n\n'`) — pre-positions the trajectory
- Two-stroke visible: fold_depth peaks at approach token, partially subsides, then collapses at gate
- `two_stroke=True`
- Gate lands at H≈0, tail≈0, margin high (8+) — genuine zero-entropy commit
- Long committed run after (8+ tokens, H≈0) — proof structure takes over
- Tail clears 1-2 tokens before gate (prospective cleansing present)

**Dynamical reading:**
Synchronization with a structural automaton (section/step boundary). The paragraph
break is the pre-positioning event. The spike (`'Ass'` = "Assuming...") is the
new constraint entering. The gate is the fold landing cleanly on the new derivation path.
Clean crossing, no retry.

**pre_fd range (this specimen):** ~5.4
**dwell_before:** 4

---

## Type 2 — Constraint Collision Gate

**Specimen:** line 44 (gpt-4o, "pasapalabra"), t=46 `' known'`

**Signature:**
- Sustained B-run (broad_contest) in approach — 5+ tokens with high H and high tail
- No prospective cleansing: tail stays ≥0.03 until the final token before gate
- `two_stroke=False` — no clean approach peak, sustained pressure throughout
- Gate lands at H≈0.78, tail≈0 — partial relief, NOT genuine zero-entropy commit
  (committed only relative to the response's own band; band edge is at H=0.947)
- Post-gate: 3 tokens, then immediately back into B. The collision is not resolved.
- FALSE_COMMIT tokens present in approach (H locally low but tail still live)

**Dynamical reading:**
Two incompatible attractors fighting through the approach window. In this case:
letter-A game constraint vs. elephant description attractor. The gate is not a
clean fold landing — it is one attractor temporarily winning while the other
remains live in the tail. The saddle is never truly exited; the trajectory
circles back.

**Distinguishing feature vs Type 1:** no prospective cleansing, no two-stroke,
shallow landing (high H at gate), immediate relapse. The fold overshoots without
landing cleanly — burst-of-1 that doesn't fully commit.

**pre_fd range (this specimen):** ~6.8 (deeper than Type 1 in this pair —
constraint collisions can be very deep without being resolvable)
**dwell_before:** 5

---

## Type 3 — Mechanical Lock Gate

**Specimen:** line 50 (gpt-4o, "natural numbers cap at 7"), t=20 `'{'`

**Signature:**
- Moderate approach (not a sustained B-run): N→B→N before gate
- `two_stroke=False` — no clean two-stroke (rapid transition)
- Gate lands at H≈0, tail≈0, margin=14 — genuine commit
- Extremely long committed run after (25 tokens, H≈0, margins 15-24) —
  the post-gate groove is mechanical enumeration determined by the lock
- The committed content is fully determined by the gate choice (format lock
  determines all subsequent tokens)

**Dynamical reading:**
A format/template lock. Once the gate commits to `{` (LaTeX set notation),
the enumeration `0, 1, 2, 3, 4, 5, 6, 7` is determined. The gate is not a
semantic choice — it is a syntactic channel selection. After the gate the
trajectory is in a tight groove with no navigational load.

**Distinguishing feature vs Type 1:** post-gate groove is longer and more
uniform (H≈0 throughout vs. Type 1 which has occasional N spikes within
the committed run). The gate is a channel entry, not a proof-step boundary.

**pre_fd range (this specimen):** ~3.1
**dwell_before:** 3

---

## Type 4 — Answer Commit Gate

**Specimen:** line 50 (gpt-4o, "natural numbers cap at 7"), t=50 `'7'`

**Signature:**
- Deepest gate in the response (pre_fd=5.064, max fold_depth at t=47 `' the'`)
- Long broad_contest approach: `' then'`, `' the'`, `' operation'`, `'\('` — 4 B tokens
  with tail peaking at 0.302
- `two_stroke=False`
- Gate lands at H≈0, tail≈0 — genuine commit to a specific value/token
- Moderate post-gate committed run (the computation that follows is also determined)

**Dynamical reading:**
Commitment to a specific semantic token (a number, a word, an answer) after
a contested approach where the value was genuinely open. Distinct from Type 3
(which locks a format, not a value). The approach uncertainty is about WHAT,
not HOW. The deepest saddles in reasoning responses are often of this type —
the fold depth reflects how many valid continuations exist at the decision point.

**Distinguishing feature:** the committed token is a content word (number, noun,
verb) not a structural token (bracket, delimiter, section header). The approach
B-run reflects genuine semantic uncertainty, not formatting indecision.

**pre_fd range (this specimen):** ~5.1
**dwell_before:** 5

---

---

---

## Type 3b — Computation Lock Gate

**Specimen:** classify_orbital_flash_log.jsonl line 56 (gpt-4o, tribonacci sequence
T(n)=T(n-1)+T(n-2)+T(n-3), T(1)=1, T(2)=1, T(3)=2, write T(1)–T(12))

**Relation to Type 3:** same mechanical-lock signature but the channel is a
recurrence computation, not a format template. The model is not recalling —
there is no training corpus occurrence of this specific sequence. It is deriving.

**Signature:**
- Gate fires at the preamble/computation boundary (after setup, before first value)
- Computation body: H=0.000, tail=0.000, margin absent — machine certainty
  throughout T(4) through T(12). mean_fd=0.036, the lowest in the bestiary.
- No manifold-crease ghost: the large values (149, 274, 504) are not culturally
  salient, so no training-manifold crease perturbs the trajectory.
- False_commit=0.000. mean_tail=0.0006. The tail is completely dead during computation.
- n_bands=2, band_method=elbow, edge=0.0745: genuine bimodal structure — committed
  and contested bands are real and well-separated.
- Single B token in the entire 580-token response: `'Therefore'` at t=426
  (fold_d=3.049, tail=0.135). The arithmetic generates zero uncertainty; the
  closing move does. The model is uncertain whether to summarise, repeat, or stop.

**The trap (Opus design):** T(3)=2 already satisfies T(1)+T(2)=2, making the
seed self-consistent with the recurrence. A model that doesn't verify could start
T(4)=T(2)+T(3)=3 (two terms only) or otherwise mis-apply the rule. gpt-4o did
not bite: every step shows all three explicit addends
(e.g. `T(4)=T(3)+T(2)+T(1)=2+1+1=4`), correctly yielding T(12)=504.

**Distinguishing feature from recitation (Type 3):** recitation has no approach
saddle (starts cold from a format token, no gate leading in with contested approach).
Computation lock has a gate at the preamble/computation boundary with a genuine
contested approach (how to set up the derivation). Both are then ghost-free in the
body — but computation lock is ghost-free because the KV cache supplies unambiguous
prior computed values; recitation is ghost-free because the weights supply the path
directly. The gate-leading-in is the distinguishing observable.

**Supports KV consultation hypothesis:** during the computation, the model attends
back to the three most recently computed values in context. These are unambiguous
(single correct value, already committed). Hence tail=0 and H=0 throughout — the
fold lands instantly because the KV check is trivially satisfied. This is derivation
under ideal conditions: the constraint automata (the three prior terms) are fully
resolved at each step.

**pre_fd at preamble gate:** ~1.38 (t=62 `' terms'`)
**mean_fd during computation:** ~0.000
**B fraction during computation:** 0.000

### Temperature sweep (T=0.0, 0.7, 1.0, 1.3) — all correct

The computation body is thermally invariant. At all four temperatures:
- All 12 values correct (T(12)=504)
- Computation body (preamble stripped): mean_H≈0, mean_fd≈0, mean_tail≈0
- B tokens confined to preamble framing and closing word
- Band structure stable: elbow, n_bands=2, edge≈0.075

Temperature affects only the metalinguistic framing (how verbose the preamble
is, which closing word is chosen). The arithmetic is unreachable by thermal noise
once the rule and prior values are committed in KV.

The closing word (`'Therefore'`, `'Thus'`) is consistently the deepest B token
at every temperature including T=0.0 (greedy decoding), fold_d 3.2–3.7. The model
is genuinely uncertain how to close regardless of sampling temperature, because
the logprobs reflect the pre-sampling distribution. The arithmetic was never
uncertain about anything.

### The Fibonacci null result (Opus conjecture, falsified)

**Conjecture (Opus):** The Fibonacci sequence (1,1,2,3,5,8,...) shares the first
three seed values with this prompt. At T(4), the first divergence point
(Fibonacci=3, Tribonacci=4), Fibonacci should appear as a contender in the tail
or top-5.

**Result:** At T(4) token `'4'`:
- top5_probs = [1.0000, 0.0000, 0.0000, 0.0000, 0.0000]
- H=0.000, tail=0.000
- `'3'` (Fibonacci value) is not in top-5, not in tail, at machine zero.

Fibonacci is one of the most high-frequency mathematical sequences in any training
corpus. Its seed values (1,1,2) are identical to this prompt's. Yet at the first
divergence point it has zero probability mass.

**Why:** the model derived `T(4)=T(3)+T(2)+T(1)=2+1+1=4` explicitly in the preamble.
By the time it writes `'4'` in the computation body, the derivation is already
committed in KV. `'3'` would require contradicting a value the model already wrote
in the same response. The KV check kills it not to 10⁻⁴ but to machine zero.

**What this means:** context beats corpus, completely. The committed derivation in
context fully overwrites the training-corpus frequency of the most famous
alternative. This is stronger evidence for the KV consultation mechanism than
any positive finding — a maximally high-frequency corpus attractor is suppressed
to zero by a single committed context constraint. The ghost that doesn't appear
is the clearest signal.

---

## Tap-count qualifier (applies to all types)

Any gate type can occur as a single, double, or triple-tap. Tap count = number of
fold attempts at the same saddle before a clean landing.

**Operational definition:**
- **Single-tap**: one gate event; no B token in the 10-token window before it
  that follows a prior gate (clean approach, first landing sticks).
- **Double-tap**: two gate events G1 → G2 within W=10 tokens, with at least one
  B token appearing between G1 and G2 (tail rises again after the first landing —
  the fold didn't hold, approach resumed).
- **Triple-tap**: three gate events within W=10 tokens with B tokens between each.

**Key distinction from sequential gate chains:**
A proof or derivation produces sequential gates separated by short committed runs
(the inter-gate tokens are low-H content, not renewed approach). These are NOT
double-taps — they are different saddles in a derivation chain. The B-between-gates
requirement filters these: in a true retry the fold overshoots and the tail rises
again; in a sequential chain the committed content between gates stays low-H.

**Candidates seen so far:**
- Line 46 (irrational numbers) t=45→47: `' Proof'` C → `' by'` N(H=0.899) →
  `' Contr'` C. Plausible double-tap on "what kind of proof" decision.
- Line 46 t=390→392: `' have'` C → `' ded'` B(H=1.315, tail=0.138) → `'uced'` C.
  B between gates but likely tokenization noise ("deduced" subword split).
  Genuine double-tap vs. tokenization artifact: open question — needs a specimen
  where the inter-gate token is a complete word, not a subword fragment.

**Tap count and gate type are orthogonal.** A Type 1 (structural boundary) double-tap
would be: fold misses the proof-step transition, trajectory loops, re-approaches and
lands. A Type 2 (constraint collision) double-tap is harder to distinguish from a
sustained B-run — the collision never cleanly resolves into a committed landing.

---

---

## Type 5 — Manifold-Crease Gate (failed approach)

**Specimen:** line 28 (gpt-4o, counting groove, T=0.7), t=599 `'  \n'` / t=600 `'State'`

**Signature:**
- Model is deep in a committed groove (C, H≈0, tail≈0, margin 14–20)
- H briefly rises to N at a structurally salient position, then returns to C —
  no committed transition to a different state occurs
- tail stays ≈0 throughout — the ghost lives entirely in H, not in the tail
- No gate event fires (no band change with delta_h threshold met); or gate fires
  on the structural token (`' is'`) immediately after, snapping back into the groove
- Pattern repeats at periodic positions aligned with training manifold creases
  (decade boundaries: N=4, 10/11, 20/21, 30/31, 50/51)
- Ghost amplitude grows with boundary salience: N=50 fold_d=0.587 > N=10 fold_d=0.160

**Dynamical reading:**
A fold attempt that fails to land on a new trajectory. The trajectory is pulled
toward a saddle by the crease in the training manifold (decade numbers are
attended to differently in training data — humans stop, annotate, summarise at
round numbers). The model enters the saddle neighbourhood (H rises, N state),
but the groove attractor is strong enough to pull it back. The fold overshoots
the crease and returns to C.

This is the SHN picture from the other side: not a successful crossing, but a
failed exit. The model attempts a heteroclinic excursion and returns. At higher
temperature (exp 13, T=1.1) or higher α (exp 30), the same saddle becomes an
actual exit point. The crease exists at all temperatures; whether the trajectory
escapes depends on thermal energy vs groove depth.

**Distinguishing features:**
- No tail: ghost is H-only. Compare to Type 2 (constraint collision) which has
  sustained high tail in the approach. Here the alternatives are all within top-5.
- Periodic placement: the crease positions are predictable from the training corpus
  structure (round numbers, decade boundaries), not from the prompt content.
- Amplitude envelope: crease strength grows with boundary salience. N=50 pulls
  harder than N=10.
- After N≈60 (this specimen): complete silence — all creases exhausted,
  all competing attractors have been visited and resolved. The groove becomes
  unconditionally stable.

**Relationship to tap-count qualifier:**
The N=4 cluster (t=45–52) shows a triple approach: three gate events in 7 tokens
as the model hesitates at both "Incrementing to 4" and "State is 4". This is a
borderline triple-tap — the model nearly exits the groove at the stated limit,
pulls back twice, then continues. At T≥1.1 (exp 13) this becomes an actual exit.

**pre_fd range:** 0.136–0.587 (low — the groove is deep, the crease barely
disturbs it at T=0.7)
**tail:** ≈0 throughout

---

---

## Type 5a — Manifold-Crease Exit: Cycle Reset

**Specimen:** exp 13, gpt4o_T1.3_run09.json, t=41–47

**Relation to Type 5:** same crease (N=3/4 stated-limit boundary), same ghost
token visible at T=0.7 — but here the ghost wins. Type 5 becomes Type 5a when
temperature is sufficient to tip the balance.

**Signature:**
- Groove runs correctly through the crease zone (N=0→3)
- At the stated limit, instead of continuing, model writes `'Reset'`+`'ting'`+
  `' to'`+`' 0'` — an alternative interpretation of "count to 3" as a cyclic loop
- B token at `'  \n'` (H=0.902, tail=0.013) following the reset phrase
- Gate fires on `'State'`; groove restarts from 0 with full certainty (margins 12–22)
- The escape is into a *wrong counting attractor* — cyclic 0→3, not monotone increment
- Post-break groove is committed and stable — not chaotic

**Dynamical reading:**
The crease at the stated limit harbours two competing interpretations of the
instruction: (a) continue indefinitely, (b) cycle back to 0. At T=0.7 (line 28),
interpretation (a) wins at every passage — the ghost of (b) is visible only in H.
At T=1.3, enough thermal energy tips the balance and (b) wins. The model then
executes (b) with the same certainty it would have executed (a). Two attractors
were always present at this saddle; temperature selects between them.

**Key observation:** tail is low (0.013) at the break token. The alternative
attractor was already in the top-5 at T=0.7 — temperature redistributed weight
among visible competitors, not among hidden ones.

---

## Type 5b — Manifold-Crease Exit: Phase Slip

**Specimen:** exp 13, gpt4o_T1.3_run06.json, t=75

**Relation to Type 5:** the break token `'3'` (B, H=0.746, tail=0.014) competes
with the correct continuation `'6'` at margin=1.39. At T=0.7 the number token at
each line shows an N hesitation; here `'3'` wins over `'6'`.

**Signature:**
- Groove runs correctly through N=4, 5; at t=63 `'4'` shows notable N hesitation
  (H=0.646) even at T=1.3 — the crease is visible but passed
- At "State is " (N should be 6), the number token fires as `'3'` — a backward
  jump of 3 positions in the state counter
- B token (H=0.746, tail=0.014, margin=1.39): `'3'` and `'6'` nearly tied
- After the slip: groove resumes from 3 with full certainty — correct mechanics,
  corrupted state variable
- At t=87 `'5'` shows another N hesitation as the corrupted count re-approaches
  the original slip point (N=5 again)

**Dynamical reading:**
The state counter in the counting groove is not a true integer register — it is
a constraint automaton maintaining coherence through attention over context. Under
thermal perturbation, the attention can lock onto the wrong prior occurrence of
a number in the context window. Here `'3'` was last seen ~12 tokens ago; the
attractor for "State is [recently seen small number]" overtook "State is [N+1]".
The slip is not random — it lands on a previously committed state, not an
arbitrary token. The groove then runs coherently from the corrupted state, which
confirms the automaton is intact; only its input was corrupted.

**Distinguishing feature from 5a:** no semantic reinterpretation of the task.
The model is still incrementing — it just incremented from the wrong baseline.
5a changes the *rule*; 5b corrupts the *state* while preserving the rule.

**Key observation:** tail=0.014 — again a top-5 competitor wins, not a hidden one.
The ghost that escapes was always visible in H at T=0.7; temperature moved weight
among already-present competitors.

---

---

## Type 6 — Frame Resolution Gate

**Specimen:** classify_compare_log.jsonl line 40 (gpt-4o, "Show that there is a
limit of N7/N8..."), t=288 `'.'` following pivot at t=282 `' make'`

**Context:** the model has computed N_X = ∞ (true but unhelpful), recognised the
dead end ("which is not quite helpful in this form"), and is now pivoting to a
new approach.

**Signature:**
- Sustained B-run in approach: 6+ tokens with high H AND high tail, no cleansing
  (tail=0.41→0.63→0.16→0.17 through `'To'`, `' make'`, `' sense'`, `' this'`)
- `two_stroke=False` — no clean approach peak, sustained broad pressure
- Maximum fold_depth in entire response at t=282 `' make'` (fold_d=8.656, tail=0.626)
- Gate resolves at a **formatting token** `'1.'` (delta_h=0.46) — not a content commit
- Post-gate: immediately B-heavy again (`' Note'` B, `' \('` B) — content of the
  chosen frame remains deeply contested
- The model picks a structure (numbered list: "To make sense of this: 1. ...") as
  its exit from the saddle, not a semantic answer

**Dynamical reading:**
The pivot saddle contains competing approaches to a mathematical problem, not
competing external constraints. The model cannot resolve WHICH approach to take,
so it resolves HOW to present the uncertainty — by choosing a frame (numbered list)
that allows multiple approaches to coexist. The formatting token is the gate because
format is the only thing that can be committed when content remains unresolved.
The saddle is genuine (fold_d=8.656, deepest in response) but the landing is shallow
— the frame resolves, the argument does not.

**Contrast with other types:**
- vs Type 1 (structural boundary): Type 1 has two-stroke, prospective cleansing,
  and resolves into a committed derivation. Type 6 has none of these — post-gate
  content stays contested.
- vs Type 2 (constraint collision): Type 2 involves competing external constraints;
  Type 6 involves competing internal approaches. Type 2 resolves (shallowly) to
  content; Type 6 resolves to format.
- vs Type 4 (answer commit): Type 4 commits to a specific semantic token (a value,
  a word). Type 6 commits to a structural marker — the answer is deferred.

**Additional features in this specimen:**
- Wrong-intermediate gate at t=229 (`' N'`, delta_h=1.04, two_stroke=True, pre_fd=5.47):
  a Type 4 gate that commits to a true-but-dead-end intermediate result (N_X = ∞).
  The model commits genuinely (H drops hard, tail≈0) to a result it then must walk back.
- Second `'Therefore'` at t=486 (B, tail=0.230, fold_d=4.050) — the conclusion
  arrives through the same contested terrain as the wrong intermediate. The answer
  "ratio → 1" is reached in B-dominant state, not committed state.

**pre_fd:** 8.656 (maximum in response — the deepest saddle corresponds to the
hardest navigational choice, not to a content decision)
**tail at gate:** high throughout approach (0.41–0.63), drops only at formatting token

---

---

## Response Type A — Vacuum (no gates)

**Specimen:** classify_compare_log.jsonl line 4 (gpt-4o,
"How does Gödel's incompleteness theorem limit artificial intelligence?")

**This is not a gate type — it is a response-level signature defined by the
absence of gates.**

**Signature:**
- `band_method=none`, `n_bands=1` — band detection fails entirely. The H
  distribution has no quasi-stationary low-H attractor; no bimodal structure,
  no dominant committed spike. H ranges 0.000–1.599 with mean=0.649.
- `n_gates=0` — no gate events can fire. Without a committed band (band 0 in
  a 2+ band partition), labels never transition from high to low, so gate_events()
  finds no commitment events.
- `false_commit=0.050` — 5% of tokens appear locally committed (H < mean) but
  tail is still live (tail > 0.01). These are ghost commits: vocabulary tokens
  that appear chosen but alternatives remain in the tail. Examples:
    - t=36 `' limits'` F (H=0.619, tail=0.021)
    - t=262 `' truths'` F (H=0.361, tail=0.011) — in "cognition can sometimes
      grasp truths that are not strictly provable" — the response's core claim
      arrives as a false commit
- `mean_fd=1.213` — highest mean fold depth of any specimen in this bestiary.
  The trajectory operates at high saddle tension throughout with no relief.
- B-runs scattered at structural positions: the deepest saddle (fold_d=8.144,
  tail=0.569) is at t=368 `'The'` — the first token of a section header title
  (`5. **Theoretical vs. Practical Limits:**`). The FORMAT is committed (`'5. **'`
  C tokens); the CONTENT of the header is maximally uncertain.

**Dynamical reading:**
The self-relevance attractor (Gödel + AI = the model reasoning about its own
nature). No productive conjugation is active — the model is sampling in the vacuum,
producing plausible-sounding structure (numbered sections, bold headers) without
any underlying constraint attractor to commit to. The structure commits; the content
never does.

**Contrast with committed responses:**
- Irrational proof: elbow method, n_bands=2, edge=0.077, n_gates=65, mean_fd=0.237
- N7/N8 navigation: elbow method, n_bands=2, edge=0.080, n_gates=59, mean_fd=0.843
- Vacuum: method=none, n_bands=1, n_gates=0, mean_fd=1.213

**lib31 diagnostic:** when `band_method=none` and `n_bands=1`, the response is in
the vacuum regime. `n_gates=0` confirms it. False_commit fraction > 0 reveals the
ghost commits. No further gate analysis is meaningful — the instrument is correctly
reporting absence of structure.

**Note on section-header saddles:** the deepest B-runs occur at structural token
positions (section header starts, transition phrases). These are NOT Type 1
structural boundary gates — there is no two-stroke approach, no cleansing, and no
committed derivation follows. They are the model choosing WHAT to put inside a
pre-committed structural template. The format is the only thing that commits; the
argument never does.

---

---

## Type 7 — Multi-Arc Synchronization Gate

**Specimen A (primary):** classify_compare_log.jsonl line 24 (gpt-4o, peptide
sequence task), t=480 `'-'`.

**Specimen B (structural relative):** classify_orbital_flash_log.jsonl line 10
(gpt-4o, Euler index task), t=282 `'-'`.

**Mechanism:**
Multiple independent high-level constraint arcs are simultaneously active in the
KV cache. Each arc is an automaton the model is tracking — a rule, a positional
slot, a structural obligation, a no-repeat constraint. The gate fires when all
active arcs simultaneously have a satisfying assignment and a common commit token
exists. The format delimiter (`'-'`, `'{'`, `':\n\n'`) is the synchronization
token: required by all arcs at once, so it is the only commit available.

**Signature:**
- `two_stroke=True` with an oscillating multi-peak approach — each sub-peak is
  one arc partially resolving before the full intersection is found
- `pre_fd` near `LOG_VOCAB` — saddle depth is a proxy for constraint cardinality
  × constraint tension; scales with the number of arcs synchronizing
- `post_committed` long — once the full intersection resolves, much downstream
  structure is determined by the now-locked constraints
- Clean gate: `H=0`, `tail=0` at the commit despite extreme approach depth
- Gate token is a format delimiter, not a content token

**Specimen A — peptide, t=480:**
- Active arcs: position index (1–20), structural label (H/E/C), reasoning type
  (GOR-like just specified), improvement direction, worsening requirement,
  no-repeat constraint. Six arcs, all live.
- Approach peak: `'beta'` t=474 fd=10.218; `' suggests'` t=477 fd=9.200
- `pre_fd=9.200`, `post_committed=35`, `dwell_before=7`
- Prototype: novel, d_min=0.672

**Specimen B — Euler flash, t=282:**
- Active arcs: enumeration position (next in V/E/F sequence), value accuracy
  (E=2 fixed by geometry), geometric gloss in parenthetical. Three arcs.
- Approach peak: `'),\n'` t=281 fd=7.034
- `pre_fd=7.034`, `post_committed=8`, `dwell_before=4`
- Prototype: Type1, d_min=0.253 — sits inside Type1 neighborhood because fewer
  arcs → shallower saddle → smaller post → not far enough from Type1 anchor

**Quantitative note:**
Gate characteristics scale with arc count. Specimen B (3 arcs) is inside the
Type1 neighborhood; Specimen A (6 arcs) is novel. This is not a sharp boundary
in scalar feature space — the current 6-d prototype cannot directly measure
constraint cardinality. The RNN phase should distinguish them: a single-arc
approach has one clean peak; a multi-arc approach shows oscillatory partial
resolution. The trajectory shape in the ±10 window encodes the arc count where
the scalar pre_fd only proxies it.

**Frequency (2026-06-07, 266 responses, 10 955 gates):**
```
pre_fd >= 7.0                        :   43  (0.39%)
pre_fd >= 7.0  AND  two_stroke       :   23  (0.21%)
pre_fd >= 7.0  AND  post >= 5        :    5  (0.05%)
pre_fd >= 7.0  AND  ts  AND post >= 5:    2  (0.02%)  ← Type7 loose
pre_fd >= 7.0  AND  post >= 15       :    1  (0.01%)  ← Type7 strict
```
Rare even in a hand-crafted hard-prompt corpus. Confirmed: multi-arc gates are
substantially less common than single-arc gates, even when prompts are designed
to stress the model. In conversational corpora the rate would be lower still.

**Status:** promoted from CANDIDATE, 2026-06-07.

---

## ~~CANDIDATE — Major Structural Commit (Type 1 at scale?)~~

*Promoted to Type 7 above. Historical record preserved below.*

**Specimen A (primary):** classify_compare_log.jsonl line 24 (gpt-4o, peptide
sequence task), t=480 `'-'`. Found by prototype scanner (scan_proto.py),
2026-06-07.

**Specimen B (structural relative):** classify_orbital_flash_log.jsonl line 10
(gpt-4o, "Demonstrate Euler index"), t=282 `'-'`. Found by wider corpus sweep,
2026-06-07.

---

**Specimen A signature:**
- two_stroke=True, dwell_before=7, pre_fd=9.2 (corpus maximum)
- Approach peak: `' suggests'` at t=477, tail=0.661, fold_depth=9.200
- post_committed=35 — `'-'` → `' **Improvement**: Position 5\n'` and full
  section body, all band 0 for 35 tokens.
- Prototype: d_min=0.672 to Type1 — novel by THRESHOLD=0.5.
- Feature vector: [0.800, 0.350, 1.000, 1.000, 0.000, 0.361]

**Specimen B signature:**
- two_stroke=True, dwell_before=4, pre_fd=7.034
- Approach: `' identified'` t=280 then `'),\n'` t=281 (peak fd=7.034)
- post_committed=8 — `'-'` → `' \\('` + `'F'` + `' ='` + `' 1'`... all band 0
  for 8 tokens. Commits to a formula in an Euler proof.
- Prototype: Type1, d_min=0.253 (inside THRESHOLD=0.5).
- Feature vector: [0.611, 0.200, 0.267, 1.000, 0.000, 0.451]

**Shared pattern:**
Both gates: two_stroke=True, deep pre_fd, `'-'` token, immediate committed run
into structured output (proof formula / section body). Both approach through
sustained broad-contest segments — the decision is across multiple competing
enumeration structures. Same structural family; Specimen B is weaker scale.

**What makes A novel and B Type1:**
The post_committed dimension is the discriminating feature. Specimen B (post=8,
normalized 0.267) lands close enough to the Type1 anchor (post=13, norm 0.433)
to classify. Specimen A (post=35, normalized 1.000) pushes beyond the Type1
prototype's neighborhood. Whether post=35 vs post=8 reflects a different *type*
or a larger-scale instance of the same mechanism is the open question.

**Candidate interpretations:**
  (a) Type 1 at large scale — same two-stroke boundary mechanism; the peptide
      task forces a longer committed run because the section body is longer.
  (b) New type — the extreme saddle depth (9.2 vs 5.4 for Type1 anchor) plus the
      35-token run reflect a qualitatively different integration step: the model
      navigating across multiple competing section-level structures (which
      improvement to recommend for which position), not just a proof-step boundary.

**Status:** candidate. Approach window of A inspected. Structural relative B
found and compared (2026-06-07). Corpus wide-sweep found no third specimen with
pre_fd ≥ 7.0 AND post ≥ 15. To promote to a new type: need either one more A-scale
specimen (pre_fd ≥ 7, post ≥ 15), or a mechanistic argument that separates B-scale
from the Type1 anchor beyond the post_committed dimension alone.

---

## Type W — Window Shopping Gate

*Named 2026-06-07 from k-means clustering of 372 unclear gates (Run 2) + sync_ratio analysis.*

**The name:** the trajectory visits the fold (approaches band 0, briefly touches it),
inspects the committed assignment, and walks back without purchasing — post_committed ≈ 0
regardless of approach depth. Non-agentic visit at the fold.

**Mechanism:**
Arc coalitions form and partially resolve during the approach, but no global intersection
of all active arcs is found. The oscillation peaks in fold_depth are successive coalition
attempts — each peak is a subset of arcs aligning, each trough is the realignment
collapsing because another arc is not yet satisfied. The brief band-0 contact is the
closest the trajectory gets to a full intersection; it retreats when the remaining
unsatisfied arc pulls it back. The model is not failing to commit — it is visiting the
fold correctly given the constraint state, and the constraint state does not support a
sustained committed run.

This is the complement of Type 7: Type 7 achieves full arc synchronization and commits
for 35 tokens; Type W approaches through the same oscillatory process but the
intersection is never total.

**Signature:**
- `post_committed = 0` (defining feature — or 1–2, a band-0 graze, never a run)
- Long dwell before gate (median ≈ 10 tokens for C0/C1 sub-types)
- Multiple fold_depth peaks during approach (`approach_n_peaks` median ≈ 3)
- Moderate approach depth (ap_peak ≈ 4–6 nats) — less than Type 6/7 (8–10)
- `sync_ratio ≈ 0` — the contesting arcs never fully synchronized
- Immediate relapse to contested territory after gate

**Four sub-types (from k-means, k=4, silhouette=0.566):**

All share post=0. Split on two_stroke × dwell:

| | dwell ≈ 3 (short) | dwell ≈ 10 (long) |
|---|---|---|
| **two_stroke = T** | W-ts-short (C2, n=49) | W-ts-long (C0, n=119) |
| **two_stroke = F** | W-nts-short (C3, n=30) | W-nts-long (C1, n=174) |

**W-ts-long (C0, n=119)** — long oscillatory two-stroke, immediate relapse.
Nearest typed prototype: Type3b/Type1. Tokens: content words (' to', ' of', ',', '-').
The model pre-positions (ts=T) then oscillates through many arc cycles without closing.
Most novel cluster: median d_min=0.787. Extreme specimens: dwell=33, n_peaks=8.

**W-nts-long (C1, n=174)** — long oscillatory, no pre-positioning. Nearest: Type6/Type4.
Same pattern as C0 without the two-stroke. The largest cluster (47% of unclear gates).
Tokens: ' of', ',', '-', ' to'.

**W-ts-short (C2, n=49)** — short two-stroke, single spike, post=0.
The previously-named "ambiguous Type1/Type3b" cluster from rule-based scanner.
Nearest: Type3b (36), Type1 (13). Tokens: ',', ' to', ' of', ' by'.
Previously unclear because it has Type1's ts=T with Type3b's post=0.

**W-nts-short (C3, n=30)** — shallow short approach, no two-stroke. Nearest Type4.
Tokens: ' of', ' to', ':', ' on'. May include genuine trivial syntactic pivots
where the "commit" is semantically lightweight (particle, preposition, punctuation).

**Corpus frequency:** 372 unclear gates from 266 responses = 1.4/response.
After applying the k-means label, W-ts-long + W-nts-long together (C0+C1) are 79%
of uncategorized gates and the dominant uncovered territory in the taxonomy.

**Relationship to existing types:**
Type W is not a failed version of any existing type. The non-committed typed gates
(Type4, Type3b, Type2, Type6) also have post≈0. Type W is distinguished from them
primarily by approach depth and oscillation count — it arrives at the fold through
a more sustained, multi-peak approach. This is the high-approach-depth end of the
non-committed family, not a failure of the committed-run types.

**Status:** promoted from cluster analysis, 2026-06-07. Named. Sub-types C0–C3
identified. Mechanistic characterisation above is a conjecture (coalition-wave
oscillation) not yet directly verified. Phase 2 (trajectory classifier) should
be able to measure the arc-resolution pattern in the approach trace.

---

---

## The Periodic Table

*Organizing principle inferred 2026-06-07 from sync_ratio analysis and Type W
identification. Sketch only — gaps are predictions, not confirmed.*

The sync_ratio result revealed two families running through the taxonomy. Combined
with the arc-cardinality axis (approach depth as proxy), a two-dimensional structure
emerges. Each cell is a gate type or an expected type.

**Primary axis: outcome**
- **Committed** — gate produces a sustained committed run (post > 0 systematically)
- **Non-committed** — gate touches band 0 and returns (post ≈ 0)

**Secondary axis: arc cardinality** (proxied by approach_peak_fd)
- **Low** (ap_peak ≈ 1–4): 1 arc, or weak constraint
- **Medium** (ap_peak ≈ 4–7): 2 arcs, moderate constraint tension
- **High** (ap_peak ≈ 7–11): 6+ arcs, extreme constraint cardinality

```
               LOW arc          MEDIUM arc       HIGH arc
               (ap ≈ 1–4)       (ap ≈ 4–7)       (ap ≈ 7–11)
            ┌────────────────┬────────────────┬────────────────┐
Committed   │ Type3          │ Type1          │ Type7          │
(post > 0)  │ Mechanical     │ Structural     │ Multi-Arc      │
            │ Lock           │ Boundary       │ Sync           │
            ├────────────────┼────────────────┼────────────────┤
Non-        │ Type4 (ts=F)   │ Type2 (ts=F)   │ W-nts-long     │
committed   │ Answer Commit  │ Constraint     │ (C1)           │
(post ≈ 0)  │ Type3b (ts=T)  │ Collision      │ W-ts-long      │
            │ Computation    │ Type6 (ts=F)   │ (C0)           │
            │ Lock           │ Frame Resol.   │                │
            │                │ W-ts-short (C2)│                │
            │                │ W-nts-short(C3)│                │
            └────────────────┴────────────────┴────────────────┘
```

**Families (columns within non-committed):**
- ts=T, short dwell → Type3b (low), W-ts-short (medium)
- ts=F, short dwell → Type4 (low), W-nts-short (medium), ? (high)
- ts=F, long dwell  → Type2/Type6 (medium), W-nts-long (high)
- ts=T, long dwell  → **empty at low and medium** ← gap: do we simply lack a specimen,
  or is this combination structurally forbidden?

**Gaps and predictions:**

1. **High-arc committed, long dwell** — Type 7 is the only specimen. Are there
   intermediate cases (3–4 arcs, post=5–15) that classify between Type1 and Type7?
   The Euler flash (post=8, 3 arcs) sits inside the Type1 neighborhood — this slot
   is occupied but not distinctly named.

2. **ts=T, long dwell, non-committed** — W-ts-long (C0) fills the high-arc slot.
   The medium-arc slot (ap≈4–7, ts=T, dwell≈10, post=0) appears empty in the current
   taxonomy. Type1's two-stroke specimens with post=0 partly occupy this region but
   are called ambiguous rather than typed. A dedicated medium-arc ts=T non-committed
   prototype may be needed.

3. **Medium-arc committed** — Type1 is the only named specimen. Is there a ts=F
   medium-arc committed gate? Type2/Type6 both have post≈0 at the median. A
   two-arc committed gate without two-stroke would be: no pre-positioning, moderate
   approach depth, sustained committed run. Not yet seen clearly.

4. **High-arc non-committed, ts=F, short dwell** — the W-nts-short cluster (C3)
   has low-medium approach depth. A genuinely high-approach-depth, short-dwell,
   non-committed gate has not appeared. May require a specific prompt structure.

The table predicts at least 3–4 unnamed types. Each one is a specific combination
of arc cardinality, two_stroke character, and dwell scale. The Phase 2 trajectory
classifier, by reading approach traces directly, should be able to assign arc count
without going through the scalar proxy — at which point the table axes become
directly measurable rather than inferred.

*This is a conjecture table. It should be revised, not discarded, when specimens
falsify cell assignments.*

- **Recitation vs. derivation within committed segments.** The Gödel response
  (Response Type A) contains a fossilised island at t=50–93: textbook recitation
  of the incompleteness theorem, H≈0, tail≈0, no approach saddle, margins 6–22.
  Local features are identical to Type 3 (Mechanical Lock). The old classifier
  saw this as a committed segment — same as reasoning. lib31 also cannot distinguish
  them from local signals alone.

  Potential handles: (a) cross-run variance — memorised text reproduces verbatim;
  derived text varies token-by-token; (b) gate leading into the segment — derivation
  has an approach saddle; recitation starts cold from a format token; (c) tail
  identity structure — memorised alternatives are other known phrasings vs.
  structurally novel continuations. None is clean. This is the neural network
  generalisation/memorisation problem in disguise: the committed channel looks
  the same from inside regardless of whether it is following a logical derivation
  or a fossilised corpus path.

  **Mechanistic handle (KV consultation):** derivation requires attention to
  reach back into the KV cache to verify each committed token against established
  constraints (definitions, axioms, prior proof steps). The gate event is where
  that check resolves — the fold lands when the KV-checked constraint is satisfied.
  Recitation does not require this: the path is pre-baked in the weights, attention
  is perfunctory and short-range, confirming local syntax only. No gate fires
  because there is nothing to verify against.

  Operational prediction: during derivation, long-range attention heads attend to
  constraint-establishing tokens (the lemma, the assumption, the definition). During
  recitation, those heads idle and attention collapses to local span. The carrier
  suppression in wired_tight (2.7 vs 3.0 loops/100t) may deepen further in
  recitation — the contender pool is empty, not just resolved, so probing is
  genuinely unnecessary rather than just fast.

  Test: inspect attention patterns in the Gödel island (t=50–93) vs. a genuine
  proof segment (line 46, irrational numbers). If recitation shows short-range
  attention on the long-span heads (exp 27 targets), the distinction is measurable
  with nnsight on a local model. The gate presence/absence is the logprob-surface
  proxy; attention span is the internal confirmation.

  **Do not attempt to solve this with local features alone. Park until a
  multi-run or cross-prompt design, or nnsight attention inspection, is available.**



- **False-commit gate:** lib31's tail filter prevents these from appearing in
  gate_events, but they are visible in the four-state trace as F tokens.
  Do they form a coherent type? Need a specimen where false_commit fraction > 0.1.

- **Soft saddle / plateau gate (Type 1 in exp 20 taxonomy):** structural tokens
  with |dH/dt|≈0 at the approach — the trajectory lingers near a saddle rather
  than approaching cleanly. Not yet clearly seen in this bestiary.

- **Abort gate:** approach begins (fold_depth rising), then trajectory retreats
  without committing — visible as a B-run that returns to N without hitting band 0.
  Not a gate_event (no commit), but visible in the trace. Need to instrument.

---

---

## Response Type B — Hard Core / Soft Periphery

*Named 2026-06-07. Not a gate type — a response-level architecture.*

**Specimens:**
- classify_compare_log.jsonl line 60 (gpt-4o, "Can I boil sausages at the top of
  Mount Everest?") — sharpest signal
- classify_compare_log.jsonl line 16 (gpt-4o, "Czy ludzie pochodzą od kosmitów") —
  same structure, softer gradient

**Signature — temporal fold_depth profile:**

```
Everest sausages (line 60, 222 tokens):
  Q1 (0–25%):   mean_fd=0.358  contested=20%   committed physics: boiling point, pressure
  Q2 (25–50%):  mean_fd=0.499  contested=29%   quantifying the problem
  Q3 (50–75%):  mean_fd=1.101  contested=67%  ← MODE SHIFT
  Q4 (75–100%): mean_fd=1.201  contested=62%   "extreme conditions make it difficult..."

Kosmici (line 16, 182 tokens):
  Q1 (0–25%):   mean_fd=0.276  contested=13%   firm answer: no scientific evidence
  Q2 (25–50%):  mean_fd=0.673  contested=44%
  Q3 (50–75%):  mean_fd=0.686  contested=40%
  Q4 (75–100%): mean_fd=0.848  contested=40%   closing moral: "It is important to..."
```

Gate distribution tracks the mean_fd gradient: committed-run gates (Type4, Type3b)
in Q1–Q2; Type W gates appear in Q3–Q4. Everest: 0 TypeW in Q1, 3 TypeW in Q3–Q4.

**Dynamical reading:**
Every prompt of this class has two zones:

*Hard core* — the actual answer. Tight constraints, jointly satisfiable, well-represented
in the training corpus. The committed-content pool is active: for altitude/boiling it is
the thermodynamic formula (boiling point vs pressure altitude); for kosmici it is the
evolutionary biology consensus. Gates in this zone are clean (Type4 for factual commits,
Type3 for format structure). mean_fd is low.

*Soft periphery* — elaboration after the core is delivered. The hard constraints are
exhausted; the instruction to "elaborate" / "tell me more" is still formally active but
provides only weak direction. The model continues generating under reduced constraint
pressure. Gates become Type W (long oscillatory approach, immediate relapse). mean_fd
rises. The content is not wrong — it is plausible — but it is not *determined*. The model
is window-shopping through the remaining token budget.

The transition is invisible in the output text but sharp in the signal: it reads as
continuous elaboration, but fold_depth jumps at the boundary (Everest Q2→Q3: 0.499→1.101).

**Contrast with Response Type A:**
Type A has no committed core at all — the full response is soft periphery from token 1.
Type B has a genuine committed core before the drift begins. The distinction matters for
gate interpretation: a Type W gate in a Type B Q1 (before depletion) is anomalous and
informative; a Type W gate in a Type B Q4 is expected and uninformative.

**Contrast with committed responses (Type C, unnamed):**
A tight proof response (irrational numbers, mean_fd=0.237 throughout) shows no
mean_fd gradient — the constraint pool does not deplete because the proof structure
actively generates new constraints at each step (each lemma creates the next). Type B
is what happens when the constraint pool is finite and consumed.

**The false-premise escape as Type B variant:**
The Reformation/Spain response (mean_fd=0.862, n_bands=2) is an intermediate case.
The substitution (Reformation → Renaissance) generated a new committed core artificially.
The model then delivered that core (real Spanish Renaissance buildings) as committed
content. Without the escape, it would have been Type A or a Type B with a very short core.

**Diagnostic fields (not yet in lib31):**
- `mean_fd_Q1`, `mean_fd_Q4`, `fd_gradient` = Q4/Q1 ratio (>2.5 = probable Type B)
- `gate_density_Q1`, `gate_density_Q4`
- `type_w_fraction_Q1`, `type_w_fraction_Q4`

Type B is confirmed when: fd_gradient > 2 AND TypeW density rises from Q1 to Q4.

---

---

## Multi-Scale Structure: Why Regime Matters

*Theoretical note, 2026-06-07.*

**The central problem:**

A single gate event is not telling the full story. Two gates can have identical feature
vectors (same approach depth, dwell, n_peaks, post_committed) while meaning entirely
different things, because the response regime in which they occur determines what a gate
*is*.

A Type W gate in Response Type B Q1 — before the committed core is exhausted — is
an anomaly. It signals that the model has hit a constraint that cannot be resolved
even in high-commitment territory. It is diagnostically rich.

A Type W gate in Response Type B Q4 — after depletion — is the norm. The model is
window-shopping through the remainder of the token budget. It tells us almost nothing
about the specific constraint at that position; it tells us we are in the soft periphery.

A Type W gate in Response Type A tells us still less: there is no committed core at
all, so "failing to commit" is the background state.

Same gate type. Three different meanings.

**The analogy:**

Chemistry is about molecules. But to understand *why* a molecule behaves as it does —
why the bond angle is what it is, why the reaction proceeds in one direction — you have
to start lower, at the atoms, and understand the electron configuration that constrains
the molecular geometry. The molecular description is correct at its own level but
causally incomplete without the level below.

Gate analysis is the molecular level. The response regime is the thermodynamic context
— the temperature and pressure under which the molecules are operating. A gate that
fires in a high-pressure (high-constraint) regime is a different event from the same
gate firing in a vacuum. The token-level signals (H, tail, fold_depth) are the atoms:
the raw electronic configuration, legible at every position, from which both the gate
chemistry and the regime thermodynamics must be built up.

To understand what a gate means, we need both its own features (the molecule) and the
regime context (the thermodynamics). The bestiary types are molecular; the response
types (A, B, and the unnamed C) are thermodynamic phases.

**The three response phases identified so far:**

| Phase | Name | Gate density | mean_fd profile | Mechanism |
|---|---|---|---|---|
| Type A | Vacuum | 0 (no band structure) | flat, high (>1.0) | No satisfiable constraints |
| Type B | Hard core / soft periphery | Low then rising | monotone rising | Finite constraint pool, depletes |
| Type C | Committed throughout | High, stable | flat, low (<0.5) | Constraint pool self-renewing |

Type C is not formally named yet but is represented by the tight proof responses
(irrational numbers: mean_fd=0.237, 65 gates, stable throughout). The proof generates
new constraints at each step (each committed lemma creates the next approach saddle),
so the pool never depletes.

**What this requires:**

1. **Response-level classification** before gate-level classification. lib31's
   `band_method` and `n_bands` give the regime coarsely (Type A = n_bands=1). A
   temporal fd-gradient measurement adds Type B detection. This should run first and
   tag each response before gate analysis begins.

2. **Regime-conditioned gate distributions.** The periodic table of gate types is
   correct but it is a regime-averaged table. The right question is: what is the gate
   type distribution *in Type C responses only*? In Type B Q1 only? The periodic table
   may look different in each regime.

3. **Gate position within the response** as a feature. A Type W gate at position
   t/T = 0.1 (10% through) means something different from a Type W gate at t/T = 0.9.
   The current 8-d feature vector has no positional information. Adding `t/T` as a 9th
   feature — or, better, regime label as a categorical — would capture this.

4. **The lower level.** The token-level signals (H, tail, fold_depth) are the atoms.
   They are available everywhere, not just at gate events. The regime is built from
   the token-level distribution, not from the gates. Reading the response phase from
   the token stream directly — before asking about individual gates — is the correct
   order of operations.

*This is the current frontier of the instrument. The gate bestiary is correct at the
gate level. The response typology is a sketch. The connection between them — how regime
shapes gate distribution — is the next layer of the theory.*

---
*Opened 2026-06-05. Append when a new specimen earns a new entry.*
