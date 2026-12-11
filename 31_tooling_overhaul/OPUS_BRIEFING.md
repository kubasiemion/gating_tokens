# Gate Token Analysis — Briefing for Consultation

*Exp 31, 2026-06-07. Prepared for external review.*

---

## What We Are Looking At

We are analysing the token-by-token logprob surface of GPT-4o responses. At each
token position the model exposes its top-5 log-probabilities. From these we compute
three signals:

- **H** — Shannon entropy of the top-5 slice (nats). High = the model is uncertain
  among its visible candidates.
- **tail** — probability mass outside the top-5 (= 1 − Σ exp(lp)). High = significant
  probability on tokens not even shown.
- **fold_depth** = H + tail × log(vocab_size) — a linear upper bound on the true
  entropy, assuming the tail is uniformly spread over the remaining vocabulary.
  This peaks during "fold attempts": broad-contest states where the model is
  simultaneously uncertain within the top-5 AND has substantial mass elsewhere.

A **gate** is a commitment event: a token where fold_depth collapses to ≈ 0 after
a sustained contested approach. The model was weighing many paths; it just landed on
one. Gate events are detected by requiring: (a) the token enters the low-H band,
(b) the tail simultaneously drops below threshold (ruling out false commits where
H is low but the tail is still live), (c) there is a measurable drop in H relative
to the preceding window.

---

## The Method

**lib31** — theory-native signal library. Key outputs per response:
- Band partition: H is bimodal (committed ≈ 0, contested ≈ 1–2 nats). Edges
  are detected per-run and frozen for comparison.
- Gate events: fold landings with tail filter.
- Per-gate scalars: `pre_fold_depth` (3-token approach max), `dwell_before`
  (length of contested window before gate), `two_stroke` (approach had a
  partial fall before the final commit), `delta_h` (H drop at gate), `tail_at_t`.

**lib31_ext** — extended gate analysis. Adds:
- **Approach profile** over the full `dwell_before` window (not just the last 3 tokens):
  `approach_peak_fd` (true maximum), `approach_mean_fd` (density), `approach_n_peaks`
  (oscillation count — number of local maxima in fold_depth during approach),
  `approach_mean_tail` (sustained tail mass).
- **Committed run quality**: `post_committed` (how many consecutive committed tokens
  follow the gate), `post_h_mean/max` (whether the run is clean or leaky).
- **Exit characterisation**: `exit_h`, `exit_fd`, `exit_sharpness`, `exit_type`
  (hard vs soft) — the character of the first contested token after the committed run.
- **Gate sequence features**: interval from previous gate, whether approaches are
  chained, baseline elevation (persistent arcs).

**Prototype classifier** (gate_proto/) — 8-d normalised feature vector per gate,
classified by nearest-L2-distance to 7 prototype anchors extracted from bestiary
specimens. Unclear = d_min > THRESHOLD(0.5) or ambiguous between two types.

---

## The Type Taxonomy (Gate Bestiary)

Each type is defined by one or more corpus specimens with documented approach
windows. Arc count is our theoretical label for the number of simultaneously active
high-level constraints that need to resolve at the gate.

| Type | Name | Arc count | Signature | Specimen |
|------|------|-----------|-----------|----------|
| Type 1 | Structural Boundary | ~2 | two_stroke=T, clean approach spike, post≥8 | irrational numbers proof `'(\\'` |
| Type 2 | Constraint Collision | 2 | no ts, deep approach, cleansing present, hard exit | pasapalabra `' known'` |
| Type 3 | Mechanical Lock | 1 | no ts, short approach, very long post (format determined) | mod-8 arithmetic `'{'` |
| Type 3b | Computation Lock | 1 | ts=T, very shallow approach, post=0 | tribonacci `' terms'` |
| Type 4 | Answer Commit | 1 | no ts, long dwell, moderate post | mod-8 `'7'` |
| Type 6 | Frame Resolution | ~2 | no ts, very deep approach (peak_fd≈8.7), n_peaks=2, hard exit, post=0 | N7/N8 `'1.'` |
| Type 7 | Multi-Arc Synchronization | ~6 | ts=T, extreme approach peak (10.2), n_peaks=2, post=35, hard exit | peptide `'-'` |

**Key finding on Type 6:** lib31's 3-token window reported `pre_fold_depth=2.935`
for the Type 6 anchor. The true approach maximum (full dwell window) is **8.656**
— a 3× underestimate. The corrected Type 6 prototype changes the classification
landscape substantially.

**Type 7 detail:** The peptide gate is the only corpus specimen (10 955 gates across
266 responses) with `approach_peak_fd ≥ 7.0 AND post_committed ≥ 15`. Six
simultaneous constraints: position index (1–20), structural label (H/E/C), reasoning
type (GOR-like just named), improvement direction, worsening requirement, no-repeat
rule. The approach shows two distinct oscillation peaks (`'beta'` fd=10.2,
`'suggests'` fd=9.2) before the gate fires on `'-'`, committing 35 tokens of
structured section output. Exit is hard (H jumps to 1.4 immediately).

**Constraint lifecycle:** The gate is a *synchronization point*, not a constraint
release. Arcs remain active after the gate and are what keep the committed run
at H≈0. The committed run ends when at least one arc drops or becomes
underdetermined (soft exit) or when a new arc activates (hard exit). Arcs divide
into *persistent* (live across multiple gates in the same response — state-vector
consistency, no-repeat rules) and *transient* (activate for one crossing).

---

## The 4-Cluster Structure of Uncategorised Gates

Running the 8-d prototype scanner on 266 responses (10 955 gates) flags **372
unclear gates** (d_min > 0.5 or ambiguous). k-means on their feature vectors with
k=4 gives silhouette=0.566 (best across k=2..7).

**Structural observation: all 4 clusters have median `post_committed = 0`.**
Every unclear gate is a gate that touches band 0 and immediately retreats.
The existing typed gates (Type 1 post=13, Type 3 post=24, Type 7 post=35) all
sustain their committed runs. The uncovered territory is entirely made of
**brief contacts** — "from the rain into the gutter": the approach builds,
the gate fires, and the trajectory is immediately back in contested territory.

The clusters split on two axes: **two_stroke (T/F)** × **dwell (long/short)**:

| | dwell ≈ 3 (short) | dwell ≈ 10 (long) |
|---|---|---|
| **two_stroke = T** | C2 (n=49) | C0 (n=119) |
| **two_stroke = F** | C3 (n=30) | C1 (n=174) |

**Cluster 2 (n=49) — Type1b / short two-stroke contact:**
ts=T, dwell=3, n_peaks=0, ap_peak≈5.2, post=0, exit_fd≈3.1.
The original "ambiguous Type1/Type3b" cluster from the rule-based scanner.
Short single-spike approach, immediate relapse. Known shape, no committed run.
Nearest: Type3b (36), Type1 (13).

**Cluster 3 (n=30) — shallow non-ts brief commit:**
ts=F, dwell=3, n_peaks=0, ap_peak≈2.8, post=0, exit_fd≈2.1.
Shallow, short, soft contacts. Nearest Type4 (28). Syntactic/punctuation tokens.
These may be structural format tokens where the commit is real but trivially short.

**Cluster 0 (n=119) — long oscillatory two-stroke, immediate relapse:**
ts=T, dwell=11, n_peaks=3, ap_peak≈5.1, post=0, exit_fd≈1.1.
The model builds through many arc cycles with two_stroke pre-positioning, then
touches band 0 and retreats. Extreme examples: dwell=33, n_peaks=8. Nearest
Type3b (95), Type1 (21). High d_min (median 0.787 — most novel cluster).
Tokens: ' to', ' of', ',', '-'. Content tokens, not format tokens.

**Cluster 1 (n=174) — long oscillatory non-ts, immediate relapse:**
ts=F, dwell=10, n_peaks=3, ap_peak≈4.1, post=0, exit_fd≈1.1.
Same pattern as C0 without the pre-positioning stroke. Nearest Type6 (99), Type4 (72).
The largest cluster. Tokens: ' of', ',', '-', ' to'.

C0 and C1 together (n=293, 79% of unclear gates) are probably one phenomenon:
**long oscillatory approach, partial synchronization, immediate relapse**. The
two_stroke split is a sub-variant. These gates differ from Type 6 in having moderate
approach depth (ap_peak≈4–5) rather than the extreme depth of the Type 6 anchor (8.7).
They differ from Type 7 in having post=0 rather than post=35.

---

## Hypotheses and Open Questions

**H1 — Partial synchronization:** C0/C1 are "failed crossings" — enough arcs
aligned to briefly enter band 0 but not enough to sustain it. The long dwell and
many oscillation peaks reflect multiple arcs cycling through partial resolutions
that never fully intersect. The immediate retreat is not noise; it is the incomplete
synchronization releasing.

**H2 — Arc cardinality scales both depth and post:** More arcs active simultaneously
→ deeper approach saddle (each arc contributes to fold_depth) AND longer committed
run (once all arcs synchronize, more structure is uniquely determined downstream).
The C0/C1 gates have deep-ish approaches but post=0, consistent with partial (not
full) synchronization.

**H3 — two_stroke marks pre-positioning vs. open-field approach:** The ts=T gates
(C0, C2) have a structural pre-commit that narrows the field before the approach
proper. The ts=F gates (C1, C3) enter the approach from open field. This may
correspond to whether a format automaton (section delimiter, list marker) has already
partially resolved before the content decision begins.

**H4 — Hard exit = new arc activation; soft exit = arc drop:** Type 7 has a hard
exit (H jumps from ≈0 to 1.4 at the first post-committed token). Type 1 and Euler
flash have soft exits. The hard/soft distinction may correlate with whether the model
immediately re-enters a new constraint problem (hard) vs. continues with reduced
constraint (soft).

**H5 — Persistent arcs create elevated approach baselines:** In multi-step constrained
responses (peptide, proof sequences), the approach_baseline for gate N+1 should be
non-zero because persistent arcs from gate N are still active. Not yet tested
systematically.

**H6 — The oscillation peaks encode arc count more directly than approach depth:**
A single-arc approach has one clean peak. A six-arc approach has two or more peaks
(each arc partially resolving in turn before the full intersection is found). The
scalar approach_n_peaks is a noisy proxy for this; the approach trace itself is the
right input for a trajectory-based classifier.

---

## What Is Not Yet Understood

1. **C0/C1 as a type:** Are these a coherent new gate type ("partial synchronization
   gate") or are they a spectrum of near-misses for multiple existing types? The
   cluster is internally structured (two_stroke split is clean) but the nearest-type
   distribution is mixed (Type3b, Type1, Type6, Type4 all appear).

2. **The two_stroke / no-two_stroke split in long-dwell gates:** Why does the
   pre-positioning stroke appear in some long oscillatory approaches but not others?
   Is it determined by the prompt structure (format-heavy tasks pre-position more)?

3. **Type 5 (Manifold-Crease):** Gates where the approach reaches a saddle but
   the fold cannot cross. These are H-only events (no tail collapse) and do not
   survive the tail filter in gate detection. They are real events in the trace but
   not instrumentable with current tools.

4. **The trajectory classifier (Phase 2):** A small attention network reading the
   approach trace (`approach_trace_fd`, `approach_trace_tail`, `approach_trace_h`)
   with a drift term (Δfd at each step) would directly learn arc-resolution
   signatures. The current scalar prototype is the calibration baseline for this
   step. The input pipeline exists (lib31_ext stores the traces); the bottleneck
   is labeled training data.

5. **Arc persistence test:** Systematically check whether `approach_baseline` is
   elevated for gates that follow closely after another gate's committed run in the
   same response. This would directly test H5.
