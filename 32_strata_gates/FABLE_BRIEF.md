# Experiment 32 — Strata and Gates: Briefing for Fable 5

*Self-contained. No prior context assumed. Dense by design.*

---

## The claim

Language model inference involves discrete **gate events**: moments detectable from
logprob traces where the model's uncertainty spikes, dwells, and resolves. These are
not token-frequency artefacts — they transfer cross-model (gpt-4o → Gemini Flash, 82%
regime-classification accuracy) and have a consistent internal structure (contested
approach, oscillatory dwell, committed run after crossing).

The hypothesis: gates are **stratum boundary crossings** in the embedding manifold. The
L0 embedding space is not a smooth uniform manifold but a collection of semantic strata
(attractor basins: biology, code, legal-verb, etc.) separated by lower-dimensional
boundaries. During inference, when the residual stream must move between constraint
subspaces, it passes through the boundary region — that moment is the gate event. The
fold geometry of the embedding space, built during training, is what makes these
crossings possible and geometrically localized.

Two independent, falsifiable tests:
1. At gate tokens, the residual stream occupies a **higher-dimensional local region**
   than at matched non-gate tokens (static geometric signature of a transition).
2. Over training, **strata sharpen** — intra-stratum dimension decreases, inter-stratum
   contrast increases, crease geometry at boundaries strengthens.

---

## External theoretical support

**Robinson et al., arxiv 2410.08993** — LLM embedding spaces have **negative Ricci
curvature**. The paper establishes that the representation space is a stratified
manifold; stratum boundaries are negatively curved (saddle geometry). This is the
curvature condition that keeps constraint arcs distinguishable and localizes their
intersections into well-defined crossing points. Most relevant paper in the field.

**arxiv 2505.24187** — Key token sparsity in LLM representations. A small fraction of
tokens dominates the structured information in the residual stream at any given layer.
Convergent with the switchboard finding (below) — the same sparse token set dominates
gate events.

**arxiv 2502.13577 (Unraveling the Localized Latents)** — LLM embedding spaces are not
smooth global manifolds but collections of local strata with domain-varying intrinsic
dimension. Foundational geometry assumption confirmed externally.

---

## What was measured (Pythia-70M, The Pile training, 10 checkpoints step0→143000)

### Training phases

Three instruments (PCA isotropy, bnd_align crease geometry, TwoNN global LID) converge
on the same three-phase timeline:

- **Phase 1** (step0–step256): near-random initialization. Isotropy 0.82, geometry flat.
- **Phase 2** (step256–step4000): rapid geometric consolidation. Strata form, isotropy
  drops to 0.20, leading PCA eigenvectors orient toward stratum boundaries (bnd_align
  rises from 0.02 → 0.15), global LID falls from 137 → 41 (slope ratio 28.1× vs Phase 3).
  L0 reorganization is essentially complete by step4000.
- **Phase 3** (step4000–step143000): geometry consolidation. bnd_align settles, Phase 3
  accounts for 0.3% of total LID compression.

Surrogate null (anisotropy-matched Gaussian) falsified at z=+5.24 (step4000): the
crease geometry is not explained by global covariance.

Additional finding: Q and K effective ranks at step64 are identical to step0 (random
initialization) across all six layers. The behavioral collapse at step64 — the largest
single-step behavioral change in the training run — occurred on near-random attention
geometry. Upper layers committed to a solution before any geometric specialization
existed.

### Token geography (Sub-I)

K-means (k=20) on the step143000 L0 embeddings produces clean semantic strata: biology,
code, legal-procedural verbs, personal names, non-English words, abstract nouns. At
step4000, strata are morphological fragments. By step143000 they are full semantic
domains.

Each token's **cross_dist** = distance to the nearest centroid of any *other* stratum.
Low cross_dist = stratum boundary zone. The distribution is strongly bimodal.

**The switchboard** = bottom 5% cross_dist (n=2516 tokens of 50304). These tokens sit
equidistant from all stratum centroids simultaneously. Contents: `','`, `'.'`, `'('`,
`')'`, `' the'`, `' a'`, `'ing'`, `'ed'`, digits `'0'`–`'9'`, two/three-digit numbers.
**Not a residual category.** Interior tokens are *more* frequent (median rank 20039 vs
switchboard 26309), reversing the "hammered flat by frequency" null.

The switchboard token list matches the gate-event harvest from 28,777 decoded gate
events (gpt-4o / Gemini Flash logprob corpus) almost exactly: `','` at 3.5% of all gate
events, `' the'` 2.8%, `'.'` 1.6%, `' of'` 1.3% — top frequency matches top switchboard.

**Interior strata:** semantically clean. Biology: `urinary`, `immunoglobulin`, `cDNA`,
`glucose`. Code: `url`, `export`, `func`, `module`. Legal: `approved`, `violates`,
`qualify`, `adhere`. These are the tokens that crystallize into domain buckets under
consistent co-occurrence pressure.

### Switchboard dynamics (Sub-J)

Per-token update dynamics across all 9 consecutive checkpoint pairs reveal three
dynamically distinct sub-populations within the switchboard:

1. **Brownian (migrants)**: mid-frequency tokens that arrive at the switchboard during
   Phase 3. High mean update magnitude, directional consistency ≈ 0 (cos_consec ≈ 0).
   Gradient from all domains cancels — textbook random walk (D=0.354, p≈10⁻¹⁵⁸ vs interior).
2. **Frozen**: rare tokens with insufficient gradient exposure to move. Mean magnitude ≈ 0.08.
3. **Oscillating (Q3, anti-persistent)**: word-prefix fragments (`'icrosoft'`, `' tradem'`,
   `'gorithm'`, `' researc'`) with cos_consec = −0.042 (entire IQR negative). Each update
   partially reverses the previous one. The fragment's domain is determined by its
   completion, not by the fragment itself — gradient oscillates between competing suits.

### Scale collapse (Sub-K: 14M / 31M / 70M / 160M)

Same instruments applied identically to all four sizes (same tokenizer, same training
data, same checkpoint schedule):

| Model | d_model | LID ratio (P2/P3) | bnd_align peak | Switchboard |
|---|---|---|---|---|
| 14M | 128 | 2.7× | step32000 | whitespace |
| 31M | 256 | 1.5× | step64000 | whitespace |
| 70M | 512 | **28.1×** | **step4000** | digits, punct, function words |
| 160M | 768 | **88.5×** | **step4000** | whitespace (unexpected) |

The step4000 inflection is not universal — it is capacity-dependent with a threshold
between 31M and 70M (256D→512D, 6 layers). Below threshold, L0 reorganization
continues through Phase 3. Above threshold, it completes abruptly at step4000.

The 160M switchboard returning to whitespace is a promotion effect: at 160M, tokens
that were ambiguous at 70M (digits, punctuation) have been absorbed into specific
sub-strata. Only the irreducibly neutral whitespace strings remain at the boundary.
LID ratio sharpens monotonically above threshold (28.1× → 88.5×).

### Per-token local LID (Sub-L: all four sizes)

Levina-Bickel MLE intrinsic dimensionality estimated per token using k=50 nearest
neighbours. Key results at step143000 (k=50):

| Model | SW median | MID median | INT median | Q3/Q1 ratio | SW > INT? |
|---|---|---|---|---|---|
| 14M | 48 | 424 | 443 | 1.6× | NO |
| 31M | 387 | 778 | 481 | 0.2× | NO |
| 70M | 454 | 9409 | 778 | **81×** | NO |
| 160M | 3643 | 3871 | 812 | 1.1× | **YES** |

Within the 70M switchboard, Q3 tokens (anti-persistent word-prefixes) have 81× higher
local LID than Q1 tokens (punctuation/function morphemes). Their k-NN neighbourhoods
span multiple semantic stratum influences — genuine saddle-point geometry matching
Robinson et al.

The SW > INT direction flip at 160M confirms the Robinson et al. prediction for the
whole switchboard at that scale: interior strata are so tightly compressed that interior
token LID drops (812), while whitespace switchboard tokens genuinely span multiple basin
boundaries (3643).

---

## Two unregistered conjectures

### 1 — The Joker Hypothesis

Switchboard tokens are the **jokers** of the vocabulary. Not tokens that failed to get
sorted into a suit — tokens that were positively assigned to the crossing-point position
because they are needed by all strata simultaneously.

Stratum boundary crossings happen *on* the jokers:

    content_A (interior, stratum X)  →  joker (switchboard)  →  content_B (interior, stratum Y)

Two joker types:
- **Empty wildcards** (Q1: `','`, `'.'`, `' the'`): compact low-LID neutral cluster.
  Structurally neutral, no semantic content. Always jokers regardless of completion.
- **Loaded wildcards** (Q3: `'icrosoft'`, `'gorithm'`): high-LID saddle-point tokens.
  Domain is completion-determined. Jokers only when the continuation happens to be
  domain-general; otherwise the gradient partially reverses.

Not yet proven: that the *dynamic* residual stream at gate tokens has lower cross_dist
than the same token in non-gate context. Static switchboard membership ≠ dynamic
saddle-point usage. Sub-A (chess model forward-pass anatomy) would close this.

### 2 — The Joker Window

Suit-conditional joker status (the Q3 mechanism) is a **narrow capacity window
phenomenon**. The condition requires:
(a) semantic strata have formed (above threshold — model has "suits"),
(b) the ambiguous tokens have not yet been promoted to specific sub-strata.

70M satisfies both. 14M/31M have no semantic suits. 160M has promoted the ambiguous
tokens already.

The SW/INT local LID direction is a **phase indicator**: SW < INT means the model is
at or below the window; SW > INT means the model is above it. Measuring this ratio
on any model locates it relative to the joker window without knowledge of architecture
or training data.

---

## What is not yet done

**Sub-A (chess model, pending RTX 3060):** Forward-pass anatomy. At gate tokens
identified by lib31 in chess game transcripts, does the residual stream have higher
local intrinsic dimension than at matched non-gate tokens? This is the direct test of
the core claim.

**Sub-C (partial):** 15/28 ease-vs-rote probes complete. PE1 confirmed (ease probes
show smooth H[t] → committed; rote probes spike at gate tokens). 13 probes missing.

**Mediated kill-test:** Project Q/K directions through L1/L2 matrices to embedding
space — the direct test of whether attention geometry is responsible for strata.
Current kill-test (NULL) showed Q/K directions do not align with L0 eigenvectors
directly, but the mediated projection is untested.

---

## Questions for Fable

The geometry is established. The open theoretical question is the causal story: **why**
does training produce this geometry? Specifically:

1. The step4000 cliff is very abrupt — LID drops from 139 to 41 in one checkpoint
   window at 160M. What training-signal property causes such a sharp phase transition?
   Is there an analogy in statistical mechanics?

2. The middle zone (5–50% cross_dist tokens) has the highest local LID at all scales
   above threshold — higher than both switchboard and interior. These tokens are neither
   committed to a stratum nor forming a tight neutral cluster. What are they? Tokens
   with genuinely polysemous semantics? Tokens mid-way through promotion? Is the middle
   zone equivalent to Robinson et al.'s boundary region, or something distinct?

3. The Joker Window predicts that any model right at the capacity threshold for semantic
   strata will show the 81× Q3/Q1 LID ratio. Is there a way to find this threshold in
   models not from the Pythia family (no intermediate checkpoint access)?
