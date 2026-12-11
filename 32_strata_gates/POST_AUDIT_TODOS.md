# Post-Audit To-Do List
*Generated 2026-06-10 after Fable 5 audit of FABLE_BRIEF.md*
*Items marked ⚠ are load-bearing for published claims. Items marked ★ are cheap given existing data/infrastructure.*

---

## I. Estimator audit — suspends the Joker Window

The Levina-Bickel MLE diverges mechanically when the k-NN distance profile is flat.
The switchboard token *definition* (equidistant from all strata) is exactly the
configuration that produces a flat profile. Values of 9409 in 512D and 3643 in 768D
are not intrinsic dimensions — they are instrument saturations. The entire Sub-L
result is suspended until this is resolved.

- ⚠ **TwoNN per-token as bounded estimator.** For each token, use the TwoNN formula
  (ratio of 2nd to 1st neighbour distances only) rather than LB across k neighbours.
  TwoNN is bounded by the ambient dimension by construction. Re-run Sub-L for all four
  model sizes. If the Q3/Q1 ratio and the 160M SW>INT flip survive TwoNN, the Joker
  Window is real. If not, they die.

- ⚠ **Raw log-ratio distributions.** Plot histograms of ln(r₂/r₁) separately for Q1,
  Q3, interior, and middle tokens at 70M step143000. If Q3 has genuinely wider spread
  (more variation in neighbourhood distances) that is the saddle-point signal. If the
  distribution is identical to middle (both just have flat profiles) the 81× is artifact.

- ⚠ **Matched-null for flat-profile artifact.** Construct a null of random points placed
  at matched mean neighbour distance with matched global anisotropy. Estimate LID on
  the null. If switchboard tokens' LID is not higher than null even under TwoNN, the
  whole LID approach fails for this token class and a different instrument is needed
  (e.g., local PCA variance ratio, simplex volume).

- **DANCo as second bounded estimator.** Cross-check TwoNN with DANCo (Camastra &
  Staiano) — different estimator family, useful if TwoNN gives ambiguous results on
  the switchboard boundary.

---

## II. Gate-event correspondence: lift, not raw shares

',' at 3.5% of 28K gate events is uninformative without the corpus base rate.
If commas appear in ~3-4% of all tokens in the harvest corpus, comma gate frequency
is at parity or under-represented. The frequency reversal (interior > switchboard in
frequency) protects *switchboard membership* from the frequency null but does not
protect *gate-event overrepresentation*.

- ⚠ ★ **Compute P(gate | token) / P(gate) per token** over the existing 28K harvest.
  Requires: token counts in the source corpus (already available from the harvest
  log files) and gate counts per token. One script, data in hand. If switchboard
  tokens show lift > 1 after frequency conditioning, the correspondence is real.
  If not, the match is spurious.

- ★ **Lifetime gate rate.** For each unique token id, compute:
  `gate_rate = n_gate_events / n_total_appearances`. Plot by zone (switchboard /
  middle / interior) and by switchboard quartile. Expected: Q1 highest, middle
  lowest, Q3 elevated if suit-conditional story holds dynamically.

**SUB-M COMPLETED (2026-06-10) — TOKENIZER MISMATCH LESSON:**
Sub-M ran the contingency table test (T1/T2 × Q1/Q2/Q3/Q4/middle/interior) on GPT-4o
completions vs Pythia zone map. Q3 tokens (Pythia BPE sub-word fragments) had 2
occurrences in 6112 gate events — structurally absent from GPT-4o's 100K-vocab
tokenization. The Q3 test is untestable cross-tokenizer. The valid contingency test
requires matching tokenizers. Finding: T2 gates (committed crossings) significantly
concentrate on domain-specific tokens absent from Pythia's vocabulary (+3.34 residual,
p=0.037), T1 gates concentrate on common function-word tokens (−3.69). Coherent with
joker framework at GPT-4o vocabulary level.

- **Add to queue: Sub-M successor.** Compute K-means zone map on GPT-2 (shared
  tokenizer across model family) and run gate detection on a GPT-2 model. Then the
  zone map and gate events share the same tokenizer. Predicted: T2 gates concentrate
  on GPT-2 Q3 equivalent (whatever tokens sit at saddle-point positions in GPT-2's
  embedding space).

---

## III. Methodology corrections

- ⚠ **Step64 overclaim: use CKA or subspace angle.** "Effective rank identical to
  initialization" does not mean near-random attention geometry — random matrices are
  full rank, and specialization is a rotation that preserves rank. The claim needs
  CKA (centred kernel alignment) between step0 and step64 Q/K matrices, or subspace
  angle between attention head subspaces. If CKA ≈ 1 at step64, the claim is
  supported. If not, correct the README. As written it is an overreach.

- ⚠ **Circularity in cross_dist vs LID.** Centroids, cross_dist zones, and per-token
  LID are all derived from the same step143000 embedding space. This creates a
  circular instrument if the switchboard definition inflates its own LID.
  Fix: centroid bootstrap — compute K-means centroids from a random half of tokens
  (by id), compute cross_dist and zone assignments on the other half, then compute
  LID on that second half only. If the Q3/Q1 pattern survives held-out structure,
  the circularity concern is answered.

- **K-means stability sweep.** Run K-means with k ∈ {10, 20, 30, 50} at step143000.
  Report: (a) does the bimodal cross_dist distribution survive? (b) does the
  switchboard token list stay stable? (c) does the Q3/Q1 ratio change qualitatively?
  The current k=20 choice is arbitrary and unstated in the pre-registration.

- **Cliff resolution: intermediate checkpoints.** The "one checkpoint window" at
  step4000 is an artefact of the 10-checkpoint schedule — that window spans 3000
  training steps. Pythia publishes checkpoints every 1000 steps (step1000, 2000, 3000,
  4000, ...) plus log-spaced early ones. Pull step1000/2000/3000 for 70M and 160M
  and re-run the LID sweep. Cheap, decisive, and the 88.5× ratio may be a
  coarser-resolution artefact rather than genuine sharpness.

---

## IV. New predictions from the geometry-as-cache framework

These are consequences of Fable's key correction: "folding is demanded for crossings to
*survive* compression" — not a precondition for crossing. Upper layers solve the problem
first on high-dimensional random geometry; Phase 2 amortises the solution into a cache.

- ⚠ **Mediated kill-test.** Project Q/K directions through L1/L2 weight matrices to
  the embedding space. The direct kill-test was NULL (Q/K don't align with L0
  eigenvectors) because the causal arrow runs L0 → attention, not attention → L0.
  The mediated projection is the correct test of whether attention geometry is
  responsible for strata. Framework prediction: mediated projection comes back
  POSITIVE. This is now the most load-bearing registered prediction in the program.

- **Gate dwell-time by capacity.** If geometry amortises resync, then below-threshold
  models (14M, 31M) must do resync the expensive way during inference: longer dwells,
  more oscillation, less committed run after crossing. Run lib31 on all four Pythia
  models (same tokenizer, same vocabulary). Measure gate dwell-time distributions
  (oscillation length before commitment). Prediction: 14M/31M gates are smeared;
  70M/160M gates are sharp. This discriminates the cache interpretation from "gates
  are just what language does" — because the language (The Pile) is identical across
  all four models.

- **L0 freeze experiment.** Freeze the L0 embedding table at step256 (pre-Phase-2
  consolidation, geometry random) and continue training all upper layers to
  convergence. Cache interpretation: behaviour barely suffers (function never needed
  the geometry — it was solved at step64 on random geometry), but runtime cost
  increases (attention entropy higher at boundary crossings, work the cache would
  have done is now re-done every forward pass). If instead behaviour degrades badly,
  strata are load-bearing for function, not just efficiency, and "optimization" was
  too weak a word. Feasible on current hardware for 70M.

---

## V. Cheapest experiments with data in hand

- ★ **T1/T2 × switchboard-quartile contingency table.** Data: 28K gate events +
  switchboard quartile assignments from Sub-I/Sub-J. Script: classify each gate event
  by (T1/T2 type, Q1/Q2/Q3/Q4/middle/interior zone). Null: uniform distribution.
  Framework prediction: T1 gates (discourse-level unsync, stationary elevated H)
  concentrate on Q1 empty wildcards; T2 gates (sharp commitment, stratum entry)
  concentrate on Q3 fragments and stratum-boundary tokens. If the contingency table
  matches the prediction, the static (Sub-J) and dynamic (gate harvest) taxonomies
  are shown to refer to the same underlying structure. This is the experiment this
  whole conversation built.

- ★ **Middle-zone dynamics with existing Sub-J data.** The middle zone (5–50%
  cross_dist) has the highest local LID at all scales above threshold — higher than
  both switchboard and interior. Three hypotheses separable by dynamics:
  (a) genuinely polysemous tokens: stable middle-zone residence across Phase 3,
  cos_consec near 0, no drift toward any centroid;
  (b) mid-promotion tokens: net inward drift, positive cos_consec toward a specific
  centroid during Phase 3;
  (c) estimator artefact: moderate distance-from-everything inflates LB the same way
  switchboard does — settle estimator question first.
  Sub-J already computed per-token update dynamics. Extending the same decomposition
  to middle-zone tokens (zone from Sub-I) answers (a)/(b) with zero new data
  collection. (c) resolved by the TwoNN audit.

- ★ **Induction-bump overlay.** Pythia's in-context-learning / induction score per
  checkpoint is published. Overlay the LID curve (Sub-H, 70M) against the induction
  score. If the step4000 cliffs coincide, the LID collapse is downstream of induction-
  circuit formation — driven transition, not L0-intrinsic. If they don't, look for
  other circuit events. Cheap: the induction scores are in the Pythia paper/supplement.

---

## VI. Instrument upgrades (gate taxonomy)

- **Replace Otsu with peak detection.** T3 (broad-arch blends) is a binning artefact
  by the existing diagnosis — it emerges from the global Otsu cut mislabelling smooth
  long-arc events that land in the wrong bin. Peak detection with prominence eliminates
  T3 by construction. Reduces UNCLASSIFIED.

- **Add varentropy axis.** dH/dt is a noisy discrete derivative. Varentropy is
  instantaneous and resolves "many weak competitors" vs "one strong rival" — two
  configurations that are indistinguishable in H but separate cleanly in varentropy.
  True gate-state coordinates are probably (H, varentropy, top-2-margin), with dH/dt
  demoted to context signal.

- **T1 dwell-time scaling law.** SHN prediction: dwell time near a saddle scales as
  log(1/noise), and temperature is the noise knob. The 180-run temperature sweep
  already exists. Fit log(T) against T1 dwell length. If log-linear: "SHN" becomes a
  fitted model. If dwell is T-independent (the plateau-width invariance already on
  file hints it might be), the heteroclinic picture needs amending — dwell may be set
  by the discrete token clock, not continuous dynamics. Either outcome is informative.

- **Unsupervised response profiler.** 59.7% UNCLASSIFIED is the hand-built threshold
  running out, not the phenomenon running out. Fingerprint each response by its joint
  (H, varentropy) density. Cluster with earth-mover distance metric. Let profiles
  emerge unsupervised, then check whether ASCENT/GROOVE/DESCENT reappear as modes
  and what the UNCLASSIFIED zone resolves into.

---

## VII. Chess model program

- **Sub-A with bounded estimator.** At lib31-identified gate tokens in chess
  transcripts, compare local residual-stream dimension vs matched non-gate tokens.
  Use TwoNN or DANCo — NOT raw LB — or the chess result inherits the Pythia
  instrument problem. Awaits RTX 3060.

- **Pre-register chess switchboard prediction before looking.** Predicted jokers:
  move numbers, the period `'.'`, spaces, file letters (appear in moves, captures,
  disambiguations — all contexts). Predicted loaded wildcards: disambiguation
  fragments (`'N'` in `'Nbd2'`, `'R'` in `'Rxe4'` — meaning determined by what
  follows). Register, then run K-means on the 5M chess embeddings and check cross_dist
  bottom-5%.

- **Chess automaton decomposition.** Legal-move entropy is computable exactly at every
  board position. Decompose every gate event: (a) legal-move entropy flat, model H
  spikes → policy-resync gate (opponent model uncertain); (b) both spike →
  constraint-resync gate (legal structure uncertain at this position). Nobody has
  ever separated these because nobody has had a domain where one automaton is exactly
  known. The chess model provides it.

- **Chess belief-state probe.** Linear probe the residual stream for board state
  (Li et al. / Karvonen methodology already established this works for chess-GPT).
  Check that probe confidence wandering/oscillating/locking coincides token-for-token
  with gate phenomenology (contested approach / oscillatory dwell / committed run).
  If they coincide: the symbolic-dynamics reading of gates is measurement, not
  interpretation.

- **Gate transit density vs move structure.** Single histogram: do gates sit where
  notation demands resync (move-number boundaries, disambiguation points) or where
  the position demands resync (captures, checks, forced lines)? Discriminates which
  automaton owns the gates. Cheap and interpretable.

- **Chess training dynamics sweep.** Same instruments (bnd_align, LID, cross_dist) on
  chess model checkpoints. Watch whether folding emerges after the policy solution is
  committed (the fit-then-compress story tested end-to-end in a system where every
  link is checkable). Request epoch checkpoints 1, 2, 3, 5, 10, 15, 20, best.

---

## VIII. Scale and capacity program

- **Capacity threshold as a ratio.** Fable: the threshold is relative to shift
  complexity, not an absolute parameter count. 5M chess shows the pattern; 14M English
  doesn't. Test: train the same architecture on shifts of graded complexity (simple
  regular languages, sofic shifts, natural-language subsets of increasing domain
  diversity) and watch the threshold move as a function of the shift's topological
  entropy or causal-state-space size. This converts "between 31M and 70M" from a
  Pythia-specific observation into a predictive law.

- **GPT-2 family joker window replication.** GPT-2 124M / 355M / 774M / 1.5B (or OPT,
  or Qwen small). Define switchboard functionally (bottom 5% cross_dist per model,
  own tokenizer). Prediction: some model shows Q3/Q1 explosion with anti-persistent
  prefix fragments dominating Q3. BPE tokenizer changes which strings are jokers but
  the fragment mechanism (domain determined by completion) is tokenizer-universal.
  If GPT-2-355M shows it and 124M/774M don't: the window is real and the threshold
  is a representational capacity (~256→512D embedding dimension) rather than a Pythia
  artefact. This also controls for training data.

---

## IX. Synthetic ε-machine experiment

Fable's verdict: worth more than Sub-A. The only setting where all machines are written
down.

- **Build ground-truth product shift.** Two or three small ε-machines with known
  synchronizing words: even process, period-3 machine, a golden-mean constraint, or
  similar. Form the product shift. Sample sequences from it.

- **Train tiny transformer on the product shift.** Enough capacity to track all
  machines, small enough to run on current hardware.

- **Test every link of the arc:**
  - Do strata in the L0 embeddings correspond to causal states per machine?
  - Does the switchboard coincide with the shared synchronizing symbols?
  - Does crease geometry emerge at the step where belief-state tracking becomes
    accurate (measurable exactly because ground truth is known)?
  - Do gate dwell-time statistics match the synchronization-time distribution of the
    known machines?

Every claim in the theoretical arc becomes testable without inference or approximation.

---

## X. Causal probe: embedding surgery

- **Push Q3 embeddings into stratum interior; measure gate statistics.** Take the
  embeddings of several Q3 tokens (e.g., `'gorithm'`, `' tradem'`) and surgically
  move them to the interior of a specific stratum (e.g., biology). Run the model and
  measure whether gate-event statistics at those tokens change — reduced dwell, lower
  H, different type distribution. If gate behaviour is downstream of switchboard
  geometry, this is causal evidence. Sub-A shows co-occurrence; this tests whether
  the geometry is doing work. Feasible on 70M without retraining — just replace
  embedding weights and run inference.

---

## XI. Literature integration

- **Read Wang et al. 2025 (arXiv 2506.01939).** ~20% of tokens in reasoning traces
  are high-entropy forking tokens; RL gains concentrate there. This is the gate
  fraction (22.5%) discovered from an engineering direction with no geometry attached.
  Most important convergent paper in the field right now.

- **Read Shai et al. 2024.** "Transformers represent belief state geometry in their
  residual stream" — transformers trained on HMM outputs linearly embed the mixed-
  state simplex, fractal structure included. This is computational mechanics found in
  residual streams by independent hands. Exp 32 is the multi-automaton, natural-
  language generalization.

- **Read Li et al. Othello-GPT + Karvonen chess-GPT replication.** Methodology for
  linear board-state probes in game models. Needed for the chess belief-state probe.

- **Connect Zellig Harris 1955.** Successor-variety entropy peaks at morpheme
  boundaries. The soft saddles at template seams are the 70-year-old segmentation
  signal operating at discourse scale. Should appear in the paper's related-work.

- **Read entropix (xjdr).** (H, varentropy) sampling plane. Instrument refinement
  convergence.

---

## XII. Ongoing / pending

- **Sub-C resume: 13 probes missing.**
  `python3 pythia_ease_rote_trajectory.py --resume-from step143000`
  PE1 confirmed; PE2/PE3 untested.

- **Clean repo extraction.** Still pending from before Sub-K.

- **Update Sub-L README with LB-MLE caveat prominently.** Current version presents
  the 81× ratio and 160M flip as findings. They need a clear "suspended pending
  bounded-estimator cross-check" flag.

- **Update main README: register new predictions.**
  - Gate dwell-time by capacity (new registered prediction)
  - L0 freeze experiment (new registered prediction)
  - Mediated kill-test elevated to critical status
  - Step64 claim corrected pending CKA/subspace-angle measurement

---

## Priority order

1. TwoNN per-token audit (Sub-L validity) — everything suspended on this
2. T1/T2 × switchboard-quartile contingency table — data in hand, one script
3. Gate lift (P(gate|token)/P(gate)) — data in hand, one script
4. Mediated kill-test — registered, pending, now load-bearing
5. Intermediate checkpoints 70M/160M (cliff resolution)
6. Middle-zone dynamics with Sub-J data
7. Induction-bump overlay
8. CKA/subspace angle for step64 claim
9. Chess Sub-A (awaits RTX 3060)
10. Gate dwell-time by capacity (run lib31 on 14M/31M)
11. Everything else
