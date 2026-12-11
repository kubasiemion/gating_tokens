Read in full. Taking it in the order you asked — contradictions first, then chambers.

## Contradictions

**One real one, and it's structural — not in their data, in their formalism.**

Their mathematical definition of a stratified space carries the closure axiom: `cl(S_k) \ S_k ⊂ ⋃ lower strata`. In plain terms — the frontier of a stratum is made of *lower-dimensional* strata. The edge of a 2D sheet is a 1D curve. That is the Whitney/Thom–Mather picture, and it predicts exactly the object Sub-F killed: a thin, lower-dimensional crease at the interface.

Sub-F found the opposite. Boundary ID 162 > interior ID 75. The transition zone is the *highest*-dimensional region, not a lower-D frontier. Interiors crystallize down; the interface stays thick and complex.

So the contradiction is: **the formalism they adopted sides with the origami crease you already falsified.** If your PE3 inversion holds, the Whitney-stratification axioms are the wrong mathematical model for this object — real inter-stratum regions are high-D mixing zones, not lower-D faces. Their strata may be strata in the loose sense (distinct low-D lobes) but not in the formal sense (a clean dimensional filtration with lower-D boundaries).

The honest caveat that *weakens* this: they explicitly say they "have yet investigated the mathematics details of this structure." They asserted the axiom; they never tested it. So your data doesn't contradict their data — it contradicts an idealization they imported and left unexamined. That's a softer collision, but a sharper opportunity: you have the empirical result that selects against their formalism.

**Two non-contradictions worth stating so you don't trip on them later:**

- Their intrinsic dimensions are 2–16; your two-NN IDs are 75–162. Looks like a clash, isn't one — different estimators (eigenvalues-for-75%-variance, a linear/global PCA count, vs two-NN local). A stratum can sit in a 10-dim linear subspace yet have high local two-NN ID near its noisy edge. Their low *interior* numbers actually corroborate your interior-crystallization finding (needle-like, isotropy 0.20). Don't let the magnitude gap read as disagreement.
- They work on contextual hidden states across BERT/RoBERTa/GPT-3/LLama-1B/DeepSeek; you work on the L0 embedding table of Pythia-70M. Different layer, different object. No head-to-head on the same surface.

## Hidden chambers

Ranked by what they open for you.

**1. The perplexity axis — their unbuilt bridge to your gates.** They conjecture, explicitly, that strata correspond to "perplexities (entropy)" of the input. That is your H. They named the variable your entire gate program runs on and then never pursued it. The unasked question sitting in their own conjecture: *do gate-prone tokens live in the high-entropy strata?* If stratum membership is partly indexed by H, the high-H stratum is your switchboard, and gate events are transitions into or out of it. This is the richest chamber because both programs already use H — the bridge needs no new instrument.

**2. Their probe, pointed at the boundary.** Their sparse-coding expert assigns each token a sparsity level — how many dictionary atoms it needs. A switchboard token, mixing several strata's bases, should need *more* atoms — lower sparsity. Table 2 reports stratum-*averaged* sparsity (11.7–22.8) and calls it "relatively uniform," but they never looked at the per-token distribution in the transition zone. Their own instrument, applied to boundary tokens, is an independent test of your high-D switchboard claim — atom-count instead of two-NN ID. Cross-instrument confirmation, using their tool.

**3. The distilled model they loaded but didn't interrogate.** DeepSeek-R1-Distill-Qwen is in their model set. You have distillation findings — Flash's walled-off period-1 attractor, two modes not three. They observe DeepSeek shows "slightly better concentration" than LLama-1B but draw nothing from it. The unasked question: *does distillation sharpen or flatten stratification relative to base?* That connects your distillation dynamics to their static geometry. They have the data point; they didn't ask.

**4. Scale sharpening — a prediction for your ladder.** "Larger models show clearer separation, more concentrated expert selection." That's a size-scaling claim on stratification *sharpness*, at 1B+ where you don't have data. It predicts your switchboard should get crisper at 160M→410M, not just bigger. Their "concentration" metric is portable down to your Pythia ladder as an observable.

**5. Filtration order vs crystallization order — a new cross-framework test.** Their closure axiom implies strata are ordered by dimension (S_0 ⊂ S_1 ⊂ …). Your retro-adaptive story orders strata by *when they crystallize* in training. Brand-new prediction at the seam: the low-dimensional strata (their S_0) should be the ones that settle first (your early interior attractors). Does dimensional rank correlate with crystallization time? Only you can test it — it needs checkpoints, which they don't have.

The throughline: their paper is the static photograph at 1B scale. Every chamber is a place where they had the object in hand and didn't ask the dynamical or functional question — because they had no mechanism and no teleology. You have both. The contradiction tells you their math is probably wrong about the boundary; the chambers tell you their instruments and their scale are exactly what you're missing.