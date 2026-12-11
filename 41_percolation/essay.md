# Fossilization in Pythia: Constraint Compilation Across the Two-Stage Percolation Boundary

*2026-06-15*

Experiment 41 started with a gate-density measurement. Using a pointwise cross-entropy detector (prominence threshold θ=0.5, prom=0.3), we tracked high-H spikes — positions where the model must re-synchronise its constraint representation — across training checkpoints for Pythia-14M and Pythia-70M on a counting sequence (seqB: 900→1020) and a topology control text. The original conjecture was a single percolation event co-localised with induction circuit formation. All six pre-registered predictions were falsified. The actual result was cleaner: two temporally separated percolation events with different mechanistic signatures and a critical size threshold between them.

## Two percolations

Stage 1 (step512→1000): semantic percolation. Induction circuits form (induction score 0.08 → 9.45, a >100× jump). Template tokens drop to near-zero entropy; committed-run activates; the model begins tracking constraint intersections. Gate density is unchanged — the model has discovered solutions, but not yet optimised their representation. This stage is size-independent.

Stage 2 (step2000→4000): geometric percolation. Gate density collapses 64% on seqB (38.8 → 13.8 per 100 tokens). The L0 embedding undergoes a crease — a low-dimensional folding that clusters rule-learnable tokens into a compact stratum, reducing the cost of constraint intersection by encoding relevant context into nearby positions. Intrinsic dimensionality cliffs. Long coherent spans first appear. This stage has a critical threshold between 14M and 70M parameters: the crease only forms in the larger model. The topology control text never undergoes either transition at any size.

The causal ordering is inverted from the original conjecture. Dense spans are a consequence of efficient encoding, not a prerequisite for it. The model finds solutions by brute-force induction (Stage 1), then optimises the geometry around solutions it has already identified (Stage 2).

We called the Stage 1→Stage 2 transition *fossilization*: live constraint-tracking compiled into fold geometry. The object a model represents (say, the carry structure at 999→1000) is an intersection of constraints; the fold makes that intersection cheaper by collapsing the relevant constraints into nearby positions in representation space. What was dynamic computation becomes static geometry. Four sub-experiments investigated what exactly changes in the attentional machinery at this boundary.

## Entropy sharpening is content-specific, not absolute

Sub-experiment d measured per-head gate-token attention entropy across the fossilization window in both models. The pre-registered prediction that 14M would show no comparable entropy sharpening was productively falsified: 14M sharpens as much as 70M in absolute magnitude (mean Δ = −0.663 vs −0.701 nats). The discriminating quantity is the *content-specificity ratio* |Δ seqB| / |Δ topology|: 2.05 for 70M, 0.99 for 14M. The 70M model sharpens specifically on rule-learnable text; the 14M model sharpens equally on everything. The difference between fossilization and general training improvement is not the magnitude of sharpening but its selectivity.

Layer localisation at 70M: L4 (penultimate) shows a 9× content-specificity ratio, identifying it as the primary fossilization layer. L1 shows the inverse — induction heads broaden specifically on seqB (Δ entropy positive, content-specific), consistent with L1's induction machinery relaxing as fold geometry takes over the constraint re-sync task. One head stood out: L4h5 showed Δ entropy = −3.03 nats, the most sharply sharpened head in the dataset, roughly 50% larger than any other L4 head. The mechanism was left open.

## The sharpening is local, not induction-style; but the head roles split

Sub-experiment e added normalised attention distance — mean |t−s| weighted by attention weight, divided by t — to distinguish two mechanisms that produce identical entropy reduction: induction-style sharpening (attending precisely to a distant target) versus geometric-cache sharpening (context encoded into nearby positions, shortening the necessary lookup range).

L4 gate-token rel_dist decreases by 0.083 on seqB across the fossilization window. Topology L4 moves in the opposite direction (+0.047) — not merely less change but active divergence. The content-specificity differential (seqB Δ minus topology Δ) is −0.130 at L4. The prediction that L4 would show the largest absolute change was falsified: L0 is more negative (−0.268) in absolute terms. But the content-specificity differentials are equal to three significant figures: L0 = −0.129, L4 = −0.130. Fossilization imprints equally on the embedding layer and the penultimate representation layer; L1–L3 and L5 carry essentially none of it.

The gate/tick dissociation at L4 is the cleanest mechanistic finding: gate tokens (re-sync events) and tick tokens (template) begin the fossilization window with identical rel_dist; by step4000 they dissociate monotonically, gate Δ = −0.083 versus tick Δ = +0.020. Gate tokens exploit fold locality for constraint re-sync; tick tokens remain long-range because template tracking still requires looking back over broader context. The fold helps with intersection; it does not compress the template.

L4h5 remains anomalous: Δ rel_dist = +0.456, the strongest long-range movement in L4, opposite to all other L4 heads. Cross-referenced with sub-d (h5 = maximum entropy sharpening), the combined signature — maximum sharpening plus maximum distance — suggests sharp attention concentrated on a specific distant target. The natural reading was an induction head.

## h5 is a first-gate-token anchor

Sub-experiment f extracted, for each gate token at position t, the peak attended position (argmax of L4h5's attention weight), top-1 weight, and concentration statistics. At step4000 on seqB: 97.1% of gate tokens peak at position 3 with mean top-1 weight 0.638 (typically 0.70–0.80 per individual gate token). Position 3 is `"."` — the period terminating "State is 900.", the first line of the sequence. It is the first gate token in the sequence.

The induction interpretation was not confirmed. h5 is not reaching back to structurally analogous distant content; it is attending to a fixed early position with high concentration. The correct reading is a *first-gate-token anchor*: every subsequent period in the counting sequence — every sentence boundary — attends back to the sequence's first sentence boundary, confirming it belongs to the same structured format.

The temporal development is a qualitative bifurcation. At step1000, h5 was a diffuse local-recency head: r(t, peak_pos) = 0.998 (tracking current position), mean offset 20 tokens, top-1 weight 0.044. By step4000: r(t, peak_pos) = 0.172 (no longer tracking t), top-1 weight 0.638, 97.1% of peaks at a single position. The sub-experiment e distance anomaly dissolves entirely: the +0.456 Δ rel_dist was not induction but a positional artefact — attending to a fixed early position from increasingly late gate tokens means the offset grows linearly with t, producing large mean distance without any new long-range structure.

The local-head controls (h1, h7) have r(t, peak_pos) = 1.000 exactly at step4000, mean offsets 13.2 and 10.1 tokens — one to two lines back, perfect positional tracking.

Three distinct roles at L4 after fossilization: local cache heads (h1, h7, presumably h2–h4, h6) implement the constraint re-sync rule using the immediately preceding context; the global anchor (h5) maintains format-type confirmation throughout the sequence by referencing its opening; and template tracking (tick tokens across all heads) remains long-range because the format string cannot be compressed locally. The fold serves the first role; it does not compress the second or third.

## The effective window unit is a complete line

Sub-experiment g tested the symbolic dynamics reading directly. If L4h1/h7 implement a local transition rule over a fixed window (sub-f found offset ≈10–13 tokens ≈ 1 preceding line), the model should be able to continue counting from any position given only that window, without the opening of the sequence and hence without h5's anchor. We measured H at the gate token in "State is N." as a function of context window size k (tokens), for probes at N ∈ {950, 997, 998, 999, 1000}, across checkpoints.

The pre-registered prediction that H(k=20) would be within 0.5 nats of H_full at step4000 was not confirmed: at k=50 (≈4 preceding lines), H remains 0.65–0.93 nats above H_full for most probes. H_full at step4000 is 0.19–0.25 nats (near-certainty). The 1-line window locates the correct next token but does not achieve full confidence; global context contributes calibration.

The finding that was not pre-registered is the main result. At step4000, H increases from k=4 to k=8 for every probe before dropping sharply at k≈12–13:

| N | k=4 | k=8 | k=12 |
|---|---|---|---|
| 950 | 11.43 | 12.14 | 5.32 |
| 999 | 11.61 | 12.21 | 4.57 |
| 997 | 12.57 | 13.35 | 11.28 |

At step1000 the profile is roughly monotone. More context always helps before fossilization; after fossilization, partial-line context is actively more confusing than no prior context at all.

This is the window-alignment signature. The model has compiled the counting transition into a unit that expects complete lines. A line fragment (k=8 reaches halfway into the preceding line) disrupts parsing in a way that silence does not — the model encounters content it cannot contextualise without the start of the line that gives it meaning. The structure is absent at step1000 and develops in the fossilization window.

The alignment point varies by probe: N=997/998 drop at k=16 rather than k=12, because their lines are 13 tokens (digits 997, 998 tokenise as two tokens each) versus 12 tokens for N=950. The effective window is one complete line, but one line is not a fixed token count.

The prediction that the structural carry at 999→1000 would be harder at k=20 than flat mid-sequence counting was not confirmed: H at N=999 (2.87) is lower than at N=950 (3.30) at k=20. The pre-carry approach (N=997, 998) is likewise easier. Structural landmarks — the most salient events in seqB — are more compressible at limited context than featureless mid-sequence positions, because the approach pattern (consecutive 9s) is itself a strong signal. The fold geometry has specifically optimised the carry as a highly constrained event; that constraint is recoverable from 1 preceding line.

## The coherent picture

Three mechanisms develop during the step2000→4000 window and persist at step143000:

The *local transition rule* (L4h1, h7): one complete preceding line, r=1.000, offset 10–13 tokens. Implements the increment rule, handles carries within the window. This is the sliding block code the symbolic dynamics picture predicts — but the block is a line, not a fixed token count.

The *format anchor* (L4h5): attends to position 3 (first sentence-boundary token in the sequence) from every subsequent sentence boundary, 97% concentration with 0.70–0.80 weight. Provides persistent confirmation that the current computation belongs to the same structured format established at the sequence's opening. This is not required for finding the correct next token (the 1-line window suffices) but contributes to the near-certainty available at full context.

*Template tracking* (tick tokens, all heads): remains long-range. The format string requires looking back over more context than a single line provides. The fold does not touch this.

The productive falsifications across the five experiments each refined the picture rather than abandoned it. Content-specificity ratio (not absolute magnitude) is the fossilization signature. L0 and L4 are equally content-specific — the fold's signature spans both ends of the stack. h5 is an anchor (not an induction head), which resolves the sub-e distance anomaly as an artefact. And the 1-line window is sufficient for transition but not for calibration, with the non-monotone alignment effect confirming that the window is structurally real and line-aligned.

What remains unrun: activation patching of h5 to determine whether it is load-bearing for the calibration gap (full-context H = 0.19 vs 1-line-context H ≈ 4–5 nats); key-vector alignment in L4 to test whether key vectors rotate toward L0 stratum boundaries in the step2000→4000 window (the direct mechanistic test of the fold-geometry account); and the intermediate size range between 14M and 70M, which would locate the critical parameter count for fold formation.
