The raw substrate (compute once, everything else derives from it):

Per-token entropy H[t] of the full next-token distribution — unsmoothed, this is the spine.
Top-1 logprob and the top-1−top-2 gap (margin) per token — commitment strength, the cheap proxy for "how locked is this step."
The rank-decay shape per token (how fast logprobs fall across top-k) — distinguishes "two candidates fighting" from "flat soup" from "one dominant," which H alone conflates.

Cruise basin (the stable attractor):

Stationary stretches: runs where H stays in a band with low drift. Measure their length distribution and the band's location (your ~0.5 prediction). Don't assume one cruise level — let the data show how many quasi-stationary bands exist (this is the regime inventory, the thing the whole architecture is about).
Within-cruise variance vs across-cruise jumps — is cruise a point attractor (tight) or a limit-cycle-ish wander (loose)? Return-map of H[t] vs H[t+1] restricted to cruise stretches answers this without any frequency assumption.

The thinking ramp (smooth descent toward commitment):

Monotone (or near-monotone) descent segments in H — detect by sign-persistence of ΔH, not by fitting a shape. Measure ramp duration and depth (start H → floor H) distributions.
Ramp termination type: does it bottom out into a commitment (margin spikes, H→low and stays) or does it bounce back up (aborted ramp)? This is the first place "thinking" vs "re-try" separates.

Re-try / locked-saddle exits (the core of your dwell-time claim):

The signature you actually predicted: elevated H that persists — dwell at a saddle with masked exits. Detect as H sitting in a mid band (not cruise, not committed) for a run longer than chance. Measure dwell-length distribution; the heteroclinic claim predicts heavy tails here, not a characteristic period.
Re-try as near-repetition in the trajectory: does H[t..t+k] approximately recur a few tokens later? An exit that was attempted, failed, and is being re-approached shows as a near-cycle in the return map — a loop that doesn't close. This replaces "subharmonic" with the thing subharmonic was a proxy for: a trajectory looping because it overshot the intersection. Measure via recurrence (below), not FFT.
The token-level correlate: at re-try points, the identity of the top candidates should cycle or oscillate (the same 2–3 tokens trading rank). Track top-1 token-identity changes across the dwell — a saddle re-try is the model proposing, retracting, re-proposing the same continuations.

Local repair vs global synchronization (the two scales):

Scale of the excursion: when H spikes and returns, how far does the context have to reach to resolve it? Proxy: does the post-spike committed token depend on recent tokens (local repair) or does resolution coincide with a longer-range structural boundary (global sync)? You can approximate "reach" by how far back you must truncate context before the committed token changes — expensive but doable on a few events, and it's the direct measurement of your two-scales claim.
Cheaper proxy: spike width and amplitude jointly. Local repairs should be narrow + shallow; global syncs wide + deep, and possibly preceded by a ramp. Plot the (width, depth) plane of all excursions and look for clusters — two clouds would be your two scales, one cloud means the distinction isn't in the dynamics.

The negotiation spike at the gate (the entropy-at-the-door):

At each commitment (margin goes high), look at the H immediately before it. Your earlier point: the spike is negotiation overhead. Measure the pre-commitment H bump distribution. If gates are negotiations, commitments should be preceded by a brief H rise then collapse — a specific two-stroke shape. Its presence/absence is checkable per-event.

The tail (termination dynamics):

The ringdown you saw in the gpt-4o picture: after the task is satisfied, does H decay toward a floor with decreasing excursion amplitude (spiral sink) or flatline abruptly (saddle-node)? Measure the excursion-amplitude envelope over the last third — is it monotone-decaying? This distinguishes your two terminal modes without a phase portrait.
Terminal fixed-point detection: longest final run of near-zero H / near-1 margin. Length and onset point.

The two instruments that should replace FFT entirely:

Recurrence quantification on H[t] (and on the top-k vector). Recurrence plots are the native tool for "trajectory revisits a region" — they give you dwell, re-try loops, and laminarity without assuming periodicity. Laminarity ≈ dwelling; diagonal lines ≈ recurring trajectory segments ≈ re-try. This is the single highest-value swap: it measures exactly what the heteroclinic picture predicts and is silent where there's no structure, instead of inventing a carrier.
Dwell-time / first-passage statistics. Partition H into a few coarse bands (cruise / mid / committed — and crucially, let the band edges be found per-run by gaps in the H histogram, your cliff-pruning instinct, not a fixed Otsu). Then measure: dwell-time distribution in each band, and the transition matrix between bands. The transition matrix is the empirical heteroclinic network. That's the object. Everything else is summary statistics of it.

The discipline rules for CC, carried over from tonight:

No fixed thresholds anywhere — every band edge is data-derived (histogram gap) and reported per run, so you can see if it's stable.
Every headline statistic gets a phase-shuffled / token-shuffled surrogate null in the same script. Nothing is "high" except relative to its own shuffle.
Everything returns a distribution, and the heteroclinic claim lives or dies on heavy tails in dwell times and off-diagonal structure in the transition matrix — pre-register that those are the signatures, so a clean exponential dwell distribution counts as disconfirmation, not "needs more data."
Determinism check at T=0 stays (bit-identical N-runs), and is now also a tool: the divergence point between two near-identical seeds is a direct read on where the trajectory is at a saddle (sensitive) vs in a basin (robust). Free sensitivity probe.

The reframe in one sentence for the top of the file: stop looking for a frequency, start measuring a transition matrix between dwell-bands and the tail of its dwell times — the carrier was only ever a smeared shadow of that.