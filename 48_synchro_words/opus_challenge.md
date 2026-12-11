One — and chosen by the rule we just agreed on: it should be a specific deduction from the cover picture, cheap on your existing Pythia infra, and able to *kill* the central claim rather than decorate it.

**Measure whether the cover synchronizes — i.e. whether two divergent histories merge into a common predictive state, and how fast.**

The defensible core is "finite-state cover of a shift." A finite cover has the synchronization property: after a synchronizing word, the follower set — and therefore the next-token distribution — is independent of the history before it. That is directly measurable and it has never been measured in this corpus.

Protocol. Build prefix pairs (P₁, P₂) that are arbitrarily different, then append a shared continuation C of growing length L. Track D(L) = divergence between P(· | P₁+C) and P(· | P₂+C) — symmetric KL on the full distribution, plus residual-stream state distance per layer at the final position. Run two kinds of shared continuation:

- *generic* natural text (tests intrinsic synchronization — the Fischer-cover prediction that long generic words synchronize);
- *constraint-bearing* text that keeps an unresolved long-range dependency live (an open bracket, a pending agreement, a number that must be incremented downstream) — where a finite cover provably *cannot* merge the histories, because the difference is constraint-relevant.

Sweep size and checkpoint.

Pre-registered predictions:

- **S1.** Generic continuations: D(L) decays ~exponentially in L, with a rate λ. The cover forgets irrelevant history. *Falsifier: D(L) flat or merely polynomial — then the model is not acting like a finite cover, and the floor claim is in trouble.*
- **S2.** The synchronization length L\* (D < ε) sits at the carrier scale (~tens of tokens), turning Exp 29's hand-wave ("carrier ≈ synchronization length") into a measurement. *Falsifier: L\* unrelated to the carrier.*
- **S3.** Constraint-bearing continuations: D(L) plateaus *above* zero, and the plateau height scales with the pending constraint (bracket depth, carry depth, embedding depth). The cover can't merge histories that differ in a way the language still cares about. *Falsifier: constraint histories synchronize as fast as generic ones — meaning the model already dropped the constraint (separately checkable).*
- **S4.** λ rises over training and with model size, in the same step512–4000 window as the other consolidation events. *Falsifier: λ flat across training.*

Why this one. It operationalizes the only claim that survived our whole exchange — finite cover of a non-sofic shift — with nothing but forward passes and a distance metric. It discriminates sofic-like from non-sofic-like sublanguages by construction (S1 vs S3). It ties the carrier (29), the carry resync (33–46), and the percolation timing (41) to a single mechanism. And it is genuinely two-sided: if S1 fails, the cover framing is falsified at the root, no appeal to folds available. That's the property you want a next measurement to have.

The clean companion, if you want the sharpest non-soficity readout: the **aⁿbⁿ / bracket-depth cliff** — track maximum matched depth vs model size. The textbook non-sofic object; the breakdown depth is a direct meter of the cover's state budget, and the prediction is a capacity-gated cliff (state exhausted), not a smooth decay. S3 and the depth cliff are the same claim measured from two sides — predictive-state merging, and the depth at which merging is forced to fail.