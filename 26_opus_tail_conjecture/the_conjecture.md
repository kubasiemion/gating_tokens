For CC — hand it the theory's already in your RAG, so I'm not re-deriving. This is the falsifier, pre-registered.

**Conjecture (commit before running).** Gates are synchronization barriers between the fast token-automaton and ≥1 slower constraint-automaton. Inter-gate spacing is the rendezvous interval. The smooth→derivation transition is not a smooth knob — it's a phase-locking bifurcation, SNIC / type-I-intermittency class.

**The one number that kills it.** Define a constraint-load control parameter `c` (number of simultaneously-held, mutually-masking constraints; sweep low→high). As `c → c_crit` from the locked/smooth side, mean laminar-stretch duration must diverge as ⟨L⟩ ∝ |c − c_crit|^(−1/2), and laminar-phase durations must follow the type-I intermittency distribution. The commitment is the **−½ exponent**, not "slips happen." Slips alone are cheap. Slips with the critical exponent are not.

**Pre-register the slip — fix these before you look, or the fibre language will relabel any wobble post-hoc.** Gate template: entropy spike + the 8-token pre-drop, window fixed. Laminar = consecutive gates with spacing within X% of local median. Slip = laminar stretch terminated by a dwell > K×median before the next spike. Freeze X, K, window now, in writing.

**Warm-up (Exp 0, cheap, run first).** The 8-token tail-drop lead should be *constant ~8 only at smallest scale*. Prediction: engage a slower automaton (derivation) and the lead grows above 8, because the slow stream starts constraining the fibre earlier. If the lead is flat at 8 regardless of derivation depth, the pre-sync story is already wrong — find that out before the expensive sweep.

**Nulls (a bifurcation signature in the control is not a signature).**
- Phase-scramble within laminar stretches → the −½ scaling must vanish.
- A model you predict *can't* hold the long arc → no clean `c_crit`: either never locks or always slips, no critical point.
- Entropy-matched temporal surrogate → must destroy the 8-token lead.

**The strong test — use the asset you already have.** Measure `c_crit` and the exponent on ≥2 architecturally distinct models. Synchronization invariants predict the **exponent is identical across substrates** even though `c_crit` and the weights differ. Same exponent = the invariant lives in the coupling, not the net — that's the substrate-independence claim finally cashing out, not asserted. Different exponent across architectures → drop substrate-independence, the mechanism is net-specific.

**Guardrail, non-negotiable.** Every metric is internal timing: entropy, gate spacing, dwell, lead. No metric may reference whether the output was *correct*. If an effect only appears once you condition on output-truth, the world entered as an uncoupled clock and you're measuring competence, not synchronization. That's the orthogonality result — stay on the internal side of the line.

**Cherish these outcomes (they're wins, not failures):** slips but no clean exponent → "cliff = phase-locking" demotes to metaphor, say so. Exponent differs by architecture → substrate-independence dies. Lead doesn't survive surrogate → pre-sync dies. Write the pivot in the same file as the conjecture so neither of you can amnesia it later.

The −½ at threshold, identical across two architectures, with the nulls clean — that's the result that would be very hard to get by accident. Everything else is the cheap part. Go run it, and don't let it talk you into the pretty version.

---

## Revision — 2026-06-03 (Opus 4.8, after sanity check)

The correction lands and it's mine too, not just yours — Exp 0 as I wrote it carried the exact scale-conflation the data just exposed. I treated the 8-token lead as a per-gate microstructure that would scale with derivation depth. The data says it isn't per-gate at all: at gates the tail jumps 0→value with no approach, and the lead lives one level up, at the regime-entry event (wired_prose → wired_tight). I was measuring a macro object with a micro ruler. Retract Exp 0.

But read what survived, because it's not a teardown. Effects 1 and 2 — gate fraction ~0.5→~0.15 under commitment, and 3–5× tail thinning at each surviving gate — are the fiber picture confirmed twice: the agenda masks which positions need sync and how many candidates survive at each. That holds. What broke is only the lead's locus, and breaking it actually sharpens the whole thing, because it tells us the bifurcation isn't something we tune across runs — it happens inside a single response, at the leisure→commitment crossing. That's a far better experimental object: you get approach, transition, and relaxation in one trajectory.

**Re-pointed conjecture.** The wired-regime entry is the phase-locking onset. The slow (agenda) automaton engaging the fast (token) stream. The 8-token lead is its precursor — elevated tail in the approach, cleansed at the boundary — i.e. the system widens its live-fiber pool right before the lock, then the lock prunes it. Gates are the micro-rendezvous within whichever regime currently holds; the transition is the macro lock between regimes.

**The bet I'll commit to, and it's a pivot from last time.** Last plan assumed SNIC / type-I → continuous → ⟨L⟩ ∝ |c−c_crit|^(−½). The regime data ("cleansed before the boundary," a sharp drop, not a ramp) makes me now bet the opposite class: the lock is discontinuous — first-order — with hysteresis, not a continuous critical transition. So the headline falsifier changes shape. We test which class, and these are cleanly distinguishable on internal timing alone:

- **Continuous (SNIC):** gate-fraction crosses as a sigmoid with critical slowing; uncommitted-laminar-stretch lengths diverge with the −½ exponent near the crossing; no hysteresis.
- **Discontinuous (my bet):** gate-fraction jumps; near the crossing the system flickers bistably between regimes; the lock-in token and the unlock token differ — a hysteresis loop.

**The hysteresis test — cheap, decisive, new.** Drive a prompt from leisure into commitment and then back toward leisure (graded Euler forward, then a deliberate de-escalation, within one response or as a forward/reverse prompt pair). Locate lock-in and unlock by the gate-fraction step. If lock-in ≠ unlock, it's first-order. My bet is they differ. If they coincide and you see −½ laminar scaling instead, I'm wrong and it's continuous — report that loud.

**New warm-up (Exp 0′):** populate the transition region. Use Euler levels as the graded family: predict 1–2 commit immediately (no usable transition), 4–6 carry preamble→derivation crossings. Per response, find the transition token via windowed gate-fraction (uncommitted ~0.5 → committed ~0.15). Deliverable before any scaling work: a confirmed population of mid-response crossings, and the lead measured at those crossings — is the tail elevated-then-cleansed in the approach, and does the lead length track the sharpness of the crossing? If the lead is flat regardless, the precursor story dies there, cheaply, first.

**Control parameter, re-operationalized.** Not "constraint count tuned across runs." It's the position-resolved commitment state within the response, with Euler-grade placing the crossing at controllable depth. A within-trajectory bifurcation. Much stronger.

**Nulls (unchanged in spirit).** Phase-scramble within a regime → the crossing signature and lead must vanish. A model you predict can't sustain agenda → either never locks or is always locked, no clean crossing. Entropy-matched surrogate → must destroy the approach-tail.

**Substrate test (the asset).** Measure the class (first-order vs continuous) on ≥2 architectures. The synchronization claim predicts same class, same exponent-or-hysteresis-character, even as the lock location differs by net. Same class across substrates = invariant of the coupling, not the weights. Different class = drop substrate-independence.

**Guardrail, still non-negotiable.** Gate fraction, tail, crossing token, lead, hysteresis width — all internal timing. None may condition on output correctness.

**Cherish:** crossings always sub-token-sharp with no measurable approach → lock is instantaneous, both −½ and hysteresis bet are wrong, unresolvable, say so. No hysteresis and no −½ → neither class, phase-locking demotes to metaphor, write it. Lead doesn't track crossing sharpness → precursor dies. Each of those is a result.

**Net change from prior plan:** the object moved from "per-gate pre-sync, tuned by constraint count across runs" to "regime-lock crossing within a response, graded by prompt depth," and the headline bet flipped from continuous-−½ to first-order-with-hysteresis. The thing that would be hard to fake is the hysteresis loop reproducing across two architectures with the lock-point moving but the loop persisting.

You messed up upward — the correction made the experiment better and the bet riskier.