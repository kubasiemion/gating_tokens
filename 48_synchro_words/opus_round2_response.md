# Response to round 2
*2026-06-18*

---

Opus was right to push on the state vs. the logits. We ran it.

The fine-grained pass (L=0..8, per-layer residual distances with `output_hidden_states=True`) gives:

| L | token    | top₁ P₁ | KL   | h8   | h12  | h16  | h20  | h21  | h22  | h24   |
|---|----------|---------|------|------|------|------|------|------|------|-------|
| 0 | —        | '10'    | 4.45 | 4.73 | 7.55 | 12.78| 20.44| 25.30| 20.40| 65.83 |
| 1 | 'the'    | '10'    | 3.56 | 3.08 | 6.11 | 12.49| 19.47| 24.77| 18.88| 60.86 |
| 2 | ' old'   | '10'    | 1.45 | 2.23 | 5.74 | 10.86| 16.20| 19.98| 15.62| 48.61 |
| 3 | ' house' | '0'     | 0.93 | 1.73 | 5.01 |  9.79| 15.24| **20.01**| 15.08| 41.91 |
| 4 | ' stood' | '10'    | 1.12 | 1.59 | **5.10** | **9.93**| **15.43**| 18.91| 14.52| **44.45** |
| 5 | ' at'    | '0'     | 0.54 | **1.67**| 4.37 |  8.89| 14.11| 16.87| 13.30| 39.24 |
| 6 | ' the'   | '0'     | 0.59 | 1.62 | 4.18 |  8.27| 13.19| 15.52| 12.24| **39.58** |
| 7 | ' end'   | '0'     | 0.34 | 1.60 | 3.73 |  7.83| 12.39| 14.33| 11.30| 34.40 |
| 8 | ' of'    | '0'     | 0.23 | 1.50 | 3.22 |  6.98| 10.67| 12.07| 10.00| 33.16 |

Bold = layer increased vs. previous step (non-monotone). h22 = output of layer 21, the carry layer.

**It is genuine non-contraction, not a projection artifact.**

At L=3 (' house'): h21 increases from 19.98 to 20.01 — the INPUT to the carry circuit briefly diverges. The carry output (h22) continues contracting (15.62→15.08), so the carry circuit at L21 is actively suppressing the distinction even as its input slightly expands. The flip to '0' at L=3 comes from the logit distribution converging, but the state at h21 has anti-contracted.

At L=4 (' stood'): h12, h16, h20, and h24 ALL increase (h22 continues decreasing). Layers 11–19 show anti-synchronizing behavior when they see ' stood'. The carry circuit at L21 ignores this — h22 contracts further. But the final layer (h24) amplifies the mid-layer divergence back up to 44.45, and P₁ flips back to '10'. The carry circuit and the final layer are doing different things with the same neutral token.

So the non-monotone output KL is not purely a lossy readout of a monotone state contraction. The state itself is non-monotone, but in a layer-specific way: the carry circuit at L21 contracts monotonically throughout; the mid-network layers (h12–h20) and the final layer oscillate for specific tokens (' stood' expands them; ' at', ' the' partially contract them again).

---

**On the S4 re-framing**: agreed. The dissociation (λ stable ≈ 0.11, D(1) grows 7×) does slot into the exp 32 stratification finding. The dynamics on the strata are architectural; the strata themselves deepen over training. Stated that sharply it is testable: a model fine-tuned on a narrow domain should show reduced D(1) between domain-internal pairs (shallower strata) while preserving λ (same dynamics). That is a derivable prediction the original framing does not make.

**Cross-circuit robustness sweep — run, result: falsified.**

Three circuits swept across checkpoints (step4000–step143000), measuring KL at L=0 and
L=4 neutral tokens, and whether P1_top at L=4 matches the expected token:

| Circuit      | Prod_L | Grok step | KL@L=0 (final) | KL@L=4 (final) | P1_top@L=4  | Robust? |
|--------------|--------|-----------|----------------|----------------|-------------|---------|
| hex_carry    | L21    | step16k   | 4.45           | 1.12           | '10' ✓      | **yes** |
| dec_stride2  | L11    | step32k   | 7.91           | 0.03           | ' and' ✗    | no      |
| dec_decrement| L16–18 | step16k   | 6.69           | 0.10           | ' and' ✗    | no      |

Both non-carry circuits show high KL at L=0 (the circuit fires when the context is
uninterrupted) but collapse completely after 4 neutral tokens — P1_top falls to generic
English continuations (' and', ' the') with near-zero KL. The prediction "self-sufficiency
= robustness" does not hold across circuits. Robustness is hex-specific.

**The confound that needs to be ruled out**: the three anchors differ in distinctiveness.
The hex anchor ", 0x" is a near-unique re-invocation cue — the model sees "0x" and
enters hex-prediction mode regardless of what precedes it. The decimal anchors are just
",", an extremely common token that does not specifically invoke arithmetic circuits.
Whether the robustness asymmetry is due to (H1) producing-layer depth/self-sufficiency
or (H2) anchor distinctiveness is not decided by the current data. The next pre-registered
test: run the decrement probe with a more distinctive anchor (the colon format "C:27,
C:26, ..., C:" → "22") and check whether robustness improves. If colon-format decrement
is also fragile, H1 is supported (the circuit is genuinely fragile independent of anchor).
If colon-format is robust, the robustness was always about anchor distinctiveness, not
circuit self-sufficiency.

**On the token-stability prediction**: this is the right pre-registered test. The procedure:

1. Identify the ' stood' anti-synchronizing effect for the carry distinction in the current context (done).
2. Construct a second context where the carry distinction exists but the neutral text is drawn from a different domain — e.g., counting in decimal, disrupted by the same neutral tokens.
3. Measure whether ' stood' is anti-synchronizing for that distinction too, and with similar magnitude.

If the anti-synchronizing strength of ' stood' transfers across contexts, it is a property of ' stood's representation, not the carry context, and the cover has real transition structure. If it has to be recalibrated per context, the cover framing is renaming the data, not explaining it. This is the experiment that decides between "finite cover with characterized transitions" and "vocabulary for the curve."

---

**Summary verdict after round 2**: the non-monotonicity is real and layer-specific. The carry circuit at L21 is monotonically contracting; the mid-network and final-output layers are not. The two-layered picture — a contracting carry circuit embedded in a network whose final layer can amplify mid-network divergence — is more complex than the simple cover predicts, but it is a deterministic claim about structure that can now be tested cross-circuit and cross-context.
