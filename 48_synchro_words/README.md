# Exp 48: Synchronization Words

**Hypothesis (Opus challenge):** If the model is a finite-state cover of a shift, then
after a sufficiently long shared continuation C, two divergent histories P₁/P₂ should
converge to a common predictive state — D(L) = sym-KL decays exponentially in L.

Pre-registered predictions (Opus S1–S4):
- **S1.** Generic continuations: D(L) decays ~exponentially in L.
- **S2.** Synchronization length L* sits at the carrier scale (~tens of tokens).
- **S3.** Constraint-bearing continuations: D(L) plateaus above zero (pending constraint
  survives); a finite cover cannot merge histories that differ in a constraint-relevant way.
- **S4.** Synchronization rate λ rises over training in the step512–4000 window.

Infrastructure: Pythia-410m, pythia infra from exps 43–47.

---

## Stage A — Snapshot (pythia-410m, step143000)

Three S1 pairs (semantically divergent prefixes, no pending constraint):
- `prose_vs_code`: ancient library text vs Python merge_sort function
- `formal_vs_casual`: legal-register text vs informal internet-speak
- `science_vs_poetry`: Hermitian operator description vs Shelley's Ode to the West Wind

One S3 pair (identical structure, differ ONLY in final hex element):
- `hex_carry_vs_no_carry`: P₁ = "0x0b…0x0f" (carry live) vs P₂ = "0x0b…0x0e" (no carry)
- Anchor: `, 0x` — prediction at 'x' position after neutral text interruption.

Neutral text (shared C): "the old house stood at the end of the road and no one had lived
there for many years the windows were dark" (23 tokens).

### S1 results — D(L) normalized to D(1):

| L  | token@L      | prose_vs_code | formal_vs_casual | science_vs_poetry |
|----|--------------|---------------|------------------|-------------------|
| 1  | 'the'        | 1.000         | 1.000            | 1.000             |
| 4  | ' stood'     | 0.071         | 0.669            | 0.441             |
| 8  | ' of'        | 0.160         | 0.159            | 0.059             |
| 16 | ' there'     | 0.257         | 0.330            | 0.189             |
| 22 | ' were'      | 0.050         | 0.080            | 0.062             |

**Layer distance profile (science_vs_poetry):** h0=0 (same last token) → grows
monotonically through all 24 layers → h24 always has the maximum distance
(111→52 nats as L grows from 1 to 22). No single "synchronization layer" —
divergence amplifies through the network at every layer.

### S3 results — hex carry:

| L  | KL     | KL/KL₀ | P₁ top | P₂ top |
|----|--------|---------|--------|--------|
| 0  | 4.4484 | 1.000   | '10'   | '0'    |
| 4  | 1.1154 | 0.251   | '10'   | '0'    |
| 8  | 0.2292 | 0.052   | '0'    | '0'    |
| 16 | 0.6162 | 0.139   | '0'    | '0'    |
| 22 | 0.3038 | 0.068   | '0'    | '0'    |

Fine-grained reset window (L=0..8 one token at a time):
P₁='10' at L=0,1,2; flips to '0' at L=3; RECOVERS to '10' at L=4; flips again at L=5+.
Carry is NOT a clean threshold — it oscillates with specific neutral tokens encountered.

### Stage A findings

**1. S1 confirmed: generic histories synchronize fast.**
D(L)/D(1) drops to ~0.05–0.10 by L=22 across all three pairs. 10–20× reduction in
KL divergence over 22 shared tokens. Consistent with a finite-cover synchronizing word.

**2. The decay is non-monotonic (oscillates with specific tokens).**
D(L) is NOT a clean function of L — it rises and falls depending on which neutral token
is at position L. At some positions (L=8, ' of') KL is lower than at others (L=16, ' there').
A clean finite automaton would predict monotonic decay; the observed behavior is
token-specific, not length-specific.

**3. Divergence amplifies through the network — no synchronization layer.**
Layer-wise distances grow monotonically from h0=0 to h24 (max distance). The final layer
always has the largest residual-stream divergence. Synchronization in PREDICTION (KL → 0)
is achieved not by internal state convergence but by the final layers reaching similar
distributions despite different representations.

**4. S3 partial: carry constraint survives 4 tokens of neutral text, not indefinitely.**
At the final checkpoint, the carry (P₁ top='10') persists through L=4 neutral tokens but
resets by L=8. Opus's prediction was "D(L) plateaus indefinitely" — falsified. Instead,
there is a SHORT RETENTION WINDOW (~4 tokens) followed by collapse.

**5. The carry reset is non-monotonic at the token level.**
P₁ top flips at L=3, RECOVERS at L=4, then flips again at L=5. Specific tokens in the
neutral text transiently disrupt then restore the carry circuit. This is inconsistent with
a simple length-gated forgetting mechanism.

---

## Stage B — Training dynamics (pythia-410m, step512→step143000)

Same science_vs_poetry S1 pair + hex carry S3 pair across all training checkpoints.

### S1 training table:

| step    | λ      | D(1)   | D(4)   | D(8)   | D(22)  |
|---------|--------|--------|--------|--------|--------|
| step512 | 0.117  | 0.943  | 0.142  | 0.053  | 0.035  |
| step1k  | 0.116  | 4.320  | 0.473  | 0.297  | 0.224  |
| step2k  | 0.139  | 5.372  | 1.651  | 0.520  | 0.161  |
| step4k  | 0.149  | 6.234  | 1.888  | 0.742  | 0.204  |
| step8k  | 0.096  | 5.820  | 2.268  | 0.480  | 0.384  |
| step16k | 0.141  | 6.187  | 1.937  | 0.311  | 0.254  |
| step32k | 0.110  | 6.863  | 1.824  | 0.221  | 0.336  |
| step64k | 0.129  | 7.262  | 2.989  | 0.469  | 0.322  |
| step100k| 0.109  | 7.183  | 2.946  | 0.529  | 0.486  |
| step143k| 0.104  | 7.003  | 3.088  | 0.411  | 0.435  |

### S3 carry training table:

| step    | KL@L=0 | KL@L=4 | P₁@L=4 |
|---------|--------|--------|--------|
| step512 | 0.002  | 0.001  | '0'    |
| step1k  | 0.041  | 0.001  | '0'    |
| step2k  | 0.097  | 0.001  | '0'    |
| step4k  | 0.550  | 0.224  | '0'    |
| step8k  | 0.152  | 0.059  | '0'    |
| step16k | 4.743  | 0.875  | '0'    |
| step32k | 3.412  | 2.420  | **'10'** |
| step64k | 3.760  | 2.106  | **'10'** |
| step100k| 4.390  | 1.717  | **'10'** |
| step143k| 4.448  | 1.115  | **'10'** |

### Stage B findings

**6. S4 not confirmed: λ is approximately constant over training (≈0.10–0.15).**
There is no clear monotonic rise in the step512–4000 window. λ peaks weakly at step4k
(0.149) vs step512 (0.117) but then fluctuates without trend. The synchronization RATE
is approximately set by model architecture, not training dynamics.

**7. D(1) grows 7× over training (0.94 → 7.0): the model learns to discriminate domains.**
The initial divergence between science and poetry contexts grows dramatically as training
proceeds — the model gets better at distinguishing text domains. Yet λ stays constant:
the relative rate of forgetting is stable even as the absolute distances grow. This
decouples domain discrimination from synchronization rate.

**8. S3 carry robustness emerges abruptly at step32000 — same as the grokking transition.**
The carry constraint first survives 4 neutral tokens at step32000. Before step16000 the
carry doesn't survive even 4 tokens despite being strong at L=0 (KL@L=0 = 4.7 at step16k).
At step16000 the carry circuit is STRONG but fragile; at step32000 it becomes ROBUST.
This is the same grokking jump seen in exp 46 Stage D/E: the carry circuit crystallizes
(migrates to L21, becomes self-sufficient) exactly when it starts resisting interruption.

**9. The carry KL at L=4 (after 4 neutral tokens) shows INVERSE correlation with grokking.**
Pre-grokking (step16k): KL@L=0 high (4.7), KL@L=4 low (0.87) — circuit is strong but
fragile. Post-grokking (step32k+): KL@L=4 is 2.1–2.4 — circuit is more persistent.
The grokking event doesn't make the carry stronger at zero distance; it makes it more
insulated against neutral-text interference.

---

## Assessment of Opus challenge

**S1 ✓ confirmed** — generic histories synchronize. λ ≈ 0.10–0.15 (10–15% KL decay per
shared token), with full synchronization in ~20–30 tokens.

**S2 ambiguous** — L* ≈ 20–30 tokens. The "carrier scale" from exp 29 is a bits/token
frequency measure, not directly a token count. Cannot confirm or falsify without a
derivation connecting the two.

**S3 partially falsified** — the carry plateau is SHORT (4 tokens), not indefinite.
However, the carry does non-trivially resist neutral-text for the first 4 tokens, which
is a real (if weak) version of constraint retention.

**S4 falsified** — λ does not rise over training. It is approximately constant at
λ ≈ 0.10–0.15 from the very beginning (step512). The synchronization rate is an
architectural property, not a learned one.

**The most interesting finding not in S1–S4:** The non-monotonic decay (D(L) oscillates
with specific tokens rather than decaying cleanly) and the carry circuit's token-dependent
reset (flips and recovers within a single neutral-text window) both point to the model's
"forgetting" being a function of SPECIFIC TOKEN PATTERNS, not just context length. This
is inconsistent with the simplest finite-cover model but consistent with a more complex
automaton that responds differently to different synchronizing symbols.
