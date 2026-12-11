# Experiment 27 — Head-span scaling: does the slowest head grow non-linearly with model size?

*Registered 2026-06-03*

---

## Conjecture

Gates are synchronization barriers between the fast token-automaton and ≥1 slower
constraint-automata. Each constraint-automaton is materialized as a consistency fiber
tracked by dedicated head machinery. The **slowest head** — the one maintaining the
highest-level agenda fiber (the "what are we doing here" constraint) — defines the
longest rendezvous interval visible in the generation signal.

**Claim (a):** the bigger the model, the slower the slowest head. Larger depth means
longer effective span for the highest-level fiber.

**Claim (b):** the slowdown is **non-linear** — specifically super-linear in parameter
count, consistent with exponential growth in effective span as a function of layer
depth (log-depth theorem: effective span ∝ 2^layers).

**The Piaget framing:** if automata sizes are random and unstratified, there is no
cliff — the relationship is linear or flat. But cognitive development theory (Piaget)
argues that abstraction levels are *discrete*, not continuous: concrete operational →
formal operational → post-formal. If consistency fibers are organized in discrete
levels of abstraction, the slowest head should show **step-function behavior** at
certain model scales, not a smooth curve. This is mostly upside: a null result
(linear, no cliff) demotes the automaton story; a cliff confirms a specific,
unexpected structure.

---

## Two operationalizations of "slowest head" — track both

Both are pre-registered. They may agree or disagree; disagreement is itself a finding.

### Signal A — Attention span

For each head h at each token position t:

```
span_A(h, t) = Σ_i attention_weight(h, t, i) × |t − i|
```

Effective span of head h across a response = mean over positions t of span_A(h, t).

**Slowest head (A):** argmax over heads of mean effective span.

This measures where attention mass is concentrated along the sequence. A head with
span 50 is looking ~50 tokens back on average.

### Signal B — Activation autocorrelation period

For each head h, extract the scalar activation magnitude (or a summary statistic of
the attention pattern) at each token position. Compute the autocorrelation function
of this time series over the response. The **dominant period** is the lag at which
autocorrelation peaks (beyond lag 1).

**Slowest head (B):** argmax over heads of dominant autocorrelation period.

This measures the temporal rhythm of each head's firing — how often it "activates"
relative to the carrier. A head with period 100 tokens is cycling at ~1/100t, much
slower than the carrier (~1/33t).

**Why track both:** span_A measures where attention looks; span_B measures when the
head fires. These are geometrically independent. A head could look far back (high A)
but fire every cycle (low B), or look locally (low A) but fire rarely (high B). If
both measures agree on the "slowest head," the claim is robust. If they disagree,
the two signals are tapping different aspects of the automaton structure.

### Signal C — Training weight velocity (per Gemini's reading, 2026-06-03)

For each head h, extract the attention weight matrix W_attn(h) at consecutive Pythia
training checkpoints. Compute the Frobenius norm of the weight difference:

```
velocity_C(h, step) = ||W_attn(h, step+1) − W_attn(h, step)||_F / Δstep
```

**Slowest head (C):** argmax over heads of mean velocity_C across the training run
(equivalently: the head whose weights change least per training step).

**Pythia checkpoints:** available at ~150 steps across the full training run for all
8 model sizes. Identical architecture across sizes means head indexing is consistent.

**Why this might connect:** if the fiber-head conjecture holds, the head tracking
the longest-range constraint should be the most stable once learned — fundamental
structure fossilizes early and changes little thereafter. The slow-to-train head and
the long-range inference head would then be the same object.

**Why it might miss:** training velocity is a property of the *learning process*,
not the *computation*. A head could be slow to train because it's redundant or
under-constrained, not because it's tracking something long-range. The connection
is plausible but not derived. Flag this openly: Signal C is exploratory.

**The cross-correlation test:** do Signals A, B, C agree on which head is slowest
within each model size? Agreement across all three = robust identification of the
tracking machinery from three independent angles. Disagreement = the training
dynamics and inference dynamics are measuring different things — also a real finding.

---

## Falsification conditions

| Result | Interpretation |
|---|---|
| Slowest span grows super-linearly with depth | Log-depth theorem confirmed in attention channel |
| Slowest span grows linearly with params | Scaling effect only; depth story wrong |
| Slowest span flat or random across sizes | Automata sizes are unstratified; demotes the fiber picture |
| Step-function / cliff at specific scale | Discrete abstraction levels (Piaget): new fiber tier emerges |
| Signal A and B agree on slowest head | Robust identification of the tracking machinery |
| Signal A and B disagree | Two independent mechanisms; need to understand both |

**The cliff is the key result.** A smooth curve with no cliff says the automata are
on a continuum. A cliff says a new abstraction level becomes structurally possible at
a specific depth — the kind of threshold that Piaget predicts and the deception schema
finding (requires ~8 layers above baseline) independently suggests.

---

## Model family

**Pythia suite** — same architecture at 8 scales, eliminates confounds from
architectural changes:

| model | layers | d_model | params |
|---|---|---|---|
| pythia-70m | 6 | 512 | 70M |
| pythia-160m | 12 | 768 | 160M |
| pythia-410m | 24 | 1024 | 410M |
| pythia-1b | 16 | 2048 | 1B |
| pythia-1.4b | 24 | 2048 | 1.4B |
| pythia-2.8b | 32 | 2560 | 2.8B |
| pythia-6.9b | 32 | 4096 | 6.9B |
| pythia-12b | 36 | 5120 | 12B |

**Tool:** nnsight 0.7.0 (installed). Architecture-agnostic HF wrapper; preferred
over TransformerLens — not limited to curated model list, works with any Pythia
checkpoint and any future model family. Per-head attention access via proxy hooks.

**Prompts:** same family as exp 26 (Euler characteristic levels 3–6). Long enough to
measure autocorrelation (≥300 tokens). N=5 runs per model size per prompt level.

---

## Infrastructure

- **Small models (70M–1.4B):** local RTX 3060 (gaming PC, when available)
- **Large models (2.8B–12B):** cloud GPU (RunPod / Modal, ~$0.50/hr on A100)
  Estimated total cloud cost: 2–3 hours for full sweep ≈ $1–2
- **Budget ceiling:** $100 (covers extensive replication if needed)

---

## What to plot

1. **Slowest-head span (A and B) vs. layer depth** — primary plot. Linear scale and
   log scale. Look for cliff.
2. **Slowest-head span vs. log(params)** — tests log-depth theorem directly.
3. **Distribution of all head spans per model** — does the gap between slowest and
   second-slowest head grow with scale?
4. **Head identity consistency** — is the same head (by layer/position) always the
   slowest, or does it shift across model sizes?

---

## Guardrail

Same as exp 26: all metrics are internal timing and attention structure. No metric
may condition on whether the output was correct. The claim is about the machinery,
not the competence.

---

## Results

*Not yet run.*

---

## Pivot

*Append here when predictions fail.*
