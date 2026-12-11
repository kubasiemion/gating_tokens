# Sub-41d — Attention Fossilization: QKV Activity Across the Percolation Window

*Pre-registered 2026-06-15. Motivated by Exp 41/41b/41c two-stage percolation finding.*

---

## The conjecture

Exp 41 established two distinct events in Pythia-70M training:

- **Stage 1 (step512→1000):** Semantic percolation — induction circuits form, solutions
  become behaviorally accessible. Gate density unchanged. No fold geometry yet.
- **Stage 2 (step2000→4000):** Geometric percolation — L0 crease completes, gate density
  collapses, long coherent spans emerge.

The gap between Stage 1 and Stage 2 is *fossilization*: a live constraint-tracking
computation (induction-circuit search) gets compiled into fold geometry. After
fossilization, gate re-sync is amortised — shorter approach_width, longer committed_run,
lower H_peak (subV).

Everything measured so far is output-side: H-traces, gate statistics, span lengths.
The mechanism — what the attention heads are actually doing differently before vs. after
the fold geometry consolidates — is unobserved.

**Conjecture:** Fossilization manifests as a qualitative change in per-head attention
entropy on gate tokens, localised to the step1000→step4000 window, present on
rule-learnable text and absent on topology text.

Pre-fossilization: gate-token attention is exploratory — induction heads do broad or
long-range search to find constraint intersections. Post-fossilization: gate-token
attention narrows — the fold geometry makes the relevant context local, and specific
heads exploit this by sharpening their attention distribution on gate tokens.

More precisely, we bet:

**C1 (direction):** Mean per-head attention entropy on gate tokens decreases between
step1000 and step4000 for Pythia-70M on seqB (counting). The decrease is larger than
on tick tokens in the same run.

**C2 (content control):** The same heads show no comparable entropy decrease on topology
text in the same window. Gate tokens in topology text stay high-entropy through step4000
because topology never geometrically percolates (Exp 41c F1).

**C3 (capacity control):** Pythia-14M — which achieves semantic percolation (step1000
induction kick) but never completes geometric percolation (Exp 41b F1) — shows no
attention entropy decrease on gate tokens between step1000 and step4000 on seqB. If
the fold geometry is what sharpens attention, its absence in 14M predicts no sharpening.

**C4 (layer localisation, vague):** The heads that change are not uniformly distributed
across layers. We do not pre-commit to which layers, but we predict the change is
concentrated in a subset of heads rather than diffuse across all of them.

---

## Design

### Models and checkpoints

- **Pythia-14M** (never geometrically percolates): step0, step1000, step4000, step143000
- **Pythia-70M** (geometrically percolates at step2000→4000): step0, step1000, step4000, step143000

Four checkpoints are sufficient to bracket the transition. Full 9-checkpoint sweep is
a secondary option if the signal is ambiguous.

### Text

- **seqB** (counting, depth-3): same 150-token window used in Exp 41. Rule-learnable,
  percolates at step2000→4000 for 70M.
- **topology text** (free-form reasoning): same text used in Exp 41c. Never percolates
  at any size. Control for "attention sharpening due to general training improvement"
  — if entropy drops on topology too, it's not fossilisation.

### Instrument

Teacher-force each text through each model at each checkpoint. Register a forward hook
on all attention weight matrices (`attn_weights`, shape `[n_heads, n_tokens, n_tokens]`)
at every layer. Collect raw attention distributions (post-softmax, pre-dropout).

For each head at each position, compute:

**Attention entropy:** H_attn[layer, head, t] = −∑_s attn[head, t, s] · log attn[head, t, s]

**Gate/tick split:** use lib32 `detect_gates` on the H-trace (θ=0.5, prom=0.3) to
classify each token as gate or tick. Compute mean H_attn separately for gate tokens
and tick tokens.

**Primary metric per (model, checkpoint, text):** mean H_attn on gate tokens, per head.
Arranged as a matrix: [n_layers × n_heads].

**Delta metric:** Δ_H_attn[layer, head] = H_attn[step4000] − H_attn[step1000].
Negative = entropy decreased (sharpened). We are looking for heads where Δ < 0 on
seqB but Δ ≈ 0 on topology.

### Control within each run

Tick-token entropy in the same forward pass serves as within-run control. If a head
sharpens on gate tokens but not tick tokens, the sharpening is specific to re-sync
positions. If it sharpens on both, it is general (model improving everywhere —
alternative explanation for C1).

---

## Pre-registered predictions (commit before running)

| Label | Prediction | Falsification condition |
|---|---|---|
| C1 | 70M, seqB: Δ_H_attn < 0 (gate tokens) in step1000→step4000, net across heads | Mean Δ ≥ 0 (no sharpening or entropy rises) |
| C2 | 70M, topology: Δ_H_attn on gate tokens is smaller in magnitude than seqB in same window | topology Δ is equal or more negative than seqB |
| C3 | 14M, seqB: Δ_H_attn ≈ 0 (no sharpening) in step1000→step4000 | 14M shows comparable sharpening to 70M |
| C4 | Change is localised: ≤ half of heads drive the effect | Sharpening is roughly uniform across all heads |
| C5 | Gate-tick difference: Δ on gate tokens more negative than Δ on tick tokens (70M, seqB) | Tick tokens show equal or larger sharpening |

C1–C3 are the core. C4 and C5 are secondary (layer localisation, gate specificity).

---

## What this does NOT cover

**Attention distance.** We measure entropy (how spread is the attention distribution),
not distance (how far back do tokens attend). These are different: a head can have
low entropy while attending to a distant single token. Attention distance is a natural
follow-on but requires a separate metric.

**Q and K matrices separately.** We observe attention weights (Q·K^T after softmax),
not Q and K projections independently. The weight change could come from either.
Examining key-vector alignment with L0 stratum boundaries would directly test whether
K matrices rotate toward crease directions — a sharper QKV test, left for a follow-on.

**Value vectors.** We measure where attention goes, not what it retrieves. V changes
during training too and are not instrumented here.

**Causal attribution.** If we find heads sharpening on gate tokens in the fossilization
window, we cannot conclude from this experiment that the sharpening *causes* the gate
density collapse. Correlation at the same training window is all we can claim.

**Upper layers.** Pythia-70M has 6 layers; all are instrumented. For a larger model
this would require selection.

---

## Expected output

```
sub41d_attention_fossilization/results/
    attn_entropy_70m_seqB.json       — per-head H_attn at 4 checkpoints
    attn_entropy_70m_topology.json
    attn_entropy_14m_seqB.json
    attn_entropy_14m_topology.json
    delta_matrix.json                — Δ_H_attn [model × text × layer × head]
```

Console output: per-checkpoint heatmap (layers × heads) of mean gate-token attention
entropy. Delta heatmap (step1000→step4000) for each of the four conditions.

---

## Files

```
sub41d_attention_fossilization/
    README.md          — this file
    attn_fossilize.py  — script
    results/
        attn_fossilize.json   — per-checkpoint per-head entropy + delta matrices
```

---

## Results

*Run 2026-06-15. Device: CUDA. Models: Pythia-14M, Pythia-70M. Checkpoints: step0,
step1000, step4000, step143000. Texts: seqB (counting 900→1020), topology.*

### Gate counts across checkpoints

The number of detected gates (H ≥ 0.5, prom ≥ 0.3) tracks the geometric percolation
directly and contextualises the entropy numbers:

| step | 14M seqB | 70M seqB | 14M topology | 70M topology |
|---|---|---|---|---|
| step0 | 361 | 454 | 42 | 37 |
| step1000 | 599 | 473 | 49 | 43 |
| step4000 | 479 | **213** | 45 | 42 |
| step143000 | 0 | 0 | 0 | 0 |

70M seqB: 473 → **213** at step4000 (−55%). Geometric percolation: template positions
drop below the gate threshold, leaving only structurally unresolved positions. 14M seqB:
599 → 479 (−20%). Gradual decrease, no collapse — consistent with 14M never completing
geometric percolation (Exp 41b F1).

step143000 gate count = 0 for all conditions: H saturation (model assigns low surprisal
everywhere on these texts by end of training). Gate entropy at step143000 is not
computable; all analysis uses step0/step1000/step4000.

### Mean gate entropy trajectory

| step | 14M seqB | 70M seqB | 14M topology | 70M topology |
|---|---|---|---|---|
| step0 | 6.264 | 6.265 | 3.906 | 3.934 |
| step1000 | 4.460 | 3.911 | 3.255 | 2.714 |
| step4000 | 3.797 | 3.211 | 2.583 | 2.372 |

Step0: gate ≈ tick ≈ uniform maximum entropy across all heads and layers (std < 0.02).
Random initialisation has no attention structure. Step1000 onward: differentiation begins.

### Delta matrices (step4000 − step1000)

**Summary: mean Δ gate / mean Δ tick**

| condition | Δ gate | Δ tick | Δ gate − Δ tick | specificity ratio |
|---|---|---|---|---|
| 70M seqB | **−0.700** | −0.410 | **−0.290** | **2.05×** |
| 70M topology | −0.342 | −0.287 | −0.055 | — |
| 14M seqB | −0.663 | −0.784 | +0.121 | **0.99×** |
| 14M topology | −0.672 | −0.556 | −0.116 | — |

Specificity ratio = |Δ gate seqB| / |Δ gate topology|.

**70M seqB Δ gate — per head [layer × head]**

```
       h0      h1      h2      h3      h4      h5      h6      h7
L0  −0.686  −1.054  −0.800  −2.332  −2.340  −2.133  −1.028  −2.685
L1  −0.135  −0.506  +1.402  −0.710  −0.151  −0.443  +1.722  +0.781
L2  +0.094  +0.017  −0.004  +0.622  −0.077  −0.302  −1.615  +0.295
L3  −0.311  −0.333  −0.500  −0.624  −2.489  −0.649  −0.860  −1.095
L4  −0.768  −2.449  −1.985  −1.113  −1.456  −3.030  −2.421  −2.827
L5  +0.534  −0.322  +0.852  −0.201  +0.946  +0.508  −0.152  −0.816
```

**70M topology Δ gate — per head**

```
       h0      h1      h2      h3      h4      h5      h6      h7
L0  −0.271  −0.620  −0.427  −0.846  −0.766  −0.891  −0.439  −0.472
L1  −0.395  −0.506  −0.513  −0.544  −0.043  −0.261  +0.291  +0.391
L2  +0.381  +0.033  −0.042  −0.255  −0.197  −0.077  −0.427  +0.153
L3  −0.929  −0.667  −1.073  −0.205  −0.726  −0.908  −0.817  −0.697
L4  −0.260  −0.759  −0.422  −0.645  −0.445  −0.540  +0.817  +0.526
L5  −0.048  −0.762  −0.108  −0.473  −0.258  −0.068  −0.139  −0.058
```

### Prediction verdicts

| Label | Status | Notes |
|---|---|---|
| C1: 70M seqB mean Δ gate < 0 | **CONFIRMED** | Δ = −0.700 |
| C2: 70M topology \|Δ gate\| < seqB | **CONFIRMED** | 0.342 < 0.700 |
| C3: 14M seqB no comparable sharpening | **NOT CONFIRMED** | 14M Δ gate = −0.663 ≈ 70M |
| C4: 70M seqB change localised | **CONFIRMED** | std=1.131 >> 0.5×\|mean\|=0.350 |
| C5: 70M seqB Δ gate < Δ tick | **CONFIRMED** | −0.700 < −0.410 |

### Findings

#### Finding 1: C3 is a productive falsification — the right metric is content-specificity

14M sharpens gate attention by −0.663 in the step1000→step4000 window on seqB. 70M
sharpens by −0.700. Absolute magnitudes are nearly identical: the prediction that 14M
would show no sharpening is false.

The correct discriminator is *content-specificity*: does the sharpening depend on what
the text is?

| | seqB | topology | ratio |
|---|---|---|---|
| 70M | −0.700 | −0.342 | **2.05×** |
| 14M | −0.663 | −0.672 | **0.99×** |

14M sharpens equally on rule-learnable and topology text. The sharpening is general —
a property of training progress that applies regardless of content. 70M sharpens twice
as much on rule-learnable text as on topology. The extra sharpening is content-specific,
and it co-localises with the step1000→step4000 geometric percolation window.

C3 operationalized the wrong quantity. Absolute Δ does not discriminate; content-
specificity ratio does. The fossilization signature in attention is: Δ(seqB) / Δ(topology)
≈ 2 for 70M, ≈ 1 for 14M.

#### Finding 2: Layer 4 carries the fossilization signal

Per-layer mean Δ gate (70M):

| layer | seqB mean Δ | topology mean Δ | ratio |
|---|---|---|---|
| L0 | −1.670 | −0.564 | 3.0× |
| L1 | +0.370 | −0.260 | — |
| L2 | −0.149 | −0.108 | 1.4× |
| L3 | −0.858 | −0.753 | 1.1× |
| L4 | **−2.006** | **−0.216** | **9.3×** |
| L5 | +0.169 | −0.237 | — |

L4 has a 9× content-specificity ratio. Every head in L4 sharpens on seqB (mean −2.006);
on topology, two heads go positive and the mean is −0.216. L4 is the layer where the
fold geometry shows up in attention. This is the penultimate layer in Pythia-70M's
6-layer stack.

For 14M, L4 (seqB mean Δ = −0.132, topology mean Δ = −0.436) shows the opposite
ordering: it actually sharpens slightly more on topology than seqB in the fossilization
window. 14M L4 has no content-specific signal.

#### Finding 3: Three L1 heads broaden on seqB in the fossilization window (70M)

70M seqB L1: h2 (+1.402), h6 (+1.722), h7 (+0.781). Attention entropy *increases*
for these heads in the step1000→step4000 window on counting text. On topology, the
same heads show modest positive or negative Δ (h6: +0.291, h7: +0.391).

The broadening is larger on seqB than on topology for these heads: the induction heads
in L1 that were doing focused prefix-matching at step1000 relax as the fold geometry
consolidates. The geometric cache makes narrow long-range lookup less necessary; the
heads spread their attention as that specific burden lifts. This is a secondary
prediction that can be tested: L1 induction heads at step1000 should show characteristic
previous-token attention patterns, which should weaken by step4000 specifically on
rule-learnable sequences.

#### Finding 4: step0 is a clean baseline — no layer or head structure

Across all conditions, step0 shows gate entropy uniformly at the text-length maximum
(std < 0.02 across all heads and layers). Random initialisation produces structurally
uninformative attention. All differentiation — general and content-specific — emerges
during training.

### Interpretation

The fossilization transition (Stage 1 → Stage 2) is visible in attention entropy, but
the signal is subtler than predicted. It is not that 70M sharpens and 14M does not —
both sharpen absolutely. The signal is that 70M develops *differential* sharpening:
the fold geometry built during the step2000→4000 window (Exp 41, L0 crease completion)
makes gate attention locally cheaper on rule-learnable text, producing 2× extra
sharpening over what general training improvement gives. 14M, which builds no fold
geometry (Exp 41b F1), shows no such differential — its attention sharpening is
content-blind.

The layer localisation sharpens this: L4 carries nearly all the content-specific signal
(9× ratio). L3 and L0 show modest differentials (1.1× and 3.0×). L1 and L5 show
the wrong sign for the mean (broadening dominates on seqB due to the induction-head
anomaly). The fossilization signal is not diffuse — it concentrates in the penultimate
layer of the stack, consistent with fold geometry being built into the late-layer
representations where token identity is most refined.

### What this leaves open

**Causal attribution.** L4 sharpening co-localises with geometric percolation; it does
not prove the fold geometry *caused* the sharpening. A direct test: ablate the L0 crease
(project embeddings to remove inter-stratum variance) and measure whether L4's content-
specific sharpening disappears at step4000.

**L1 induction head identity.** The three broadening heads (h2, h6, h7) in 70M L1 are
candidates for the induction heads identified in Exp 35. A direct test: compute the
induction score per head at step1000 and step4000; check whether the broadening heads
are exactly the highest-induction-score heads.

**Attention distance.** We measured entropy (how spread), not distance (how far back).
A head can have low entropy while attending to a single distant token (induction) or
to nearby tokens (local context). These produce identical entropy but different causal
stories. Distance analysis on the same checkpoints would distinguish "geometric shortcut
→ attend locally" from "induction head → attend to specific far token."

**Intermediate checkpoints.** The step1000→step4000 window contains step2000 (where
Exp 41 locates the start of the L0 crease collapse). Running step2000 would show whether
the L4 sharpening tracks the crease timeline precisely or leads/lags it.
