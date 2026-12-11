# Experiment 30 — Feigenbaum hunt: attention-gain sweep on local model

*Registered 2026-06-04*

---

## Question

Does sweeping attention-score gain on a local transformer model produce a
period-doubling cascade in the gate-clustering period? If so, do the ratios of
consecutive bifurcation intervals converge to δ ≈ 4.669?

**Do not assume the map is g·x·(1-x).** The nonlinearity is the full
autoregressive closure: attention sharpness → committed token → token re-enters
context → reshapes next step's attention. Measure the route; don't model it.

---

## Background (from Opus review, 2026-06-04)

### Folding picture (2026-06-05)

Objects tracked during generation are intersections of constraint-automata
(red+guy+stripes=Waldo). Independent ε-automata trace different aspects on
different timescales; they must synchronize periodically. Attention performs
this synchronization by folding the embedding manifold to bring independent
automaton trajectories into contact at the required crossing point.

**α = fold aggressiveness.** Low α: gentle fold, clean single-pass crossing,
burst-of-1. High α: fold overshoots the intersection → trajectory loops, needs
another attempt → burst-of-N. The doubling cascade is successive fold-recursion
levels: fold-of-fold looks like the original fold scaled by 2 (hence the
self-similarity check is a renormalization signature, not a curiosity).

Failure modes under folding:
- DC collapse: fold so sharp the trajectory is pinned at the intersection,
  no ejection. Groove snaps to fixed point. Expected for counting prompt.
- Limit cycle: fold oscillating between two nearby intersections, neither
  clean. Expected for under-constrained prompts (cilantro).

**Robinson et al. (2410.08993) geometric grounding:** the stratified manifold
they measured is a snapshot of the trained fold geometry. Strata = fold regimes
baked in by training. Stratum boundaries = fold lines = gate positions. Negative
Ricci curvature within strata = mechanical consequence of multi-constraint tension
inside a folded region. Their measurement is the substrate; this experiment
measures the dynamics on it.

### Attention gain mechanics

Two distinct gains in the transformer attention mechanism:

**Attention temperature τ:** scales QK^T / (√d_k · τ) before softmax. Sharp τ
(τ<1) → peaked attention → head commits hard to top key. Flat τ (τ>1) → spread
attention → head enforces constraint weakly. This is the right control parameter:
local, per-head, does not inject sampling noise into the readout.

**Key distinction from output temperature:** output temperature controls sampling
stochasticity. Sweeping attention τ while decoding GREEDILY (output T=0) isolates
the gain effect from noise — the gate train is deterministic, the FFT is clean.

**Softmax normalization caveat:** softmax outputs sum to 1 regardless of score
scaling. This is a simplex projection, NOT logistic saturation. The (1-x)
restoring force in g·x·(1-x) doesn't come for free from softmax — it must emerge
from the actual nonlinearity of the autoregressive loop. Don't assume the map form;
measure the route.

**The feedback loop:** attention sharpness → committed token → re-enters context →
reshapes next step's attention. The relevant nonlinearity is this full loop, not
a single attention step.

**The key diagnostic (from Opus):** two failure modes at high gain:
- DC fixed point: carrier collapses to zero, single-token repetition, H≈0
- Limit cycle: carrier doubles, period-2 oscillation, repetition-loop pathology

These are distinguishable in the FFT. Which appears at low overshoot vs extreme
overshoot determines the failure mode structure and constrains the universality class.

**T↑ and α↑ probe opposite sides of the threshold.**

Temperature raising (exp 13, exp 03) adds sampling noise → basin escape → moves the
system toward the under-trained-like regime. Attention-gain raising (this experiment)
sharpens commitment → over-sharpening → fixed-point or limit-cycle failure. They
approach the critical point from opposite directions. If Feigenbaum universality
holds, both sweeps should show a cascade with the **same δ**. Finding δ ≈ 4.669 in
both T-space and α-space, from opposite sides, is a universality test that no
architecture-specific explanation can easily mimic.

---

## Model and infrastructure

**Primary model:** Pythia-1B (EleutherAI/pythia-1b)
- 16 layers, 2048 d_model, 8 heads/layer
- Loaded via HuggingFace `transformers`; inspected via `nnsight`
- Runs on RTX 3060 (12GB VRAM, ~3GB for model in float16)
- Full logprob access via nnsight proxy hooks

**Secondary (if time permits):** Pythia-2.8B (32 layers) — provides a second
architecture point for the universality test.

**Tool:** nnsight 0.7.0 (installed). Architecture-agnostic HF wrapper.
Preferred over TransformerLens: not limited to curated model list, same
granularity, works with any Pythia checkpoint out of the box.

---

## Control parameter

**Global attention temperature α** (Phase 1):
```python
def attn_gain_hook(attn_scores, hook, alpha):
    return attn_scores * alpha  # scale before softmax

# equivalent to τ = 1/alpha
```

Apply to ALL layers simultaneously. Sweep α ∈ [0.1, 8.0], ~60 steps log-spaced.
Decode GREEDILY (temperature=0 on output sampling).

**Per-layer gain** (Phase 2, after Phase 1 establishes the route):
Sweep α independently per layer. Prediction: deeper layers bifurcate at lower α
(semantic layers closer to critical commitment than early syntactic layers).

---

## Prompts

Same family as exp 28 + exp 26. Need long enough output for stable FFT:

| key | prompt | expected regime at α=1 |
|---|---|---|
| irrational | "Prove √2 is irrational." | wired_tight, clean carrier |
| cilantro | "Why do some people taste cilantro as soapy?" | mixed, exploratory |
| counting | Exp 13 counting groove prompt | pure groove at low α, breaks at high α |

N=3 runs per (α, prompt). max_tokens=400. Greedily decoded.

---

## Measurement protocol

For each (α, prompt, run):

1. Generate greedily with attention gain hook active
2. Extract per-token top-5 logprobs (via `output_scores=True` or hook)
3. Compute H_raw, Otsu gate spike train g_θ[t]
4. FFT of g_θ (unsmoothed):
   - f_dom: dominant frequency in [0.01, 0.08] cycles/token
   - T_dom = 1/f_dom: dominant gate-clustering period
   - S_carrier: band power in [0.015, 0.055]
   - S_sub: subharmonic power in [0.005, 0.015] (period-doubling signature)
   - S_dc: power below 0.01 (fixed-point signature)
5. Also compute: mean_H, committed_fraction (gh classifier)
6. **Self-similarity check:** for each (α, prompt), compute the mean H(τ) profile
   centered on gate events (τ = t − t_gate, window ±40t). At α_1 (period-1) and
   α_2 (period-2), compare profiles. Pre-registered prediction: the period-2 profile
   is the period-1 profile stretched by 2× in time. This is a renormalization
   signature, qualitatively stronger than the doubled period alone. Requires ≥50
   gate events per condition; skip if gate_frac too low.

Aggregate over N=3 runs per (α, prompt): median T_dom, median S ratios.

**Gate_frac reliability threshold (load-bearing):** Schuster T_dom estimates are
statistically unreliable when gate_frac < 0.05 (N_gates ≲ 20 per run). This is the
burst-of-1 degenerate limit: with ~10 isolated events, P(ω) variance dominates and
any T_dom reading is a noise draw, not a measurement. Concretely, at T=0.7 in exp 13
(deep groove, gate_frac=0.016), the Schuster returned T_dom=39.5t from ~10 events —
indistinguishable from a noise floor.

**Operational rule:** only commit to a T_dom or ratio_sub measurement when gate_frac
≥ 0.05 for that (α, prompt, run). Below this threshold, record gate_frac and mark
the spectral measurement as unreliable. Do NOT interpret a T_dom reading from a
deep-groove state as a carrier measurement — use H_s loop counting instead for
intact-groove conditions. The bifurcation region (where the cascade is measurable)
should have intermediate gate_frac (0.05–0.80); this is where Schuster is valid and
where the sweep should spend its resolution.

---

## Analysis

### Primary observable: mean burst size vs α

**Theoretical grounding (2026-06-04):** a gate burst is not a measurement artifact.
It is the number of loops the trajectory makes near a saddle before being ejected.
Burst-of-1 = clean single passage (synchronization accomplished). Burst-of-N =
N heteroclinic loops — the trajectory re-enters the saddle neighborhood N times
before committing. This happens in adversarial conditions: competing attractors,
unresolvable constraints, near-bifurcation stickiness.

Burst size is the correct primary observable because:
1. It is directly mechanistically grounded (loops, not spectral estimate)
2. It is supra-Poisson validated (exp 29 Poisson null, Part 2, p<0.05)
3. Schuster T_dom of the raw gate spike train is NOT distinguishable from Poisson
   (exp 29 Poisson null, Part 1 — all p > 0.05). T_dom is not a valid instrument.

**Exp 13 temperature data already shows the shape:**
T=0.3–0.9: mean_burst_sz ≈ 1.8–2.5 (committed, clean exits)
T=1.1: mean_burst_sz ≈ 3.7 (groove weakening, saddles stickier)
T=1.3: mean_burst_sz ≈ 4.5 (transition, ~4 loops per exit)
T=1.5: mean_burst_sz ≈ 4.9
T=1.7: mean_burst_sz ≈ 90 (collapse — trajectory never exits)

**Caveat: burst size doubling is necessary but not sufficient for Feigenbaum.**

A gate token signals an attempted crossing. If the fold misses and retries within
W_BURST=10 tokens, the retry is absorbed into the same burst — burst size rises but
the inter-burst interval and T_dom are unaffected. No subharmonic appears in the FFT.
This is "harder folding": more attempts per crossing, cycle clock unchanged.

True period doubling requires the orbit to visit two distinct saddle neighborhoods
alternately before returning. The crossing cycle takes twice as long; IBI and T_dom
double; a subharmonic peak appears at 2×T_dom in the Schuster periodogram.

Burst size doubling alone cannot distinguish these two cases. Sufficiency requires:

1. **Self-similarity check passes** (pre-registered): period-2 H(τ) profile is the
   period-1 profile stretched 2× in time, not merely noisier within the same window.
   Retry inflation produces no time-stretching. True period doubling does.
2. **S_sub rises** as burst size doubles: a subharmonic peak at 2×T_dom appears in
   the Schuster periodogram. Retry inflation leaves S_sub flat.

If burst size doubles but self-similarity fails and S_sub stays flat: "harder folding,"
not Feigenbaum. Report this outcome flatly — it constrains the universality class even
if it doesn't confirm it.

**Bifurcation search protocol:**
- Baseline burst size at α=1 (committed groove): mean_burst_sz_0
- α_1: first α where mean_burst_sz ≥ 2 × mean_burst_sz_0
- α_2: first α where mean_burst_sz ≥ 4 × mean_burst_sz_0
- α_3: first α where mean_burst_sz ≥ 8 × mean_burst_sz_0 (or DC collapse)
- δ = (α_2 − α_1) / (α_3 − α_2)

W_BURST = 10t (same as Poisson null validation).

### Secondary plots

- S_sub / S_carrier vs α (Schuster, for reference only — not primary)
- S_dc vs α: rising DC = fixed-point collapse confirmation
- committed_fraction vs α: regime map
- mean_H vs α: entropy landscape
- burst size distribution histograms at α_0, α_1, α_2: visual confirmation of doubling

### Failure mode diagnosis

At highest α: burst size diverges (DC collapse — trajectory stuck at saddle,
every token a gate) OR burst size plateaus without doubling (saddle stiffness
increases monotonically, no discrete bifurcation). The second case demotes the
Feigenbaum conjecture: stiffness without doubling = wrong universality class.

### Failure mode diagnosis

At highest α tested: FFT shape classifies the failure mode:
- Carrier peak gone, DC elevated → fixed-point collapse (overtraining-as-collapse)
- Carrier period doubled, S_sub elevated → limit cycle (overtraining-as-oscillation)
- Both → mixed failure (model-dependent)

### Universality test

If bifurcation points α_1, α_2, α_3 are locatable:
- Compute δ = (α_2 - α_1) / (α_3 - α_2)
- Compare to 4.669
- Repeat on Pythia-2.8B: same δ, different α_n?

---

## Pre-registered predictions

**Committing before running:**

1. A period-doubling-like transition will be visible in T_dom vs α — the dominant
   period will increase (or carrier will weaken) at some critical α_c.

2. The counting groove prompt will show the sharpest transition (largest jump in
   T_dom or S ratio), because it has the tightest, most fragile committed channel.

3. At high α: the counting prompt will show DC collapse (fixed-point failure),
   not limit cycle. The groove snaps to a fixed-point repetition. Cilantro, being
   less committed, may show limit-cycle behavior at the same gain.

4. Per-layer sweep: layer 12+ bifurcates at lower α than layers 0-4. Semantic
   commitment lives in deeper layers.

5. Feigenbaum constant: the ratio will be in the right ballpark (2–7) but we will
   NOT get a clean δ ≈ 4.669 from a global gain sweep. The universality constant
   requires per-head isolation (the head with the right unimodal map); global gain
   is the wrong granularity. This experiment establishes the route; the constant
   waits for per-head sweeps.

6. **Three doublings required.** One doubling is noise. Two are suggestive. Three
   doublings with approximately geometric convergence of bifurcation locations
   (intervals shrinking by ~1/4.669 each time) is where the Feigenbaum claim
   becomes non-trivial. Design the α sweep range and resolution to catch at least
   three bifurcation points before DC collapse. If only two are visible, report
   the ratio but do not claim δ. If the cascade runs straight to DC collapse after
   one doubling, that constrains the universality class (not Feigenbaum — more like
   a direct saddle-node).

---

## Infrastructure notes

```python
from nnsight import LanguageModel
import torch

model = LanguageModel("EleutherAI/pythia-1b", device_map="cuda",
                      torch_dtype=torch.float16)

def generate_with_gain(model, prompt, alpha, max_tokens=400):
    """Greedy decode with attention score scaling via nnsight."""
    input_ids = model.tokenizer(prompt, return_tensors="pt").input_ids.cuda()
    generated = input_ids.clone()
    all_logprobs = []

    for _ in range(max_tokens):
        with model.trace(generated):
            # scale attention scores in every layer before softmax
            for layer in model.model.layers:
                layer.self_attn.attn_weights[:] *= alpha
            logits = model.lm_head.output.save()

        next_logits = logits.value[0, -1]          # greedy
        lp = torch.log_softmax(next_logits, dim=-1)
        top_lps, top_ids = lp.topk(5)
        all_logprobs.append(top_lps.cpu().tolist())

        next_tok = next_logits.argmax().unsqueeze(0).unsqueeze(0)
        generated = torch.cat([generated, next_tok], dim=1)
        if next_tok.item() == model.tokenizer.eos_token_id:
            break

    return generated[0, input_ids.shape[1]:], all_logprobs

# global sweep
for alpha in np.logspace(-1, 0.9, 60):   # 0.1 to ~8.0
    tokens, logprobs = generate_with_gain(model, prompt, alpha, max_tokens=400)
    burst_sizes = compute_burst_sizes(logprobs)   # primary observable
```

**Output:** `results.jsonl` per run, `raw/` for full logprob arrays.

**Estimated cost:** ~3 hours GPU time for full sweep on RTX 3060.
Pythia-1B at ~60 tok/s, 400 tokens × 60 α values × 3 prompts × 3 runs = ~2.2M
token generations. CPU time negligible. VRAM: ~3GB model + ~1GB activations.

**When:** gaming PC available. Code ready to run immediately on `python run.py`.

---

## Phase 2 — Pythia checkpoint sweep (training-time control parameter)

*Do not skip this. The primary question is percolation. The δ estimate is secondary.*

Pythia models come with dense training checkpoints (EleutherAI released ~150
checkpoints per model, from step 0 to step 143k). Training step is therefore a
natural third control parameter — no new training required.

**The primary question:** does training stop at the percolation threshold of the
fold structure? Below s_c: fold structure is fragmented, constraint-automata cannot
synchronize reliably, no stable carrier, generation incoherent. At s_c: fold
structure spans (globally connected), carrier appears as a step function. The claim
is that the training optimum for a finite-capacity model on Language-as-Shift lands
at s_c — not below (incoherent) and not above (over-committed, brittle). The
percolation threshold IS the fixed point of cross-entropy minimization on a
constraint-rich corpus with finite capacity.

The step-function in T_dom vs log(training_step) is the percolation transition
itself, not a smooth crossover. Sharp = critical. Gradual = softens the claim to
"approaches threshold" rather than "stops at it."

**Secondary question:** at which step does period-2 first appear? (Third δ estimate.)

**Protocol:**
1. Load Pythia-1B checkpoints at steps: 0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
   1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000.
2. For each checkpoint, generate greedily on the same prompts as Phase 1.
3. Compute gate spike train, Schuster periodogram, T_dom.
4. Find: step_1 = first checkpoint with stable period-1 carrier (~33t).
         step_2 = first checkpoint where period-2 signature appears (T_dom ~66t or
                  ratio_sub > 1).
         step_3 = first checkpoint with further doubling or DC collapse.
5. δ_train = (step_2 − step_1) / (step_3 − step_2).

**Pre-registered prediction:** the transition from no-carrier (undertrained) to
period-1 (trained) is sharp (step function in T_dom vs log(training_step)).
The period-2 onset follows at a much later step (the model has been in period-1
for a long time before doubling). This asymmetry is expected: reaching percolation
threshold takes most of the training; period-doubling is a post-threshold phenomenon.

**Cost:** negligible — pure analysis on existing public model weights. No GPU needed
beyond what Phase 1 requires.

---

## Connection to Exp 27

*Do not lose this.*

Exp 27 has three signals measuring the "slowest head":
- **Signal A** (attention span) — inference-time: where the head looks
- **Signal B** (autocorrelation period) — inference-time: when the head fires
- **Signal C** (training weight velocity) — training-time: how slowly head weights
  change per checkpoint step

The exp 27 **cross-correlation test** (do A, B, C agree on which head is slowest?)
is the operational version of GPT's question: are training-time and inference-time
bifurcations the same object? If the slowest-to-train head (C) = the longest-range
inference head (A+B) → they are. If they disagree → training dynamics and inference
dynamics are decoupled.

**For the Feigenbaum cascade:** three independent δ estimates are available:
1. Temperature sweep (exp 13, exp 03) — inference-time, T as control parameter
2. Attention-gain sweep (this experiment, Phase 1) — inference-time, α as control
   parameter; probes the OPPOSITE side of the threshold from temperature
3. Pythia checkpoint sweep (Phase 2 above) — training-time, step as control parameter

If all three yield δ ≈ 4.669, that is universality crossing the training/inference
boundary and across two opposite inference-time directions. No architecture-specific
or tokenizer explanation survives that.

Exp 27 Signal C infrastructure (per-head checkpoint weight velocities) produces the
data needed for the Phase 2 estimate as a byproduct. The two experiments should share
the checkpoint loading loop.

---

## Results

*Not yet run — requires local GPU.*

---

## Pivot

### Percolation as the core stake (2026-06-05)

The Feigenbaum story is what happens when you push the model away from the
critical point. The percolation story is why it is there in the first place.

Training performs a sweep in percolation space and stops at the threshold. This
is the organizing principle behind the entire experimental series:

- The carrier ~3.0 loops/100t is the critical frequency of a system at
  percolation — not arbitrary, not a statistical accident, but the natural cycle
  length of a fold structure that just barely spans.
- Temperature sensitivity is the signature of criticality — small perturbations
  cause large excursions because the system sits at the threshold.
- α-sweep (this experiment) overshoots the threshold from above.
  T-sweep (exp 13, exp 03) undershoots it from below by adding noise that breaks
  coherence. Both probe opposite sides of the same critical point.
- Flash vs GPT-4o occupying different attractor basins = two models at different
  points on the percolation curve, or one not fully reaching the threshold.

Phase 2 is the direct measurement of the percolation event in training time.
The δ_train estimate is a byproduct. The step-function is the finding.

If the transition is sharp: training stops at the percolation threshold. The
LLM works because it is critical. The Fischer cover of Language-as-Shift becomes
traversable exactly at s_c, and that is where the training objective lands.
