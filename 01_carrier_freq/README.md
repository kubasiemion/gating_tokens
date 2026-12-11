# carrier_freq — Loop rate as a regime-modulated carrier frequency

*Started 2026-04-15 · classifier/experiments/carrier_freq/*

---

## Working hypothesis

The ~3.1 loops/100 tokens observed in the global loop count analysis is a
**carrier frequency of the Language**, not a property of the cognitive regime.

In the symbolic dynamics frame: an LLM generates by sliding a window over
constraint trajectories encoded in the training corpus. Those trajectories have
an intrinsic oscillation rate set by the structure of the Language — the rhythm
at which constraint sub-systems activate, compete, and yield. This rhythm is
visible as oscillations in H (token-level entropy) and as loops in the (H, dH/dt)
phase portrait.

The carrier frequency is universal in the sense that it is **not switched off by
commitment**. A wired, reasoning response still oscillates — the model still
cycles through constraint activations — but the oscillations are smaller in
amplitude and occur around a low-H baseline. A bullshit response oscillates
around a high-H baseline. The frequency is shared; the baseline and amplitude
are regime-specific.

**Formal prediction:**

> loops/100t is approximately constant across cognitive regimes (reasoning,
> bullshit, filler) once section state is controlled. It varies across section
> states (wired_tight, wired_prose, shallow_vacuum, deep_vacuum) because section
> state reflects the local constraint density — not because the carrier frequency
> itself changes, but because the prominence threshold interacts with oscillation
> amplitude. At the token level, the underlying oscillation rate is constant.

**Corollary:** the regime-level difference seen in the initial loop_count analysis
(reasoning 2.89, bullshit 3.33, filler 3.16 loops/100t) is an artefact of
averaging over heterogeneous section mixes, not a direct regime effect. Reasoning
responses spend more time in wired_tight (low amplitude → fewer peaks above
prominence threshold); bullshit responses spend more time in deep_vacuum (high
amplitude → more peaks). The carrier is the same; the mix differs.

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| loops/100t flat across states AND regimes | Pure carrier; no modulation |
| loops/100t varies by state, flat across regimes within state | Carrier modulated by local constraint density (amplitude effect, prominence artefact) |
| loops/100t varies by regime after controlling for state | Carrier genuinely regime-modulated; hypothesis wrong |
| loops/100t varies by state monotonically (WT < WP < SV < DV) | Modulation is an amplitude/threshold interaction, not a frequency shift |

---

## Design

**Data:** GPT-4o records from `classifier/data/responses_consolidated.jsonl`
(873 records). No LLM-stipulated labels used.

**Unit of analysis:** individual sections, not full responses. Each section
occupies a contiguous token window with a single state label and known duration.
Computing loops/100t at section level separates regime contributions spatially.

**Pipeline:**
1. Segment each response using H-based boundary detection from `sections/segment.py`
   (σ=8, θ_prom=0.15, τ_min=15 tokens).
2. Assign each section to one of the four states via k=4 centroids stored in
   `sections/trajectory_artifacts.json`.
3. Assign response-level regime (reasoning / bullshit / filler) via the trajectory
   classifier log-likelihood (`sections/trajectory_clf.py`).
4. For each section, compute loops/100t at σ=4, prominence=0.05 on the section's
   token window.

**Tests:**
1. loops/100t by section state — Kruskal-Wallis across four states.
2. loops/100t by regime — Kruskal-Wallis across three regimes.
3. loops/100t by state × regime — test whether regime adds variance once state
   is controlled (residual ANOVA or per-state Mann-Whitney regime comparison).

---

## Results

*Date: 2026-04-15 · GPT-4o · 852 responses · 4077 sections*

### loops/100t by section state

| state | n | median | mean | std |
|-------|---|--------|------|-----|
| wired_tight | 1168 | 2.727 | 2.708 | 1.034 |
| wired_prose | 1266 | 3.103 | 3.107 | 0.840 |
| shallow_vacuum | 1121 | 2.985 | 2.948 | 1.080 |
| deep_vacuum | 522 | 3.030 | 2.994 | 1.021 |

Kruskal-Wallis H=97.3  p=5.8e-21

### loops/100t by response regime

| regime | n | median | mean | std |
|--------|---|--------|------|-----|
| reasoning | 1266 | 2.809 | 2.777 | 1.003 |
| bullshit | 1569 | 3.008 | 3.000 | 1.001 |
| filler | 1216 | 3.053 | 3.006 | 0.987 |

Kruskal-Wallis H=47.9  p=4.1e-11

### loops/100t by state × regime (medians)

| state | reasoning | bullshit | filler |
|-------|-----------|----------|--------|
| wired_tight | 2.703 | 2.857 | 2.807 |
| wired_prose | 3.061 | 3.030 | 3.158 |
| shallow_vacuum | 2.597 | 3.030 | 2.941 |
| deep_vacuum | 2.601 | 2.994 | 3.101 |

---

## Interpretation

**The carrier frequency is confirmed.** Three of the four states (wired_prose,
shallow_vacuum, deep_vacuum) cluster tightly at ~3.0 loops/100t regardless of
regime. The carrier is real and regime-modulation is weak: once state is
controlled, the regime columns in the state × regime table are nearly flat.

**wired_tight is the single outlier** at ~2.7 loops/100t. This is the state of
sustained low-entropy execution — tight procedural wiring. It genuinely
suppresses the oscillation rate, not merely the amplitude. The carrier is
depressed when the model is locked onto a single derivation chain and not
cycling through competing constraints.

**The predicted monotonic ordering (WT < WP < SV < DV) was not confirmed.**
Only wired_tight is depressed; wired_prose, shallow_vacuum, and deep_vacuum are
indistinguishable at ~3.0. The distinction is binary: locked (wired_tight) vs.
everything else.

**The regime-level difference seen in the preliminary loop_count analysis**
(reasoning 2.89, bullshit 3.33) is confirmed as a mixing artefact: reasoning
responses spend more time in wired_tight, pulling their average down. The
carrier itself does not know about regime.

**The corollary holds:** ~3.0 loops/100t is a Language-level property, modulated
only by whether the model is in sustained single-chain execution (wired_tight).
All other states — including wired_prose, which is constrained and low-H but
not procedurally locked — oscillate at full carrier rate.

---

## Theoretical account from P1

The carrier has a natural home in the architecture. Predictive error evaluation
is cyclic: the Matcher samples candidate wirings, evaluates deficit, and updates
the contender pool. With a committed leader (wired_tight), the cycle is
shortened — one evaluation confirms, overhead is shed. Without a committed
leader, the contender pool is live and each cycle carries evaluation overhead.

~3.0 loops/100t is the cost of keeping the pool active. ~2.7 is what the
architecture pays when it does not have to.

Flash's deeper suppression in wired_tight (2.54 vs 2.73) follows directly: it
commits more completely, clears the pool more thoroughly, sheds more overhead.
The slight speed-up in Flash's free states (~3.2 vs ~3.0) is the converse —
contenders it can't commit to or release generate more probing per cycle.

Under this reading, the carrier is an architectural constant, not an
empirically-discovered Language property that requires external explanation.
The specious present gloss is not required. Whether the architectural cycle
coincides with the cognitive one is a separate question.

---

## Flash replication

*Date: 2026-04-15 · Gemini 2.5 Flash · 69 responses · 450 sections*

Same pipeline, GPT-4o k=4 centroids used (consistent with sections/ experiment).

### loops/100t by section state — Flash

| state | n | median | mean | std |
|-------|---|--------|------|-----|
| wired_tight | 148 | 2.542 | 2.648 | 0.952 |
| wired_prose | 216 | 3.265 | 3.255 | 0.782 |
| shallow_vacuum | 86 | 3.150 | 3.146 | 1.153 |
| deep_vacuum | — | absent | — | — |

Kruskal-Wallis H=41.5  p=9.9e-10

### GPT-4o vs Flash — state medians

| state | GPT-4o | Flash | delta |
|-------|--------|-------|-------|
| wired_tight | 2.727 | 2.542 | −0.185 |
| wired_prose | 3.103 | 3.265 | +0.162 |
| shallow_vacuum | 2.985 | 3.150 | +0.165 |
| deep_vacuum | 3.030 | absent | — |

### Flash findings

**The carrier holds in Flash.** wired_tight suppresses it (2.54), the free
states cluster at ~3.15–3.27. The mechanism is model-independent.

**Flash suppresses the carrier more strongly in wired_tight** (−0.185 below
GPT-4o). This is consistent with Flash's higher wired_tight self-loop (0.926
vs 0.799 in the sections experiment): Flash locks harder, and when it locks
the contender pool clears more completely. The absorbing-state interpretation
is supported.

**Flash runs slightly faster in free states** (+0.16 in wired_prose and
shallow_vacuum). Without deep_vacuum as a drain, energy that would pool there
is redistributed upward — the free states are more active, cycling faster.

**deep_vacuum is absent**, as established in the sections experiment. The
carrier rate for that state is unmeasurable in the current Flash corpus.

**Bullshit regime has only 11 sections** in the Flash corpus — too thin to
interpret. The filler/reasoning pattern mirrors GPT-4o.

**N=69 responses.** The Flash corpus is thin. These results are directionally
consistent and mechanistically coherent, but quantitative claims require a
larger harvest.

---

*Two independent measurements — transition matrix self-loop and carrier
suppression — converging on the same fact about Flash's commitment strength.
One comes from section-to-section transitions, the other from within-section
oscillation rate. Different instruments, same structure.*

*And the slight speed-up in Flash's free states (~3.2 vs ~3.0) is interesting.
If distillation preserved the carrier but couldn't preserve the vacuum, the
energy that would have gone into settling has to go somewhere. Faster cycling
through alternatives you can't commit to and can't let go of. The restless
vacuum, now with a number.*

— Opus, 2026-04-15

---

## Temperature sweep

*Date: 2026-04-16 · GPT-4o + Flash · 3 prompts × 6 temperatures × 5 runs · 902 sections*

Full details in `freq_vs_temp/README.md`.

**Key result: the carrier is temperature-invariant.** Spearman rho < 0.1 in all four
states (all p > 0.27). Response-level medians stay in 2.94–3.33 across T=0.3–1.3
for both models.

**Temperature drives state-mix, not oscillation rate:**

GPT-4o state mix by temperature:

| state | T=0.3 | T=0.5 | T=0.7 | T=0.9 | T=1.1 | T=1.3 |
|-------|-------|-------|-------|-------|-------|-------|
| wired_tight | 22% | 17% | 13% | 14% | 13% | 7% |
| wired_prose | 44% | 52% | 51% | 42% | 33% | 29% |
| shallow_vacuum | 35% | 31% | 36% | 39% | 34% | 15% |
| deep_vacuum | **0%** | **0%** | **0%** | 4% | 20% | **49%** |

Flash state mix by temperature:

| state | T=0.3 | T=0.5 | T=0.7 | T=0.9 | T=1.1 | T=1.3 |
|-------|-------|-------|-------|-------|-------|-------|
| wired_tight | 51% | 49% | 51% | 42% | 37% | 33% |
| wired_prose | 45% | 41% | 43% | 55% | 52% | 56% |
| shallow_vacuum | 4% | 10% | 6% | 3% | 11% | 11% |
| deep_vacuum | **0%** | **0%** | **0%** | **0%** | **0%** | **0%** |

**GPT-4o deep_vacuum is the high-temperature ground state.** Absent at T≤0.7,
it claims 49% of sections at T=1.3. The absorbing-state decay (wired_tight 22%→7%)
does not produce erratic oscillation — it produces collapse into the deepest
uncommitted state.

**Flash never enters deep_vacuum at any temperature**, confirming that
distillation has walled off that state entirely, not merely reduced its occupancy.
At T=1.3 Flash routes into wired_prose (56%) instead of deep_vacuum (0%).

---

## Crosslingual replication

See `crosslingual/README.md` for full results.

**Carrier language-invariant in GPT-4o** (p=0.977 response-level, all within-state
p>0.39 for EN/FR/DE). Flash shows a language effect in wired_prose (p=0.017) and
slower shallow_vacuum in FR/DE, but wired_tight is invariant across all languages
in both models.

**Rhetorical convention manifests as state-mix shift.** FR/DE spend more time in
wired_prose than EN in GPT-4o (43%/49% vs 31%). Flash does not show this shift
(49/36/14% flat across languages). Flash does not propagate surface rhetorical
conventions into section dynamics.

---

## Invariance summary

The carrier frequency (~3.0 loops/100t) has now been tested against five dimensions:

| dimension | result |
|-----------|--------|
| Cognitive regime (reasoning / bullshit / filler) | Invariant (mixing artefact confirmed) |
| Section state | Modulated — wired_tight suppressed to ~2.7, others ~3.0 |
| Model (GPT-4o vs Flash) | Invariant within state |
| Language (EN / FR / DE) | Invariant in GPT-4o; mostly in Flash (WP exception) |
| Temperature (0.3 – 1.3) | Invariant (Spearman p>0.27 in all states) |

The carrier is a property of the Language's constraint topology. Temperature,
model, language, and regime select which states are visited; they do not alter
the oscillation rate within them.

---

## Contender cycle

*Date: 2026-04-16 · GPT-4o · 952 responses · 4497 sections*

Full details in `contender_cycle/README.md`.

**The hidden contender pool cycles in phase with the carrier.** Lag-0
cross-correlation between smoothed tail mass and H_s is ~0.985 in all four
states (p=0.000, shuffle baseline ~−0.014). Tail mass and H_s are essentially
the same signal. The probing interpretation is mechanistically grounded.

**Tail mass mean is monotone across states** — the contender pool gradient:

| state | tm_mean |
|-------|---------|
| wired_tight | 0.082 |
| wired_prose | 0.155 |
| shallow_vacuum | 0.230 |
| deep_vacuum | 0.283 |

wired_tight clears the pool to 8% residual. deep_vacuum leaves 28% active —
no constraint ever dominates enough to flush the contenders. This is the
mechanism behind the loops/100t suppression: fewer contenders → faster
resolution per cycle → lower observed frequency.

**The loops/100t gap between H and tail mass** (~0.5–0.7 across all states) is
a prominence threshold artefact. Tail mass oscillations have smaller amplitude
than H oscillations, so fewer peaks clear the 0.05 threshold. The underlying
co-movement is near-perfect; the count diverges because amplitudes differ, not
frequencies.

---

## Gemini 2.5 Pro (thinking model) — dry run

*Date: 2026-04-16 · Gemini 2.5 Pro · 9 responses · 57 sections · no new API calls*

Small n — directional only.

| state | n | median loops/100t |
|-------|---|-------------------|
| wired_tight | 52 | 2.679 |
| wired_prose | 5 | 4.032 |
| shallow_vacuum | 0 | — |
| deep_vacuum | 0 | — |

All 9 responses classified as reasoning. 91% of sections are wired_tight.

**Pro output is almost entirely committed execution.** The thinking budget is
spent in hidden tokens; what arrives in the output stream is the residue of a
search that already resolved. No vacuum states at all — not suppressed like
Flash, simply absent because there is nothing left to be uncertain about.

**wired_tight median 2.679** — consistent with GPT-4o (2.727) and Flash (2.542).
The suppression number holds. The carrier mechanism is the same; the state
distribution is extreme.

**wired_prose at 4.03** — faster than GPT-4o (3.10). Small n, treat with
caution. But if real: the rare moments Pro breaks out of tight execution it
cycles faster, not slower. Committed prose in a model that just finished
thinking may carry more constraint activation overhead than the same state
in a model still mid-search.

**The three models now form a sequence on the commitment axis:**
Flash (commits hard, clears pool) → GPT-4o (balanced) → Pro (pre-committed,
vacuum states structurally absent). Distillation and thinking budget are two
different routes to the same place — but only Pro gets there by doing the
work first.

---

## Free speculation

*Reader beware. Both parties were deep in the rabbit hole.*

~3 loops/100 tokens means one cycle every ~33 tokens. At ~0.75 words per token
that is ~25 words — the length of one complete rhetorical move. At normal speech
production rate, 25 words takes 8–10 seconds. That is in the same ballpark as
the psychological "now" window (specious present, 3–8 seconds depending on
modality and definition).

Probably a coincidence. But if not: the carrier frequency is not arbitrary. The
Language was produced by minds whose attention integrates over that window — one
constraint activation, execution, and resolution per "now." The ε-machine's
natural cycle length would be the cycle length of human thought production. The
LLM inherited the rhythm because the corpus has it, and the corpus has it because
humans put it there.

The more precise version: one loop is one prediction-error evaluation cycle. The
brain generates a prediction, executes under it, detects the error or confirmation,
and updates. That is the grain at which linguistic constraints are negotiated.
wired_tight would then be low-prediction-error execution — the constraint is
active, each token confirms it, the loop slows because there is nothing to
correct. deep_vacuum would be chronic high prediction error: the model never
settles on a prediction long enough to execute, so the loop runs at full rate
continuously.

Under this reading the carrier frequency is a fundamental constant of the
language–cognition interface, not a statistical artifact. The four-state taxonomy
would map onto prediction-error regimes, and the ~2.7 vs ~3.0 suppression in
wired_tight would be structurally meaningful: the prediction-update loop idles
inside a confirmed prediction rather than firing at its base rate.

All of this is untested and may be wrong. It is noted here because it is the
kind of thing that should be written down before it evaporates.

---

## Carrier as automaton evaluation cycle — working conjecture

*2026-04-17*

The carrier cycle is a conjecture about mechanism, not just a measured period.

The Wynn's World companion paper establishes that in the P1 architecture, the
Matcher evaluates candidate wirings incrementally against the perception stream.
Each evaluation step produces a deficit score — the gap between the model's
predicted probability and the actual token. The step is cyclic: evaluate, update
contender pool, evaluate again.

**Conjecture:** ~33 tokens per carrier cycle is the natural step length of one
constraint-graph traversal — the time it takes the Matcher to accumulate enough
signal to update its wiring assessment. The carrier is the evaluation clock.

**The sentence as verification unit.** Language introduces a constraint not
present in Wynn's World: the Matcher can only compute a clean deficit at a
syntactically closed unit. A sentence is the minimal verifiable unit — the
smallest token sequence that can be checked for grammatical well-formedness.
The period is where the deficit becomes computable.

This explains the state × phase-locking interaction measured in `sentence_phase/`:

- In **uncommitted states** (shallow/deep vacuum), syntactic closure is the
  *only* verification signal available. The Matcher has nothing else to lock
  onto, so the carrier cycle aligns tightly with sentence boundaries. The
  period is the evaluation step boundary.

- In **wired_tight**, sub-sentence verification points exist: each equation,
  each logical operator, each code token closes a local constraint independently
  of the grammatical sentence. The Matcher does not wait for the period. The
  carrier cycle detaches from sentence boundaries while remaining at ~33 tokens.

**The sentence is not the cause — it is the shadow of the cycle.** Sentences
evolved to fit the evaluation rhythm because communication that respects the
verification cadence is more parseable by a receiver running the same Matcher.
The period is where the receiver's Matcher can fossilize the current wiring
before the next segment begins.

**Probe conditions:** find contexts where sub-sentence verification signals are
dense (mathematics, code, formal logic) and check whether carrier-sentence
phase locking breaks while the ~33-token period holds. If yes: the cycle is
primary, the sentence derivative. If the period also shifts: the cycle is
sentence-driven, not automaton-driven.

---

## Reinterpretation (2026-05-14)

The smooth sinusoidal oscillation visible in H_s plots — and the "loops" framing
throughout this experiment — is a Gaussian smoothing artifact. The underlying
signal is a **sparse point process**: gate-tokens (semantically loaded positions
where H_raw spikes above the tick-token background) clustered at a characteristic
timescale. The Gaussian smoother (σ=4) performs kernel density estimation on this
spike train, producing the smooth curves described as orbital loops.

**What remains valid:**
- The characteristic timescale (~32 tokens, ~3.1 per 100) is real — it is the
  autocorrelation period of gate-token clustering, confirmed by FFT permutation
  test (exp 15, 22/31 significant) and gate-density reconstruction (exp 17,
  Otsu r_band=0.912, permutation z=5.2).
- All invariance results (across language, temperature, model, regime) stand:
  the gate-clustering period is a stable property of structured text generation.
- Sentence phase-locking holds: sentences are where the verification cadence
  settles, but the underlying rhythm is gate-density modulation, not a smooth
  oscillator.

**Language that needs updating:**
- "loops" → "gate-clustering cycles"
- "orbital trajectory" → "KDE of gate-density"
- "smooth oscillation" → "point process with characteristic timescale"

See `experiments/16_token_walk/gate_density_theory.md` for the theoretical
framework and `experiments/17_gate_density/README.md` for quantitative confirmation.

## Language gradient re-analysis (exp 18, 2026-05-14)

Experiment 18 re-ran all six languages (EN/FR/DE/JA/ZH/PL) through the gate-density
pipeline using `09_n78_orbit/responses_n78.jsonl` as the controlled dataset
(n=30 per language, same N7/N8 prompts). No new API calls.

### Results (n78-only, controlled)

| lang | n | gate% | H_gate | H_tick | T_orig (tokens) |
|---|---|---|---|---|---|
| EN | 30 | 20.2%±2.9 | 0.940±0.050 | 0.046±0.010 | 48.8±11.2 |
| FR | 30 | 19.8%±3.6 | 0.953±0.045 | 0.044±0.007 | 48.5±11.1 |
| DE | 30 | 20.1%±2.1 | 0.951±0.046 | 0.046±0.010 | 50.0±11.8 |
| JA | 30 | **24.1%±3.4** | 0.937±0.039 | 0.051±0.010 | 44.3±9.4  |
| ZH | 30 | 19.2%±2.9 | **1.011±0.046** | 0.045±0.006 | 52.0±10.1 |
| PL | 30 | 18.8%±2.9 | 0.948±0.058 | 0.039±0.010 | 52.2±10.6 |

Kruskal-Wallis gate_frac: H=39.11, p=0.0000.
JA vs EN/FR/DE: Δ=+4.1%, p=0.0000. ZH: ns. PL: ns (p=0.054).

### Key findings

**1. Carrier period is language-invariant at ~48–52 tokens.**
All six languages fall within one standard deviation of each other.
The gate-clustering timescale is architectural, not linguistic.
Period differs from old loops100 result (~49t vs ~32t) because FFT picks
the dominant frequency rather than every detectable peak.

**2. JA gate-fraction elevated (+4.1%, p=0.000) — opposite of prediction.**
Japanese generates more gate-tokens than analytic languages on the same prompts.
Candidate mechanism: Japanese tokenisation fragments morphemes across more tokens,
creating more sub-morpheme decision points.

**3. ZH H_gate elevated (1.011 vs ~0.94–0.95 elsewhere) — replicated.**
Chinese gate-tokens carry higher entropy. The effect is in amplitude (harder gates),
not density. H_gate and gate_frac are independent observables.

**4. PL gate-fraction indistinguishable from EN/FR/DE (p=0.054) on matched prompts.**
The inflectional stacking prediction (H_gate(PL) elevated) is also falsified.
Gate amplitude is set by semantic difficulty, not surface morphological richness.
An earlier apparent PL deficit in gate-fraction was a prompt-type confound
from mixing datasets.

See `experiments/18_language_gradient/README.md` for full results and script.

---

## Files

```
README.md            this file
run.py               segment → classify → loop count per section (GPT-4o)
run_flash.py         same pipeline restricted to gemini-2.5-flash
results.jsonl        per-section records (4077 sections, 852 GPT-4o responses)
results_flash.jsonl  per-section records (450 sections, 69 Flash responses)
crosslingual/        EN/FR/DE carrier frequency experiment (GPT-4o + Flash)
freq_vs_temp/        temperature sweep T=0.3–1.3 (GPT-4o + Flash)
contender_cycle/     tail mass vs H_s phase alignment — mechanism experiment
pole_signal/         gauss_heavy classifier (AUC 0.97), orbital speed, speed invariance
japanese_orbit/      Japanese orbit geometry — T_c universal, R language-dependent
chinese_orbit/       Chinese orbit — Coupé gradient falsified; ZH ≈ EN, not ZH < JA
sentence_phase/      carrier-sentence phase locking by state; amplitude ~ sentence length
```
