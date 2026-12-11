# carrier_freq/pole_signal — Per-token attractor pole estimate

*Started 2026-04-16 · classifier/experiments/carrier_freq/pole_signal/*

---

## Motivation

The carrier frequency experiment established ~3.0 loops/100t as a Language-level
property. The contender_cycle experiment showed that tail mass tracks H_s
token-by-token with xcorr ~0.985 — but this is algebraically expected (both are
functions of the same softmax distribution) and does not test the probing
interpretation directly.

The intended test for the probing interpretation is geometric: does the tail mass
per loop correlate with the loop period? Counting extrema is a poor man's
approximation for this because it conflates amplitude with frequency.

A cleaner readout is the **pole** — the center of the orbit in (H, dH/dt) phase
space. The pole is approximately constant within a loop regardless of phase,
unlike H_s which oscillates across the full amplitude. Pole location discriminates
committed from uncommitted states: H_pole < 0.2 = committed, H_pole > 0.4 =
uncommitted. Crucially, it is predictive: a token at H=0.3 descending toward a
committed attractor returns H_pole ≈ 0.15, not 0.3.

---

## Construction

At each token, the trajectory in (H, vel) phase space has a tangent direction
(vel, accel). The orthogonal to this tangent, extended to the vel=0 axis, gives
the pole intercept.

The axes have different units (nats vs nats/token), so "orthogonal" requires
normalization. Normalizing the velocity axis by T_c (carrier period, ~33 tokens)
places both axes in nats. In the normalized (H, vel·T_c) space:

```
Normal direction:  (−accel·T_c,  vel)
Parametric:        (H_t − s·accel·T_c,  vel_t·T_c + s·vel_t)
Set vel = 0:       s = −T_c
H_intercept:       H_t + T_c² · accel_t
```

**H_pole = H_s + T_c² · accel_s**

Verification on a circle of radius R centered at H_c, frequency 1/T_c:
- accel = −R/T_c² · cos(phase)
- H_pole = H_c + R·cos − R·cos = H_c ✓

The correction term T_c² · accel has amplitude R (~oscillation amplitude) —
it is not a small perturbation but the cancellation term that removes the
positional oscillation and leaves the pole.

**Noise exclusion:** near vel=0 (turning points), the normal is nearly horizontal
and the intercept is numerically unstable. Tokens in the bottom 20th percentile
of |vel_s| within each section are excluded.

---

## Working hypothesis

> H_pole is more stable within a single carrier loop than H_s, and discriminates
> committed (H_pole < 0.2) from uncommitted (H_pole > 0.4) states with higher
> effect size than H_s alone.

**Key diagnostic:** within-loop std(H_pole) / std(H_s) should be substantially
less than 1. If the pole estimate is working, std(H_pole) within a loop should
approach the residual noise floor while std(H_s) ≈ R (full oscillation amplitude).

**Contender pool prediction:** if the probing interpretation is correct, sections
with higher mean tail mass should have higher H_pole (the orbit centers further
from the committed attractor). This is the per-section version of the
period-vs-tail-mass correlation that the contender_cycle experiment did not test.

---

## Falsification conditions

| outcome | interpretation |
|---------|---------------|
| within-loop std_ratio << 1 | Pole estimate stable; geometric construction valid |
| within-loop std_ratio ≈ 1 | No improvement over H_s; construction adds noise not signal |
| H_pole means match expected poles (<0.2 committed, >0.4 uncommitted) | Calibration correct |
| H_pole separates states with larger Cohen's d than H_s | Better discriminator |
| H_pole bimodal at ~0.15 and ~0.5 | Two-attractor structure visible per-token |
| corr(H_pole, tm_mean) > corr(H_s, tm_mean) per section | Pole tracks contender pool better than position |
| H_pole values outside [−0.2, 1.2] systematically | SG second derivative unstable; formula inapplicable |

---

## Method

**Data:** GPT-4o records from `data/responses_consolidated.jsonl`. No new API calls.

**Signal computation:**
- H: per-token entropy from top_logprobs
- H_s: Gaussian smoothed, σ=4 (preserves carrier oscillations)
- vel_s: np.gradient(H_s)
- accel_s: Savitzky-Golay second derivative of H_s, window=11 tokens, polyorder=3
- H_pole = H_s + T_c² · accel_s, with T_c = 33.3 tokens
- Exclude: |vel_s| < 20th percentile of |vel_s| within the section

**Segmentation:** TrajectoryClassifier + k=4 GPT-4o centroids (same as carrier_freq/).

**Per-section statistics:**
- mean and std of H_s and H_pole over valid tokens
- std_ratio = std(H_pole) / std(H_s)
- within-loop std of H_s and H_pole (loops defined by find_peaks on H_s, prominence=0.05)
- within_loop_ratio = within-loop std(H_pole) / within-loop std(H_s)
- corr(H_pole, tm_mean) — requires tail mass (top_logprobs available)
- frac_excluded — fraction of tokens removed by vel filter

**Aggregation:** by section state.

---

## Results

### Smoothing comparison

Four approaches tested on GPT-4o corpus (4497 sections, 952 responses):

| approach | std_ratio | frac_oob | Cohen's d |
|---|---|---|---|
| gauss_heavy (σ = T_c/2 ≈ 16.7) | 0.31–0.42 | 0 | **4.70** |
| cycle_avg (box window = T_c) | 0.51–0.61 | 0 | 4.70 |
| pole_sg11_postsmooth | 1.54–1.61 | 0.04–0.10 | 2.55 |
| pole_sg33 | 11.6–13.8 | 0.65–0.76 | 0.73 |

The T_c² amplification in the pole formula makes the SG second-derivative approach
unstable regardless of window size. The effective solution is equivalent: a
low-pass filter with cutoff below the carrier frequency removes the oscillation
and leaves the slow drift of the attractor — which is the pole. Gaussian with
σ = T_c/2 attenuates the carrier by exp(−π²/2) ≈ 0.7%, leaving the DC level.

**gauss_heavy** = gaussian_filter1d(H_s, sigma=T_c/2) is the practical signal.

### Benchmark: gauss_heavy vs centroid labels (binary committed/uncommitted)

*GPT-4o · 4497 sections · ground truth: centroid k=4 state labels*

```
AUC:       0.9661
Accuracy:  0.899
F1 committed:   0.917
F1 uncommitted: 0.870
Threshold (Youden J): 0.483
```

Per-state accuracy:

| state | n | gh_mean | pct_correct |
|---|---|---|---|
| wired_tight | 1302 | 0.215 | 100.0% |
| wired_prose | 1479 | 0.404 | 82.6% |
| shallow_vacuum | 1193 | 0.595 | 84.9% |
| deep_vacuum | 523 | 0.728 | 96.7% |

**wired_tight/wired_prose boundary:**

| | mean | std | p25 | p75 |
|---|---|---|---|---|
| wired_tight | 0.215 | 0.074 | 0.159 | 0.268 |
| wired_prose | 0.404 | 0.082 | 0.342 | 0.462 |

IQR overlap proxy: 0.968 — these are one continuous zone, not two separate
attractors. wired_prose is the edge of rigor, moving in and out of wired_tight
in real language. The 17.4% of wired_prose sections that exceed the threshold
are correctly identified as transitional, not misclassified.

The threshold (0.483) lands in the natural gap between wired_prose (0.40) and
shallow_vacuum (0.59). A trained NN is not required: AUC 0.97 from a Gaussian
filter and a fixed threshold.

---

## Temperature sweep benchmark

*GPT-4o + Gemini 2.5 Flash · 3 prompts × 6 temperatures (T=0.3–1.3) × 5 runs · 900 sections*

Per-model thresholds calibrated from main corpus (Youden J), applied without
recalibration to each temperature cell.

### Calibrated thresholds

| model | threshold | AUC (main corpus) |
|---|---|---|
| gpt-4o | 0.483 | 0.9661 |
| gemini-2.5-flash | 0.403 | 0.9167 |

Flash's threshold is 0.08 lower than GPT-4o's — Flash's entropy distribution
sits lower overall, consistent with a more committed model.

### AUC across temperatures

| model | T=0.3 | T=0.5 | T=0.7 | T=0.9 | T=1.1 | T=1.3 |
|---|---|---|---|---|---|---|
| gpt-4o | 0.910 | 0.894 | 0.884 | 0.954 | 0.957 | 0.972 |
| gemini-2.5-flash | 0.880 | 0.974 | 0.837 | 0.894 | 0.877 | 0.912 |

Stable across the full range. No degradation at extreme temperatures.

### Per-state accuracy (centroid% / gauss_heavy%) — GPT-4o (thr=0.483)

| state | T=0.3 | T=0.5 | T=0.7 | T=0.9 | T=1.1 | T=1.3 |
|---|---|---|---|---|---|---|
| wired_tight | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 |
| wired_prose | 100/94 | 100/81 | 100/85 | 100/91 | 100/81 | 100/88 |
| shallow_vacuum | 0/41 | 0/24 | 0/26 | 0/10 | 0/19 | 0/8 |
| deep_vacuum | — | — | — | 0/0 | 0/0 | 0/5 |

### Per-state accuracy — Flash (thr=0.403)

| state | T=0.3 | T=0.5 | T=0.7 | T=0.9 | T=1.1 | T=1.3 |
|---|---|---|---|---|---|---|
| wired_tight | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 |
| wired_prose | 100/83 | 100/82 | 100/66 | 100/88 | 100/78 | 100/83 |
| shallow_vacuum | 0/67 | 0/14 | 0/50 | 0/100 | 0/25 | 0/25 |
| deep_vacuum | absent at all T | | | | | |

### State-mix tracking — GPT-4o (centroid | gauss_heavy)

| T | wired_tight | wired_prose | shallow_vacuum | deep_vacuum |
|---|---|---|---|---|
| 0.3 | 22\|22 | 44\|60 | 35\|18 | 0\|0 |
| 0.5 | 17\|19 | 52\|54 | 31\|27 | 0\|0 |
| 0.7 | 13\|17 | 51\|54 | 36\|29 | 0\|0 |
| 0.9 | 14\|16 | 42\|46 | 39\|38 | 4\|0 |
| 1.1 | 13\|12 | 33\|39 | 33\|44 | 21\|5 |
| 1.3 | 7\|8 | 30\|33 | 14\|34 | 50\|25 |

### State-mix tracking — Flash (centroid | gauss_heavy)

| T | wired_tight | wired_prose | shallow_vacuum |
|---|---|---|---|
| 0.3 | 51\|43 | 45\|54 | 4\|3 |
| 0.5 | 49\|43 | 41\|50 | 10\|7 |
| 0.7 | 51\|49 | 43\|48 | 6\|3 |
| 0.9 | 42\|40 | 55\|59 | 3\|1 |
| 1.1 | 37\|34 | 52\|59 | 11\|7 |
| 1.3 | 33\|38 | 56\|51 | 11\|11 |

### Interpretation

**Temperature invariance holds.** The threshold calibrated on the full main corpus
applies without recalibration at each individual temperature. Temperature moves
sections between states; within each state the H level is stable. This is the
same invariance found in the carrier frequency experiment, now confirmed for the
classifier signal.

**wired_tight is perfectly separated at all temperatures and both models.** No
misclassifications anywhere.

**wired_prose edge-of-rigor behavior is consistent.** 66–94% accuracy across
temperature and model. The 6–34% bleed above threshold reflects sections that
genuinely cross into uncommitted territory — the same behavior seen on the main
corpus. Temperature does not make this worse or better systematically.

**shallow_vacuum is the structural weak point.** For GPT-4o: 8–41% falsely
classified as committed, with the false positive rate decreasing as T rises
(shallow_vacuum sections at high T have higher H, sitting more clearly above
threshold). The centroid classifier resolves this using h_start and std_d2H in
addition to mean H; gauss_heavy has only the mean level. Not fixable by
threshold tuning.

**GPT-4o deep_vacuum tracking lags at T=1.3.** Centroid: 50% deep_vacuum.
gauss_heavy: 25% deep_vacuum, 34% shallow_vacuum. The untracked deep_vacuum
sections sit in the 0.50–0.66 range — correctly classified as uncommitted by
the binary threshold, but assigned to the wrong four-state bin. Binary accuracy
is preserved; the fine-grained state-mix is not.

**Flash state-mix tracks cleanly.** wired_tight and wired_prose agree with
centroid within ~5% at every temperature. Flash shallow_vacuum cell sizes are
too small (3–10 sections) for reliable accuracy estimates.

**Flash threshold shift (0.403 vs 0.483)** is a model-level property, not a
temperature effect. Calibrate once per model from any held-out corpus; the
threshold is then stable across the full temperature range.

---

## Tail mass correlation

*GPT-4o · 4398 sections · 952 responses*

The contender_cycle experiment found xcorr(H_s, TM) ≈ 0.985 token-by-token. That
result was flagged as potentially algebraic — both H and tail mass are functions of
the same softmax distribution, so their correlation at the carrier frequency may not
require a shared mechanism.

This experiment tests two cleaner versions: section-level correlation of slow
components, and within-section token-level correlation after the carrier is removed
from both signals.

### Section-level: corr(gh_mean, tm_mean)

| state | n | gh_mean | tm_mean | pearson r | spearman r |
|---|---|---|---|---|---|
| ALL | 4398 | — | — | **0.9974** | **0.9976** |
| wired_tight | 1275 | 0.215 | 0.082 | 0.989 | 0.989 |
| wired_prose | 1477 | 0.404 | 0.155 | 0.987 | 0.986 |
| shallow_vacuum | 1139 | 0.598 | 0.231 | 0.989 | 0.988 |
| deep_vacuum | 507 | 0.728 | 0.283 | 0.991 | 0.991 |

r ≈ 0.989 within each individual state — not just a between-state effect.

### Within-section slow component: corr(slow_H, slow_TM)

Carrier removed from both signals (σ = T_c/2 low-pass). Token-by-token correlation
of what remains.

| state | n_sec | mean r | median r | pct positive |
|---|---|---|---|---|
| wired_tight | 1275 | 0.980 | 0.996 | 100.0% |
| wired_prose | 1477 | 0.985 | 0.996 | 99.9% |
| shallow_vacuum | 1139 | 0.973 | 0.995 | 99.9% |
| deep_vacuum | 507 | 0.968 | 0.995 | 99.4% |
| ALL | 4398 | 0.978 | 0.996 | 99.9% |

### Fast vs slow: which component carries the correlation?

| component | mean r | median r |
|---|---|---|
| fast (carrier oscillation) | 0.983 | 0.987 |
| slow (pole-level drift) | 0.973 | 0.996 |

Both the carrier oscillation and the sub-carrier drift of H track tail mass at the
same level (~0.98). The correlation is not localised to the carrier frequency — it
holds at every timescale.

### Interpretation

gauss_heavy is a complete readout of the contender pool state. The pole location
(slow H) and the contender pool size (slow TM) are the same signal at r ≈ 0.997
across sections and r ≈ 0.996 (median) within sections after carrier removal.

Both H and TM are downstream of the same logprob distribution, so the correlation
is structural: slow(H) and slow(TM) are both monotone functions of the same
distribution's constraint state. The confound from contender_cycle does not
disappear — it holds at the sub-carrier level as well as the carrier level.

What this establishes: if you have entropy (H alone), you have the contender pool.
Top-logprobs are not required for the committed/uncommitted discriminator. The
slow component of H is a sufficient statistic for the state the model is in.

---

## Speed invariance

*GPT-4o + Flash · crosslingual (EN/FR/DE) + temperature sweep (T=0.3–1.3)*

Tests whether orbital speed is approximately constant within each state across
prompts, languages, temperatures, and models.

### Across languages — GPT-4o

| state | EN | FR | DE | KW p |
|---|---|---|---|---|
| wired_tight | 0.136 | 0.126 | 0.125 | 0.407 |
| wired_prose | 0.167 | 0.151 | 0.154 | **0.009** |
| shallow_vacuum | 0.182 | 0.174 | 0.167 | 0.219 |
| deep_vacuum | 0.184 | 0.198 | 0.209 | 0.452 |

### Across languages — Flash

| state | EN | FR | DE | KW p |
|---|---|---|---|---|
| wired_tight | 0.117 | 0.112 | 0.113 | 0.573 |
| wired_prose | 0.160 | 0.151 | 0.149 | **0.042** |
| shallow_vacuum | 0.175 | 0.168 | 0.160 | 0.255 |

### Across temperatures — GPT-4o (Spearman rho, p)

| state | KW p | rho | p |
|---|---|---|---|
| wired_tight | 0.114 | +0.349 | 0.003 |
| wired_prose | 0.833 | +0.004 | 0.952 |
| shallow_vacuum | 0.357 | +0.150 | 0.070 |
| deep_vacuum | 0.250 | +0.208 | 0.100 |

### Across models — crosslingual corpus

| state | GPT-4o | Flash | KW p |
|---|---|---|---|
| wired_tight | 0.129 | 0.114 | **0.000** |
| wired_prose | 0.156 | 0.153 | 0.317 |
| shallow_vacuum | 0.175 | 0.167 | 0.168 |

### Interpretation

**What holds:** wired_prose and shallow_vacuum are approximately speed-invariant
across languages, temperatures, and models. wired_prose across temperatures is the
tightest result (rho=+0.004, p=0.952 for GPT-4o). deep_vacuum is language-invariant.

**What doesn't hold cleanly:**
- wired_tight is model-dependent (GPT-4o 0.129 vs Flash 0.114, p=0.000). Flash commits
  harder → smaller orbit → lower speed. Same mechanism as carrier suppression in
  wired_tight, now visible in amplitude.
- wired_prose has a consistent language effect in both models (EN faster than FR/DE,
  p=0.009/0.042). Small in magnitude (~10%) but present in both models. Same states
  that showed language effects in the carrier frequency crosslingual experiment.
- GPT-4o wired_tight has a weak temperature slope (rho=+0.349, p=0.003) — at higher T
  the committed orbit loosens slightly.

**The structural claim:** T_c and R = speed × T_c are approximately universal within
states for wired_prose, shallow_vacuum, and deep_vacuum. The orbit geometry is fixed
by state, not by prompt content, language, or temperature. wired_tight is the exception:
model commitment strength shrinks the orbit, and temperature can loosen it.

**EN/FR/DE are structurally similar languages.** The real test of universality requires
a typologically distant language — different script, different tokenization, different
syntactic structure. Japanese is the next experiment.

---

## Orbital speed

*GPT-4o · 4497 sections · 952 responses*

In normalized (H, vel·T_c) phase space, orbital speed at each token is:

    speed = sqrt(vel² + (accel · T_c)²)

For a circular orbit of radius R at the carrier frequency, speed = R/T_c
(constant throughout the orbit). Pole location and speed are geometrically
independent: two orbits with the same center but different radii have the same
pole, different speed. Speed = arc/token in normalized phase space.

### Speed by state

| state | speed_mean | speed_std | gh_mean |
|---|---|---|---|
| wired_tight | 0.131 | 0.039 | 0.215 |
| wired_prose | 0.165 | 0.038 | 0.404 |
| shallow_vacuum | 0.180 | 0.041 | 0.595 |
| deep_vacuum | 0.187 | 0.040 | 0.728 |

Speed tracks uncommittedness but with only 1.4× range (0.131→0.187) vs
gauss_heavy's 3.4× range (0.215→0.728). Weaker state discriminator.

### Independence from gauss_heavy

| state | corr(speed, gh) |
|---|---|
| ALL | 0.474 |
| wired_tight | 0.592 |
| wired_prose | 0.236 |
| shallow_vacuum | 0.017 |
| deep_vacuum | −0.087 |

In uncommitted states, speed and pole are essentially independent. In committed
states they co-vary moderately. In the vacuum, orbit radius and pole location are
decoupled — the model can orbit energetically or languidly regardless of where
the attractor sits. In wired states, tight pole and slow orbit come together.

R² of speed ~ gh across all sections: 0.225. Pole explains only 22.5% of speed
variance; the remaining 77.5% is geometrically independent information. But the
residual speed means are near-zero across states (+0.007 to −0.007) — after
accounting for pole, speed does not systematically differ between states.

### Binary classifier

| signal | AUC |
|---|---|
| gauss_heavy alone | 0.9661 |
| orbital speed alone | 0.7161 |
| gh + speed (logistic) | 0.9662 |

Adding speed gives AUC 0.9662 vs 0.9661 — nothing. LR weight on speed (1.67)
vs gh (16.27) confirms it. Speed does not help the committed/uncommitted split.

### Within wired_prose: speed predicts boundary bleed

| | n | mean_speed |
|---|---|---|
| below threshold (committed) | 1219 | 0.163 |
| above threshold (bleed) | 260 | 0.179 |

Mann-Whitney p=0.000. AUC(speed → bleed) within wired_prose: 0.631.

Faster wired_prose sections are significantly more likely to bleed above the
committed threshold. Speed distinguishes sections that are genuinely crossing the
boundary from those hovering stably at the edge of rigor. This is the one place
speed adds signal: not for the binary task, but for resolving ambiguity within
the transitional zone.

### Interpretation

Orbital speed is geometrically real but informationally redundant for the binary
committed/uncommitted classification — gauss_heavy already saturates it. The
independence in uncommitted states (r≈0 for sv and dv) has a mechanistic reading:
once in the vacuum, orbit energy and attractor location are governed by different
aspects of the constraint state. In committed states they are coupled because
tighter constraint → lower pole AND smaller oscillations.

Speed is a candidate secondary signal for four-state resolution and for flagging
wired_prose sections that are genuinely transitional rather than stable at the
edge. Not a third independent signal at the binary level.

---

## Summary

gauss_heavy = gaussian_filter1d(gaussian_filter1d(H_raw, σ=4), σ=T_c/2)

A single low-pass filter with no trained parameters achieves AUC 0.97 (GPT-4o)
and 0.92 (Flash) on the binary committed/uncommitted classification, stable across
temperatures T=0.3–1.3. The threshold is model-specific (calibrated once from a
held-out corpus) and temperature-invariant.

Limitations: shallow_vacuum straddles the decision boundary (structural, not
fixable); four-state resolution requires additional signals (h_start, std_d2H).
The binary split — committed vs uncommitted — is the task gauss_heavy solves.

---

## Files

```
README.md            this file
run.py               compute H_pole variants, compare to H_s, report by state
test_smoothing.py    compare four smoothing approaches (std_ratio, frac_oob, Cohen's d)
benchmark.py         gauss_heavy vs centroid labels, AUC, F1, per-state accuracy (main corpus)
benchmark_temp.py    per-model calibration + temperature sweep benchmark
tm_correlation.py    slow-component H vs TM correlation (section-level + token-level)
orbital_speed.py     speed = sqrt(vel² + (accel·T_c)²) — state discrimination and bleed prediction
results.jsonl        per-section records from run.py
```
