# loops — Oscillation loop count as a global trajectory feature

*Started 2026-04-15 · classifier/experiments/loops/*

---

## Motivation

The phase portrait in the committed/uncommitted notebook shows visible loops in
(H, dH/dt) space. These are already implicit in d²H (local curvature), but loop
count is a global feature — a single integer per response summarising how many
full oscillation cycles the entropy signal completes.

The question: is loop count stable enough to carry information, or is it just a
proxy for response length? If loops/token is approximately constant, it is a
universal rhythmic property of LLM generation. If it varies, the variance may
correlate with regime, model, or prompt structure.

---

## Method

**Feature:** count of local maxima of H_s (smoothed entropy) using
`scipy.signal.find_peaks` with a prominence threshold.

- **σ = 4** (Gaussian smoothing via `scipy.ndimage.gaussian_filter1d`)
- **Prominence = 0.05 nats** — suppresses micro-wiggles without merging real peaks
- Local maxima chosen over zero-crossings of vel: catches tight loops that do not
  cross H=0, more geometrically faithful to the phase portrait.
- Loop count = number of peaks. Normalised: loops per 100 tokens.

**Data:** `classifier/data/responses_consolidated.jsonl` — 968 records across
GPT-4o, Gemini 2.5 Flash, Gemini 2.5 Pro, davinci-002.

**Script:** `loop_count.py`

---

## Initial results

*Date: 2026-04-15*

**Overall (N=968):**

| metric | value |
|--------|-------|
| n_loops median | 13.0 |
| n_loops mean | 13.2 |
| n_loops range | 0 – 30 |
| loops/100t median | 3.11 |
| loops/100t mean | 3.07 |
| loops/100t range | 0 – 5.2 |
| corr(n_tokens, n_loops) | 0.888 |
| corr(n_tokens, loops/100t) | 0.285 |

**By model:**

| model | n | loops/100t median | n_loops range |
|-------|---|-------------------|---------------|
| gpt-4o | 873 | 3.11 | 0 – 30 |
| gemini-2.5-flash | 69 | 3.14 | 6 – 29 |
| gemini-2.5-pro | 11 | 2.77 | 0 – 27 |
| davinci-002 | 15 | 2.40 | 0 – 13 |

---

## Findings

**loops/100t is remarkably stable across models (~3.1).** The raw loop count is
almost entirely a length effect (corr=0.888 with n_tokens). The normalised rate
is much more length-independent (corr=0.285) and clusters tightly around 3.1
across GPT-4o, Flash, and Pro.

**davinci-002 is the outlier** at 2.40/100t — noticeably lower. This may reflect
the older model's different generation rhythm or its shorter responses (median
n_tokens not yet broken out by model).

**21 zero-loop records** warrant inspection — likely very short responses or
pathological cases (finish_reason=length with minimal content).

**The histogram is bimodal:** a clean unimodal peak at 12–15 loops (predominantly
GPT-4o at 450 tokens) and a secondary bump at 20–27 (Gemini responses, longer
outputs). Within each model at fixed length, the distribution may be unimodal.

---

## Open questions

1. Does loops/100t vary with regime (reasoning vs bullshit vs filler)? The
   sections taxonomy labels are available on the training corpus — compute per
   regime and test.

2. Does it correlate with other scalar features: mean_H, h_start, std_d2H,
   tail mass? These are available from the section pipeline.

3. Are the 21 zero-loop records structurally distinct (finish_reason=length,
   very short, specific model)?

4. Is the ~3.1 loops/100t rate a property of the *model* or of the *task*?
   Running the same prompt multiple times should produce stable loop count if
   it is task-driven; variable if it is a stochastic model property.

5. Does the loop rate change within a response (early vs late) — does it slow
   down near a committed tail or spike near a crossing?

---

## Files

```
README.md        this file
loop_count.py    batch analysis: compute loop count per record, report variation
```
