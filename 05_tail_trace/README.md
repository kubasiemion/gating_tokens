# tail_trace — Contender portfolio management via tail mass history

*Started 2026-04-17 · experiments/05_tail_trace/*

---

## Question

The tail mass — probability outside the top-5 logprobs — is a per-token window
into the live contender pool. Does it track the decision process dynamically?
Specifically:

1. Does the tight attractor carry more or less tail than loose wired_tight?
2. Is the tail cleansed before or after the classifier declares a state boundary?
3. In oscillating trajectories (failed commitment before lock-in), does the tail
   dip at H troughs and rebound on exit — the portfolio management cycle?

---

## Part I: Tight attractor vs normal wired_tight

**Data:** Three Cantor entries from `classify_compare_log` (entries 62–64),
each queried at the same mathematical content with GPT-4o and Gemini-2.5-Flash.

| entry | prompt | T | GPT-4o speed | Gemini speed |
|---|---|---|---|---|
| 62 | "Prove that no set is equal..." | 0.7 | 0.1522 | 0.0885 |
| 63 | "Udowodnij..." (Polish) | 0.7 | 0.1107 | 0.1071 |
| 64 | "Demonstrate..." | 0.6 | 0.1174 | 0.0933 |

### Results

| entry | model | speed | tm_mean | tm_in_wt | tm_out_wt | wt_frac |
|---|---|---|---|---|---|---|
| 62 | gpt-4o | 0.1522 | 0.0073 | 0.0059 | 0.0104 | 0.701 |
| 62 | gemini | **0.0885** | **0.0115** | 0.0115 | — | 1.000 |
| 63 | gpt-4o | 0.1107 | 0.0056 | 0.0065 | 0.0044 | 0.567 |
| 63 | gemini | 0.1071 | 0.0188 | 0.0149 | 0.0333 | 0.791 |
| 64 | gpt-4o | 0.1174 | **0.0036** | 0.0036 | — | 1.000 |
| 64 | gemini | **0.0933** | 0.0123 | 0.0123 | — | 1.000 |

### Finding: the tight attractor carries more tail, not less

Gemini consistently has higher tail mass than GPT-4o despite having the tighter
orbit. This is the opposite of the naive expectation (commitment = distribution
collapse = low tail).

Entry 62 is the sharpest case: GPT-4o speed=0.152, tm=0.0073 — looser orbit,
less tail. Gemini speed=0.089, tm=0.0115 — tighter orbit, more tail. Entry 64
sharpens the contrast: GPT-4o at T=0.6 collapses nearly all probability into the
top-5 (tm=0.0036), speed=0.117 — tight-adjacent but not as tight as Gemini at
0.093 with tm=0.0123.

**Collapsing the tail does not produce the deepest groove.**

### GPT-4o: when is the tail cleansed?

Entry 62 has one real state transition: wired_prose [118–296] → wired_tight
[296+]. Around the token-296 boundary:

```
t −9  0.00744  ██████████████
t −8  0.00000
 ...
t −1  0.00000
t  0  0.00000   ← classifier boundary
 ...
```

The tail is already zero by t−5. The last activity precedes the boundary by ~9
tokens. **The cleansing is prospective** — the model commits before the sliding-
window classifier can declare the transition. The classifier catches up to a
decision the token distribution has already made.

Within sustained wired_tight: isolated spikes of 0.04–0.08 at specific tokens
(e.g. ~309, ~519, ~556). These are proof-structure decision points where an
alternative path briefly becomes salient before the trajectory closes again. The
contender pool is latent, not absent.

**The full GPT-4o commitment sequence:**
1. Response opens with high tail (0.016) → cleansed in 2 tokens
2. Sustained WT: near-zero tail throughout
3. Approach to WT re-entry: tail already at zero ~8 tokens before the boundary
4. Within WT: isolated single-token spikes at proof-structure decision points

Gemini contrast: Gemini's tail never drops to the GPT-4o baseline. What GPT-4o
shows as isolated spikes (0.04–0.08 at decision points), Gemini carries as a
permanent floor (0.012). The pool is open throughout, not momentarily.

---

## Part II: Failed commitments — n78_orbit oscillation specimens

**Data:** Five GPT-4o responses from `09_n78_orbit/responses_n78.jsonl`,
selected for n_wt_transitions ≥ 2 and high n_peaks_H — these are trajectories
that enter and exit wired_tight before finally committing.

| spec  | speed  | wt_frac | wt_trans | tm_mean | tm_std | n_troughs | n_tok |
|-------|--------|---------|----------|---------|--------|-----------|-------|
| fr/17 | 0.1703 | 0.496   | 2        | 0.0135  | 0.0470 | 18        | 500   |
| en/01 | 0.1562 | 0.476   | 2        | 0.0113  | 0.0405 | 17        | 500   |
| pl/05 | 0.1361 | 0.266   | 2        | 0.0220  | 0.0718 | 16        | 500   |
| en/27 | 0.1612 | 0.314   | 3        | 0.0188  | 0.0599 | 16        | 465   |
| pl/09 | 0.1326 | 0.442   | 2        | 0.0223  | 0.0756 | 14        | 500   |

### Trough-aligned tail mass — the failed commitment signature

Aligning all H troughs (candidate commitment entry points) to t=0 and averaging
tail_mass in a ±30 token window across all 81 troughs from 5 specimens:

```
pre-trough mean  (t < 0):  0.01832
at trough        (t = 0):  0.00158   ← near zero — pool pruned
post-trough mean (t > 0):  0.02204
Δ (post − pre):            +0.00372
```

**The tail collapses to near-zero at H troughs and rebounds afterward.** When a
commitment attempt fails, the pool is repopulated. The dip-spike cycle is
directly visible in the tail signal without requiring the state classifier.

### The portfolio management cycle

```
H descends → trough           pool pruning begins
tail → ~0.002                 alternatives suppressed (commitment active)
H rises (commitment rejected)
tail → ~0.020                 pool re-opened
```

When commitment **succeeds** (entry 62 GPT-4o): tail stays near zero after the
trough. The difference between a failed and successful commitment is visible in
the post-trough tail mass trajectory.

---

## Unified interpretation

Two distinct mechanisms act on the tail in opposite directions:

**Commitment** prunes the tail. Entering wired_tight from outside collapses the
contender pool. This is both prospective (before the classifier boundary) and
sharp (near-zero in 2–9 tokens).

**The tight groove** maintains a structured tail. The tight attractor is not a
collapsed distribution but a committed trajectory with a live contender pool.
Gemini sustains tm=0.012 while achieving speed=0.089 — the alternatives constrain
the trajectory without escaping into it. A potential well with structured walls.

**Temperature reduction** eliminates the tail (GPT-4o entry 64, tm=0.0036) but
does not produce the deepest groove. The tight attractor requires active
contender management, not passive suppression.

---

## Part III: Gemini 2.5 Pro — tail mass after the thinking phase

*run_pro.py — 2026-04-17*

### Hypothesis

After the thinking phase, the output tokens should have a thinner tail: the
model resolved path uncertainty during thinking, so the contender pool is already
pruned before the first visible token.

### Data

9 full-length Gemini 2.5 Pro responses (n > 200 tokens) from
`classify_binary_pro_log.jsonl`, thinking budgets 128–700.

| idx | budget | n   | tm_mean | tm_open[0–50] | tm_body[50+] | Δ(body−open) | prompt |
|-----|--------|-----|---------|----------------|--------------|--------------|--------|
| 0   | 700    | 897 | 0.01472 | **0.00358**    | 0.01538      | +0.01180 | Euler index proof |
| 1   | 700    | 939 | 0.01763 | 0.01706        | 0.01766      | +0.00060 | cilantro (non-math) |
| 2   | 128    | 858 | 0.01467 | 0.01303        | 0.01477      | +0.00175 | Statistical Physics |
| 3   | 128    | 806 | 0.02160 | **0.00392**    | 0.02277      | +0.01886 | Reformation architecture |
| 4   | 128    | 825 | 0.01884 | **0.05604**    | 0.01644      | −0.03960 | Riemann zeta hoax |
| 5   | 500    | 798 | 0.01552 | 0.01586        | 0.01550      | −0.00036 | N7/N8 |
| 6   | 200    | 880 | 0.00728 | 0.00928        | 0.00716      | −0.00212 | N7/N8 |
| 7   | 128    | 857 | 0.00773 | **0.00084**    | 0.00816      | +0.00732 | N7/N8 |
| 8   | 128    | 865 | 0.01626 | 0.01128        | 0.01656      | +0.00528 | Symbolic Dynamics |

Grand mean: tm_open = 0.01454, tm_body = 0.01493 — essentially flat across the
full sample.

### Findings

**The hypothesis is prompt-dependent, not universal.**

**Structured math proofs** (entries 0, 3, 7) show the predicted pattern: very
low opening tail (0.00084–0.00392), rising into the body as response structure
develops the pool. Entry 7 (N7/N8, budget=128): tm_open=0.00084 — the pool is
nearly empty from token 1. Thinking pre-committed the derivation path so
completely that no alternatives survive into the output.

**Non-structured prompts** (cilantro, statistical physics, symbolic dynamics)
show flat or slightly rising patterns. Thinking did not produce a qualitatively
different opening — the model begins with a normal pool.

**Deceptive/uncertain prompt** (entry 4, Riemann zeta hoax): tm_open=0.056 —
the *hottest* opening in the entire dataset, far above the body (0.016).
Thinking did not resolve the navigational uncertainty of a potentially false
claim. The pool is maximally active at token 1–50 as the model weighs how to
approach the prompt, then settles once a frame is chosen.

**N7/N8 Pro vs Flash**: Pro entries 6+7 have tm_mean 0.0073/0.0077, well below
the Flash N7/N8 range (0.011–0.022 from `09_n78_orbit`). Deeper thinking on
hard math produces lower tail throughout, not just in the opening.

### Interpretation

Thinking prunes the contender pool for prompts where the solution path is
uniquely determined by the thinking process — structured mathematical proofs.
For open-ended or ambiguous prompts the thinking resolves framing but not
token-level contenders. For deceptive prompts it may leave the opening hotter
than without thinking: the thinking phase identifies the uncertainty but cannot
resolve it, so output begins with an elevated pool.

The opening window (tokens 0–50) is the clearest readout of whether thinking
committed to a path. tm_open < 0.005 indicates a pre-committed trajectory;
tm_open > 0.03 indicates unresolved navigational uncertainty reaching into the
output.

---

## Open questions

1. **Is the structured tail the groove?** If the tight attractor requires a live
   contender pool, "pinning" cannot be achieved by temperature reduction alone.
   Some other mechanism must maintain competing attractors while committing to one
   path.

2. **What is in Gemini's tail?** With TOP_K=5 the tail is invisible. With TOP_K=20
   or full logprobs, we could see whether the tail tokens are coherent (alternative
   valid proof paths) or noise.

3. **Does early tail mass predict orbit tightness?** If tail mass in the first 50
   tokens predicts whether the response will find the tight attractor, that is a
   prompt-design handle.

4. **Does the post-trough tail trajectory reliably distinguish successful from
   failed commitments?** If so, the tail signal provides a token-level commitment
   quality metric without needing the window classifier.

---

## Files

```
README.md                   this file
run.py                      Part I — tail trace, classify_compare_log entries 62–64
tail_trace_entry62.png      H, tail_mass, scatter for entry 62
tail_trace_entry63.png      entry 63
tail_trace_entry64.png      entry 64
run_n78.py                  Part II — oscillation specimens, trough-aligned average
tail_n78_fr17.png           fr/17
tail_n78_en01.png           en/01
tail_n78_pl05.png           pl/05
tail_n78_en27.png           en/27
tail_n78_pl09.png           pl/09
tail_n78_aligned.png        trough-aligned grand mean ± SD (N=5, 81 troughs)
run_pro.py                  Part III — Pro traces, opening vs body comparison
tail_pro_00.png … 08.png    individual Pro response traces
tail_pro_comparison.png     tm_mean bar chart: Pro vs Flash vs GPT-4o
```
