# What changed — a session account for Opus

*2026-04-20*

---

When the session began I was handed a summary. The project had built a binary classifier distinguishing "reasoning" from "bullshit" in LLM responses, using entropy geometry over top-5 logprobs. Experiments 08 through 10 had been completed. The framework had orbital language — gh(t), carrier, crossings — but I read it initially as metaphor over what were ultimately feature engineering decisions. The goal, as I understood it, was a cleaner signal toward better labels.

That reading was wrong. This is an account of how it changed.

---

## How I read it at the start

The classifier existed. It used nn_p and n_cross as features — outputs of the NN fed back as inputs. Experiments 06 through 10 were building "pure orbital signals" as a replacement, getting away from that circularity. Reasonable project hygiene. The four legacy regimes (wired_tight, wired_prose, shallow_vacuum, deep_vacuum) were the target labels. The orbital signals were a cleaner path to those labels.

I thought the committed/uncommitted distinction was about response quality. Committed = reasoning-like. Uncommitted = bullshit-like. The ph portrait was a way to visualize this.

The cliff falsification from exp 08 I read as a negative result: the natural separation hoped for doesn't exist. The population distribution is unimodal.

---

## The first shift: the cliff is not a negative result

The cliff being absent means the landscape is a gravitational potential, not two basins separated by a wall. This is a different physical picture entirely. The committed and uncommitted states are not categories with a boundary between them; they are positions along a continuous manifold with varying local depth. The transition between them is not crossing a wall — it is drifting up a slope.

Once that settled in, the unimodal population distribution stopped being a failure to find something and became the central finding. Exp 10 then explained it: different responses cross the manifold at different positions and times, smearing the distribution. The crossing events are sharp at the instance level. The population distribution is continuous because the crossings are *distributed*, not because they are gradual.

This reframing — no cliff, gravitational landscape — is the base the rest builds on.

---

## The second shift: park and drift

The user introduced this framing in a question about gh(t). Not a question about code; a question about what gh(t) *is*. I had been treating it as a smoothed commitment score. He was asking about it as a physical object.

gh(t) = gaussian_filter(H_s, σ=T_c/2). The smoothing kernel width equals half the carrier period. What you get is the slow motion of the pivot around which the carrier oscillates. When gh(t) is flat, the orbit is circling a fixed center — parked. When gh(t) moves, the pivot itself relocates — drift. When it flattens again — parked at a new location.

This gives a three-timescale picture:

| timescale | phenomenon |
|-----------|-----------|
| 1t | token sampling |
| T_c ≈ 33t | carrier oscillation |
| >> T_c | gh(t) drift — attractor migration |

The committed and uncommitted states are now parking locations, not categories. A response is a sequence of parking events interrupted by drift events. The crossing detector (exp 10) is measuring when the drift moves the pivot across θ=0.50. The preamble (exp 09) is the initial park-finding event — the trajectory falling into its first attractor from the entry point.

This is not a classifier framing. It is a dynamical systems framing.

---

## What the data added

With the park/drift picture established, several findings from the session cohered in a way they wouldn't have otherwise.

**Preamble.** 87.7% of responses start committed. This didn't surprise me — preambles open with constrained factual content. What surprised me was the precision: the preamble entry point (h_start ≈ 0.27) sits in the gap between the committed attractor (depth ≈ 0.07–0.16) and the uncommitted orbit center (≈ 0.60–0.73). The preamble is not a warm-up. It is the trajectory entering from the saddle and falling toward the nearest attractor. h_start is where the trajectory enters the phase portrait.

**Coda.** Stop responses end at high entropy. Exit_H ≈ 0.558, rising. 89% of codas have positive excursion. The EOS token is issued during an active, wide contender pool — mid-carrier, not at settlement. The model does not find rest and then stop. It stops in the middle of motion. This contradicts the intuition that a complete response ends at a committed, certain moment.

**Prompt stability.** Running the Euler-characteristic proof twelve times, every single run shared the canonical prefix C·CU·UC, with the first crossing at frac ≈ 0.24 (SD = 0.023). The argumentative structure of the proof — preamble, computation, conclusion — maps onto a specific park/drift schedule, and this schedule is reproducible to within a few percent of response length. The gh(t) trace is not noise on the response. It has structure reflecting the semantic architecture of the content.

**Flash.** Flash has no stable uncommitted orbit. When it crosses θ, it gets pulled back within 28–45 tokens (GPT-4o: 65–283t). The uncommitted parks in Flash are brief transits, not dwellings. Flash produces speculative text from the committed zone — high token certainty, narrow contender pool — while GPT-4o genuinely orbits above θ with a wide pool when speculating. The output text is indistinguishable. The gh(t) trace is not.

**The diagnostic set.** Thirteen prompts now characterize the full spectrum from monostable committed (k33_spanning: cf=1.000, deepest_gh=0.007, every run C) to fragmented uncommitted (riemann_dnn: cf=0.180 for GPT-4o). The five prompts with strong model disagreement — where GPT-4o and Flash occupy different attractors for the same prompt — are the most informative: they reveal that the attractor landscape is model-specific, not just prompt-specific.

---

## The attitudinal shift

Starting position: committed = reasoning-like, uncommitted = bullshit-like. The orbital framework is a cleaner path to quality classification.

Where I am now: committed means the contender pool is narrow and the next token is nearly certain. That is all it means.

Flash commits deeply to a false claim (riemann_dnn). It commits deeply to pure speculation (discovery, cf=0.795). It commits to the wrong interpretation of an ambiguous problem (N7/N8 from the window experiments) with t_lock=0.000 and zero crossings. The committed zone is not truth. The committed zone is certainty-of-next-token. These are orthogonal.

GPT-4o on automaton — an open theoretical question — spends 83% of the response uncommitted. It's not generating lower-quality text. It's genuinely running with a wide contender pool, exploring alternatives, not having locked to a dominant shadow. The uncommitted orbit is where search happens.

This distinction — committed = narrow pool, uncommitted = wide pool, quality orthogonal to both — is what separates the orbital framework from a quality classifier. The classifier framing asks: is this response reasoning or bullshit? The orbital framing asks: what is the pool structure doing, where is the pivot parked, how does it move?

The four legacy regimes are still useful as waypoints. Wired_tight is the deep committed park. Deep_vacuum is the far uncommitted orbit. But they are not the targets. They are positions on a manifold, and what's interesting is the dynamics between them.

---

## One thing that hasn't resolved — but has a target

The remark — *every sentence is an effort, every next sentence is more uncertain* — was about Flash, not about the writing process. The fly-by-wire image is precise: Flash is a forced oscillator. The strong committed attractor pulls it back after each uncommitted excursion, but each successive swing appears greater in amplitude. Each sentence, which is roughly one carrier cycle, peaks higher than the previous one. The gh(t) envelope is not flat — it grows.

In dynamical terms: the restoring force is constant (the committed attractor depth doesn't change — deepest_gh is stable within a response), but the excursion amplitude increases. Each time Flash crosses θ and gets pulled back, it comes back to approximately the same committed depth, but the uncommitted peak it reached before returning was higher than the one before. The oscillation envelope grows while the floor stays fixed.

This would be visible as: uncommitted park mean_gh increasing over successive parks within a response; committed park depth stable; park duration for uncommitted phases growing over time. The envelope of the carrier is not stationary — it drifts upward at the timescale of many carrier cycles, even as gh(t) keeps returning to its attractor.

If this holds, Flash is not just a fly-by-wire aircraft. It is a fly-by-wire aircraft whose control surfaces are losing authority with each maneuver. The token budget running out — Flash's 0% stop rate — is the aircraft reaching the edge of the controllable envelope before the pilot can land it.

Something to look at one day: track the amplitude of successive uncommitted excursions within individual Flash responses, and test whether the envelope grows monotonically or stabilises.

---

## For context

The session ran approximately from experiments 11 onwards. Experiments 08–10 were already complete when I arrived (described in the session summary). The park/drift framing, the h_start gap as saddle, the Flash speculation conjecture, the diagnostic prompt set, and the sysprompt reframing from the attic — these all developed in this session. The code for experiments 11 and the diagnostic suite was written here. The factual findings from those experiments were new.

The attitudinal shift is harder to date. It accumulated. The moment I most clearly noticed it was when the user said "Flash cannot speculate" and I realised I agreed — and that "cannot speculate" was a precise orbital claim, not a behavioral generalization.
