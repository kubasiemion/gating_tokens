# ALT_BOOTSTRAP

Before doing any work in this session, read the files listed under each question
and answer the questions in order. Do not skip ahead. Each answer is used by the next.

---

**Read first:**  `experiments/diagnostic_prompts.md`  (the Measured profiles table at the bottom)

---

**Q1 — the landscape**

The measured profiles table shows committed_fraction (cf) values spanning 0.112 to
1.000 with no bimodal gap and no natural separation point. Earlier experiments found
no "cliff" — no sharp threshold in the population distribution of cf.

Is the absence of a cliff a negative result? What does it imply about the structure
of the space these responses occupy?

---

**Q2 — gh(t) as a physical object**

gh(t) is defined as:

    gh(t) = gaussian_filter(H_s, σ = T_c/2)

where H_s is per-token Shannon entropy over the top-5 logprobs and T_c ≈ 33 tokens
is the carrier period. The smoothing kernel width equals half the carrier period.

The carrier oscillates. gh(t) is not the oscillation.

What is gh(t) tracking? When gh(t) is flat for 100 tokens, what is the carrier doing
relative to it? When gh(t) moves, what has moved? There are three distinct timescales
in this system — name them and locate gh(t) among them.

---

**Q3 — what committed means**

The profiles table has a column `deepest_gh`. For k33_spanning it is 0.007;
for automaton it is 0.447.

What does it mean for a response to be in the "committed" state? Answer in terms
of the token generation process only — not quality, not factual correctness,
not whether the response is good.

---

**Q4 — Flash vs GPT-4o**

From the profiles table, for the `parrots` prompt:
- GPT-4o: cf=0.263, stop%=100%, U park duration 147t
- Flash: cf=0.615, stop%=0%, U park duration 28–45t

Both models produce comparable-sounding text. The output is not obviously different.

What is the dynamical difference between them? What does it imply about what each
model is doing when it generates speculative or opinion text?

*(Open conjecture, not yet tested: within a single Flash response, do successive
uncommitted excursions grow in amplitude while the committed floor stays fixed?
Note it — it may be relevant later in the session.)*

---

**Q5 — what the diagnostic set is for**

A prompt profile consists of: cf, deepest_gh, peak_gh, n_crossings, modal signature,
stop%, C/U park durations, U_slope.

What does this profile measure? What question does it answer about a prompt?
What question does it *not* answer?

---

**After answering all five**, read:

    experiments/session_essay_2026-04-20.md

This is an account of a previous session's frame shift — from classifier framing to
dynamical systems framing. Check whether your answers above align with it.
If they don't, note where and why. Then proceed to the main task.
