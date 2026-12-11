# Window experiments

**Theoretical frame:** An LLM operates as a sliding window that detects constructive
interference between simultaneously active constraint sub-systems. These constraints are
shadows of meaning projected into token space from multiple independent sources in the
training corpus. "Reasoning" is high coherence of those shadows; "bullshit" is their
incoherence.

The classifier measures this interference via entropy geometry. These experiments
probe the structure of that interference empirically.

---

## Experiments

| # | Name | Conjecture | Status |
|---|------|-----------|--------|
| 01 | [onset](01_onset/) | There is a minimum window below which interference is not measurable; onset time differs by prompt type | **falsified** — signal flat from W=10; interference is local, not accumulative |
| 02 | [crosslingual](02_crosslingual/) | h_start gap is preserved across languages — interference is in the shadow structure, not the token surface | **confirmed at full-response level; h_start gap language-dependent** — mean_H ordering invariant across EN/FR/DE; opening commitment varies by rhetorical convention (FR opens with declarative preamble, DE moderate, EN immediate). GPT-4o cross-check (2026-04-10) confirms preamble is in the French mathematical Language, not Gemini-specific. Interpretation closed. |
| 03 | [prompt_perturbation](03_prompt_perturbation/) | Small prompt rephrasing shifts the phase relationship between activated sub-systems and can flip classifier scores | **confirmed (asymmetric)** — constraint helps iff problem has single dominant shadow; multi-shadow problems degraded by constraint |
| 04 | [shadow_structure](04_shadow_structure/) | Constraint effect direction depends on shadow count: positive for single-shadow (primes), negative for multi-shadow (natural selection) | **partially falsified** — primes confirmed; natsel neutral not negative. Revised: mid-chain constraints hurt, entry-point constraints don't |
| 05 | [n78](05_n78/) | N7/N8 limit: oscillation-then-resolution pattern under framing and language perturbation; t_lock measures search phase length | **done** — classifier ≠ correctness; Gemini Flash distillation locks onto wrong shadow (log base change) with high confidence; GPT-4o searches correctly but slower |

---

*Each experiment: conjecture stated before running. Results appended after. Refinements
increment the readme — we keep the reasoning trail.*
