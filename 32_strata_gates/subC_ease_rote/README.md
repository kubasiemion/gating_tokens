# Sub-experiment C — Ease/Rote Trajectory Classification

**Status:** Partial results 2026-06-09. 15/28 probes complete. 13 probes pending.  
**Parent:** Exp 32 — Strata and Gates  
**Scripts:** `../pythia_ease_vs_rote.py`, `../pythia_ease_rote_trajectory.py`  
**Results:** `../results/ease_vs_rote.json`, `../results/ease_rote_trajectory.jsonl`

---

## Origin

Sub-experiment B (Pythia training dynamics) found an unexpected signal in per-probe
late-training H[t] trajectories. Some probes showed mean_h *rising* from step4000 to
step143000 (ease: model holds more options open as training finishes); others showed
mean_h *falling* (rote: model converges to one canonical form). The distinction was
invisible under regime-level aggregation.

The cross-prompt test (`pythia_ease_vs_rote.py`) tried to recover this axis by labelling
prompts "rote" (State X formally) vs "ease" (Explain the intuition behind X) and comparing
step143000 mean_h across 14 content areas. It failed: 9/14 pairs were inverted relative
to the framing labels. The mechanism: framing doesn't predict mode — training distribution
does. Whether a formal prompt is rote or open depends on whether the formal space has one
dominant representation or many. Whether an intuitive prompt is open or stereotyped depends
on whether there is a canonical pedagogical narrative in the corpus.

This sub-experiment applies the trajectory method (the method that *found* the signal)
to the same 28 probes from the cross-prompt test, using late-training Δmean_h as the
classifier rather than framing labels.

---

## Method

**Model:** Pythia-70M, local checkpoints at:
`../checkpoints/pythia-70m/step{0,64,256,1000,4000,143000}/`

**Probes:** 28 prompts — 14 content areas × 2 formulations (rote/ease label from
cross-prompt test). Content areas: ftc, primes, pythagoras, newton, recursion,
french_rev, nat_sel, periodic, cogito, sinx, passive, supply_demand, bigo, clt.

**Trajectory classification** (Δ = mean_h[step143000] − mean_h[step4000]):
- ease: Δ > +0.03 (model holds more options open late in training)
- rote: Δ < −0.05 (model converges to a template)
- stable: otherwise

**Self-generation:** each checkpoint generates its own completions (greedy, 100 tokens),
not teacher-forced on step143000 output. This measures the checkpoint's own uncertainty,
not its agreement with the final model.

---

## Pre-registered predictions

Stated before any trajectory run. Do not edit.

**PE1.** The three confirming pairs from the cross-prompt test (nat_sel, sinx, passive)
show trajectory-consistent labeling: the "ease"-labeled probe has an ease or stable
trajectory; the "rote"-labeled probe has a rote or stable trajectory.

**PE2.** At least 4 of the 9 violating pairs (rote_h > ease_h in cross-prompt test)
show inverted trajectories: the "rote"-labeled probe has a flat-high or ease trajectory,
explaining why its step143000 mean_h was elevated.

**PE3a.** FTC "formal statement" has a flat-high trajectory (not rote) — no single
canonical formal statement dominates training.

**PE3b.** FTC "intuition" has a rote trajectory — the pedagogical explanation is
stereotyped.

**PE4.** Trajectory class agreement within content areas > 50%: for a given content_id,
both probes land in the same trajectory class more than half the time. This would confirm
that content determines mode, not framing.

---

## Results (partial — 15/28 probes, 2026-06-09)

Probes completed: ftc, primes, pythagoras, newton, recursion, french_rev, nat_sel,
periodic (rote only). Missing: cogito, sinx, passive, supply_demand, bigo, clt,
periodic (ease).

```
content       lbl    s4k_h   s143k_h      Δ    traj      match?
ftc           rote   0.665    0.601   −0.064   rote        ✓
ftc           ease   0.361    0.262   −0.099   rote        ✗
primes        rote   0.271    0.596   +0.324   ease        ✗
primes        ease   0.495    0.514   +0.019   stable      ✓
pythagoras    rote   0.610    0.356   −0.254   rote        ✓
pythagoras    ease   0.341    0.263   −0.078   rote        ✗
newton        rote   0.520    0.516   −0.003   stable      ✓
newton        ease   0.286    0.304   +0.019   stable      ✓
recursion     rote   0.441    0.618   +0.177   ease        ✗
recursion     ease   0.672    0.333   −0.339   rote        ✗
french_rev    rote   0.590    0.531   −0.059   rote        ✓
french_rev    ease   0.317    0.429   +0.111   ease        ✓
nat_sel       rote   0.296    0.202   −0.094   rote        ✓
nat_sel       ease   0.339    0.472   +0.133   ease        ✓
periodic      rote   0.459    0.524   +0.066   ease        ✗
```

### Prediction verdicts (partial)

**PE1 — CONFIRMED.** nat_sel pair: rote Δ=−0.094, ease Δ=+0.133. Trajectory-consistent.
sinx and passive pending.

**PE2 — CONFIRMED at threshold (4/9).** Violating "rote" probes with non-rote trajectory:
primes (ease), newton (stable), recursion (ease), periodic (ease). Framing labelled these
as rote; training distribution disagrees.

**PE3a — FALSIFIED.** FTC formal Δ=−0.064 → rote. Pythia-70M has settled on one
canonical formulation of the FTC. Predicted flat-high (multiple valid representations);
the model did not find them.

**PE3b — CONFIRMED.** FTC intuition Δ=−0.099 → rote. Pedagogical narrative stereotyped.

**PE4 — FALSIFIED (3/7 complete pairs agree, well below 50%).** Content does not
systematically determine mode. Framing sometimes matters — nat_sel and french_rev both
show the "ease" probe correctly opening more space while the "rote" probe closes it.
The framing is predictive when content-formulation alignment happens to match training
distribution; it fails otherwise.

---

## Sharpest finding

**Recursion is fully inverted:**
- "Define recursion formally" → ease (Δ=+0.177). Many valid formal definitions; training
  holds them open late.
- "Explain the mental model" → rote (Δ=−0.339). The stack-frame / call-tree explanation
  is canonically dominant. Training crushes it to one form.

The "formal" prompt is the open one; the "intuitive" prompt is the stereotyped one.
This is the clearest single case where framing predicts the wrong trajectory — and the
wrong prediction is the more interesting finding.

---

## What the trajectory method establishes

The cross-prompt design (one checkpoint, framing labels) cannot recover ease/rote because
it doesn't know the training distribution. The trajectory method (multiple checkpoints,
read off Δmean_h) recovers it without labels, because it measures what training actually
does to the model's uncertainty over that content.

The correct operationalization: track mean_h across checkpoints for a fixed prompt. The
late-training trajectory is the ground truth. Framing labels are a proxy that works when
content-formulation alignment holds and fails when it doesn't.

---

## Next step

Run the 13 missing probes to complete the 28-probe set and finalize PE1, PE4 verdicts.
sinx and passive are the two remaining PE1 confirming pairs — their outcome determines
whether PE1 survives at full resolution.

```bash
cd classifier/experiments/32_strata_gates
python3 pythia_ease_rote_trajectory.py --resume-from step143000
```

The existing jsonl already has step143000 rows for 15 probes; the script appends without
overwriting. Check which probes are missing before running to confirm the 13 targets.
