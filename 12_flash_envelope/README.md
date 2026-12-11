# 12_flash_envelope — Flash uncommitted excursion amplitude growth

*Started 2026-04-20*

---

## Conjecture

Within a single Flash response, successive uncommitted excursions grow in amplitude
while the committed floor stays fixed.

Stated precisely: for a given run, let U_1, U_2, ... U_k be the uncommitted park
events in order. The conjecture predicts:

    mean_gh(U_i) < mean_gh(U_{i+1})   for all i

while:

    min_gh(C_j) ≈ const               across all committed parks C_j

If true: Flash is a forced oscillator whose control authority degrades with each
maneuver. The committed attractor depth is constant; the uncommitted excursion
amplitude grows. The response ends (at the token budget, not at a natural stop)
before the oscillation stabilises.

If false, or mixed: the fly-by-wire image is still valid but the envelope is
stationary — the excursions are bounded and reproducible, not accumulating.

---

## Data source

`experiments/diagnostic/raw_flash/` — 8 runs × 13 prompts = 104 Flash responses.

Only runs with ≥ 2 U park events are informative. Expected to be sparse: Flash
commits to most prompts. Candidate prompts: parrots, automaton, riemann_dnn,
godel_gradient, algebraic_numbers.

---

## Metrics

Per run (if ≥2 U parks):
- U-park mean_gh sequence
- monotone_increasing: bool
- amplitude_slope: linear fit slope over U-park index
- committed floor: min mean_gh across all C parks

Per prompt:
- n_runs_with_2plus_U: how many runs are informative
- mono_rate: fraction of informative runs showing monotone increase
- mean_amplitude_slope
- committed_floor_sd: stability of committed attractor across parks

---

## Null hypothesis

U-park mean_gh values within a run are exchangeable (no ordering trend).
Reject if mono_rate > 0.7 across informative runs with n ≥ 5.
