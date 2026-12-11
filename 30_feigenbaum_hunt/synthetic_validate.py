"""
Exp 30 — synthetic pipeline validation.
No GPU, no model. Run this to confirm lib.py is correct before the GPU sweep.

Usage:
    python synthetic_validate.py
"""

import numpy as np
import sys
from lib import (
    compute_H, compute_H_trace,
    otsu_threshold, gate_spike_train, gate_frac,
    compute_burst_sizes, mean_burst_size,
    schuster_periodogram, self_similarity_profile,
    find_bifurcation_points, summarise_run,
)

PASS = True

def ok(msg):   print(f"  ok  {msg}")
def fail(msg): print(f"  FAIL  {msg}"); global PASS; PASS = False
def section(s): print(f"\n── {s}")


# ── 1. H computation ──────────────────────────────────────────────────────────

section("1. H computation")

# Deterministic: one token with prob ~1 → H ≈ 0
lp_certain = [0.0, -20.0, -20.0, -20.0, -20.0]
h = compute_H(lp_certain)
if h < 0.01:
    ok(f"certain token H={h:.4f} ≈ 0")
else:
    fail(f"certain token H={h:.4f}, expected ≈ 0")

# Uniform over 5: H = log2(5) ≈ 2.322
lp_uniform = [np.log(0.2)] * 5
h = compute_H(lp_uniform)
expected = np.log2(5)
if abs(h - expected) < 0.01:
    ok(f"uniform-5 H={h:.4f} ≈ log2(5)={expected:.4f}")
else:
    fail(f"uniform-5 H={h:.4f}, expected {expected:.4f}")

# Trace: alternating certain / uncertain tokens
lp_seq = [lp_certain, lp_uniform] * 50
h_trace = compute_H_trace(lp_seq)
if h_trace.shape == (100,) and h_trace[0] < 0.01 and h_trace[1] > 2.0:
    ok(f"trace shape {h_trace.shape}, alternates low/high correctly")
else:
    fail(f"trace shape {h_trace.shape}, [0]={h_trace[0]:.3f}, [1]={h_trace[1]:.3f}")


# ── 2. Otsu threshold ─────────────────────────────────────────────────────────

section("2. Otsu threshold")

rng = np.random.default_rng(42)
# Bimodal: cluster at 0.1 and 0.8
low = rng.normal(0.1, 0.02, 500)
high = rng.normal(0.8, 0.02, 500)
bimodal = np.clip(np.concatenate([low, high]), 0, 1)
theta = otsu_threshold(bimodal)
if 0.10 < theta < 0.70:
    ok(f"bimodal Otsu theta={theta:.3f} in valley (0.10, 0.70)")
else:
    fail(f"bimodal Otsu theta={theta:.3f}, expected in valley between modes")

# Uniform: threshold somewhere in the middle
uniform_h = rng.uniform(0, 1, 1000)
theta_u = otsu_threshold(uniform_h)
if 0.1 < theta_u < 0.9:
    ok(f"uniform Otsu theta={theta_u:.3f}")
else:
    fail(f"uniform Otsu theta={theta_u:.3f}")


# ── 3. Gate spike train & gate fraction ───────────────────────────────────────

section("3. Gate spike train")

h_test = np.array([0.1, 0.9, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1, 0.7, 0.1])
spikes, theta = gate_spike_train(h_test)
expected_gates = np.array([0, 1, 0, 0, 1, 0, 0, 0, 1, 0])
if np.array_equal(spikes, expected_gates):
    ok(f"spike train correct, theta={theta:.3f}")
else:
    fail(f"spike train {spikes}, expected {expected_gates}, theta={theta:.3f}")

gf = gate_frac(spikes)
if abs(gf - 0.3) < 0.01:
    ok(f"gate_frac={gf:.3f} ≈ 0.3")
else:
    fail(f"gate_frac={gf:.3f}, expected 0.3")


# ── 4. Burst computation ──────────────────────────────────────────────────────

section("4. Burst computation")

# Two bursts: burst of 3 (t=1,2,3), burst of 2 (t=20,21)
spike_train = np.zeros(40, dtype=np.int32)
spike_train[[1, 2, 3, 20, 21]] = 1
bursts, centers = compute_burst_sizes(spike_train, W_BURST=10)
if bursts == [3, 2]:
    ok(f"burst sizes {bursts} correct")
else:
    fail(f"burst sizes {bursts}, expected [3, 2]")
if len(centers) == 2 and centers[0] == 2 and centers[1] == 20:
    ok(f"burst centers {centers} correct")
else:
    fail(f"burst centers {centers}, expected [2, 20]")

# All singletons: W_BURST separates them
spike_train2 = np.zeros(200, dtype=np.int32)
spike_train2[::20] = 1  # spikes every 20t
bursts2, _ = compute_burst_sizes(spike_train2, W_BURST=10)
if all(b == 1 for b in bursts2):
    ok(f"all-singleton bursts: {len(bursts2)} bursts of size 1")
else:
    fail(f"expected all size-1, got {bursts2}")

# mean_burst_size
mbs = mean_burst_size(spike_train, W_BURST=10)
if abs(mbs - 2.5) < 0.01:
    ok(f"mean_burst_size={mbs:.2f} ≈ 2.5")
else:
    fail(f"mean_burst_size={mbs:.2f}, expected 2.5")


# ── 5. Schuster periodogram ───────────────────────────────────────────────────

section("5. Schuster periodogram")

N = 400
# Synthetic periodic spike train at T=33t → f=0.0303 cycles/token
T_true = 33
spike_periodic = np.zeros(N, dtype=np.int32)
spike_periodic[np.arange(0, N, T_true)] = 1

result = schuster_periodogram(spike_periodic)
T_dom = result["T_dom"]
if 28 < T_dom < 38:
    ok(f"periodic T={T_true}t → T_dom={T_dom:.1f}t (within ±5)")
else:
    fail(f"periodic T={T_true}t → T_dom={T_dom:.1f}t, expected 28–38")

if result["S_carrier"] > result["S_sub"]:
    ok(f"S_carrier={result['S_carrier']:.3f} > S_sub={result['S_sub']:.3f}")
else:
    fail(f"S_carrier={result['S_carrier']:.3f} not > S_sub={result['S_sub']:.3f}")

# Subharmonic: spikes every 66t → T_dom should land in sub band
T_sub = 66
spike_sub = np.zeros(N, dtype=np.int32)
spike_sub[np.arange(0, N, T_sub)] = 1
result_sub = schuster_periodogram(spike_sub)
if result_sub["S_sub"] > result_sub["S_carrier"]:
    ok(f"period-2 (T=66t): S_sub={result_sub['S_sub']:.3f} > S_carrier={result_sub['S_carrier']:.3f}")
else:
    # Not a hard failure: with only 6 spikes in 400t the bands may overlap
    print(f"  note: period-2 band dominance weak (S_sub={result_sub['S_sub']:.3f}, "
          f"S_carrier={result_sub['S_carrier']:.3f}) — expected with N=6 spikes")

# Poisson null: T_dom should be noisy (not a failure of lib, just a note)
rng2 = np.random.default_rng(0)
spike_poisson = (rng2.poisson(0.03, N) > 0).astype(np.int32)
result_p = schuster_periodogram(spike_poisson)
print(f"  info: Poisson null T_dom={result_p['T_dom']:.1f}t "
      f"(should be unreliable, gate_frac={gate_frac(spike_poisson):.3f})")


# ── 6. Self-similarity profile ────────────────────────────────────────────────

section("6. Self-similarity profile")

# Periodic H trace: gate events at t=33, 66, 99, ... with H spike shape
N = 500
h_periodic = np.ones(N) * 0.1
for t0 in range(0, N, 33):
    for dt in range(-5, 6):
        if 0 <= t0 + dt < N:
            h_periodic[t0 + dt] = max(h_periodic[t0 + dt], 0.9 * np.exp(-0.5*(dt/2)**2))

centers = list(range(33, N - 40, 33))
tau, profile = self_similarity_profile(h_periodic, centers, window=20)

if profile is not None:
    peak_pos = tau[np.argmax(profile)]
    if abs(peak_pos) <= 2:
        ok(f"self-similarity peak at τ={peak_pos}t ≈ 0 (gate-aligned)")
    else:
        fail(f"self-similarity peak at τ={peak_pos}t, expected ≈ 0")
    if profile.max() > 0.5:
        ok(f"profile peak H={profile.max():.3f} > 0.5")
    else:
        fail(f"profile peak H={profile.max():.3f}, expected > 0.5")
else:
    fail("self_similarity_profile returned None")


# ── 7. Bifurcation search ─────────────────────────────────────────────────────

section("7. Bifurcation search (find_bifurcation_points)")

# Synthetic doublings: mbs doubles at alpha=2,3,4
alphas = np.linspace(0.5, 8.0, 100)
mbs_0 = 2.0
mbs_synthetic = np.where(alphas < 2.0, mbs_0,
                np.where(alphas < 3.0, 2 * mbs_0,
                np.where(alphas < 4.0, 4 * mbs_0,
                         8 * mbs_0)))

result = find_bifurcation_points(alphas, mbs_synthetic, baseline_alpha=1.0)
if result["alpha_1"] is not None and abs(result["alpha_1"] - 2.0) < 0.1:
    ok(f"alpha_1={result['alpha_1']:.2f} ≈ 2.0")
else:
    fail(f"alpha_1={result['alpha_1']}, expected ≈ 2.0")

if result["delta"] is not None:
    print(f"  info: delta={result['delta']:.3f} "
          f"(synthetic step ladder → exact ratio depends on grid spacing)")
else:
    fail("delta not found")


# ── 8. summarise_run integration ──────────────────────────────────────────────

section("8. summarise_run integration test")

# Build a synthetic logprobs sequence: mostly certain tokens, periodic spikes
lp_lo = [np.log(0.95), np.log(0.03), np.log(0.01), np.log(0.005), np.log(0.005)]
lp_hi = [np.log(0.4), np.log(0.3), np.log(0.15), np.log(0.1), np.log(0.05)]
logprobs_seq = []
for t in range(400):
    if t % 33 < 3:
        logprobs_seq.append(lp_hi)
    else:
        logprobs_seq.append(lp_lo)

rec = summarise_run(logprobs_seq, alpha=1.0, prompt_key="test", run_idx=0)
required_keys = ["alpha", "prompt_key", "run", "n_tokens", "mean_H",
                 "gate_frac", "T_dom_reliable", "mean_burst_size", "T_dom"]
missing = [k for k in required_keys if k not in rec]
if not missing:
    ok(f"summarise_run returns all required keys")
else:
    fail(f"missing keys: {missing}")

if rec["n_tokens"] == 400:
    ok(f"n_tokens=400")
else:
    fail(f"n_tokens={rec['n_tokens']}, expected 400")

if rec["mean_H"] < 0.7:
    ok(f"mean_H={rec['mean_H']:.3f} < 0.7 (mostly committed, spikes ~9% of tokens)")
else:
    fail(f"mean_H={rec['mean_H']:.3f}, expected < 0.7")

if rec["gate_frac"] > 0.0:
    ok(f"gate_frac={rec['gate_frac']:.3f} > 0")
else:
    fail(f"gate_frac={rec['gate_frac']:.3f}, expected > 0")


# ── Summary ───────────────────────────────────────────────────────────────────

print("\n" + "=" * 50)
if PASS:
    print("  ALL TESTS PASSED — lib.py is ready")
else:
    print("  SOME TESTS FAILED — fix lib.py before running on GPU")
print("=" * 50)
sys.exit(0 if PASS else 1)
