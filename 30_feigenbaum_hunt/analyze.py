"""
Exp 30 — analysis and plotting.
Reads results.jsonl (Phase 1) or checkpoint_results.jsonl (Phase 2).
Runs on CPU anywhere.

Usage:
    python analyze.py                  # Phase 1: α sweep analysis
    python analyze.py --phase2         # Phase 2: percolation transition
    python analyze.py --plot           # generate matplotlib figures
"""

import argparse
import json
import sys

import numpy as np

from lib import find_bifurcation_points, self_similarity_profile, compute_H_trace

# ── Pre-registered δ acceptance band ─────────────────────────────────────────
# Registered before any sweep data is collected. Do NOT modify after data exists.
#
# Feigenbaum constant: δ = 4.669201...
# Acceptance band: [3.0, 7.0] — generous for a 2-pass ratio estimate from a
# global gain sweep (not per-head), but not open-ended.
# Outside [3.0, 7.0]: cascade is not consistent with period-doubling universality.
# Report the measured value regardless; do not adjust the band post-hoc.
DELTA_FEIGENBAUM = 4.669
DELTA_LO = 3.0
DELTA_HI = 7.0

# ── Load results ──────────────────────────────────────────────────────────────

def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ── Phase 1 analysis ──────────────────────────────────────────────────────────

def analyze_phase1(records, plot=False):
    prompt_keys = sorted(set(r["prompt_key"] for r in records))
    print(f"\nPhase 1 — {len(records)} records, prompts: {prompt_keys}\n")

    for pk in prompt_keys:
        recs = [r for r in records if r["prompt_key"] == pk]
        alphas_seen = sorted(set(r["alpha"] for r in recs))

        print(f"── Prompt: {pk} ({len(recs)} records, {len(alphas_seen)} α values)")

        # Aggregate: median over runs per alpha
        alpha_vals, mbs_vals, gf_vals, T_dom_vals = [], [], [], []
        for alpha in alphas_seen:
            runs = [r for r in recs if r["alpha"] == alpha]
            reliable = [r for r in runs if r.get("T_dom_reliable", False)]
            alpha_vals.append(alpha)
            mbs_vals.append(float(np.median([r["mean_burst_size"] for r in runs])))
            gf_vals.append(float(np.median([r["gate_frac"] for r in runs])))
            # Only use T_dom from runs that passed the gate_frac guard
            tdm = [r["T_dom"] for r in reliable if r["T_dom"] is not None]
            T_dom_vals.append(float(np.median(tdm)) if tdm else float("nan"))

        # Find bifurcation points
        bif = find_bifurcation_points(alpha_vals, mbs_vals, baseline_alpha=1.0)
        print(f"  baseline mbs_0 = {bif.get('mbs_0', 'n/a'):.2f}")
        print(f"  α_1 (2× mbs) = {bif['alpha_1']}")
        print(f"  α_2 (4× mbs) = {bif['alpha_2']}")
        print(f"  α_3 (8× mbs) = {bif['alpha_3']}")
        if bif["delta"] is not None:
            d = bif["delta"]
            in_band = DELTA_LO <= d <= DELTA_HI
            band_str = "IN BAND" if in_band else "OUTSIDE BAND"
            print(f"  δ = {d:.3f}   (Feigenbaum = {DELTA_FEIGENBAUM}, "
                  f"band [{DELTA_LO}, {DELTA_HI}]: {band_str})")
            if not in_band:
                print(f"  → cascade is NOT consistent with period-doubling universality")
        else:
            print(f"  δ = not yet computable (need 3 doublings)")

        # DC collapse check: where S_dc dominates
        for r in sorted(recs, key=lambda x: x["alpha"])[-5:]:
            if r["reliable"]:
                print(f"    α={r['alpha']:.2f} S_dc={r['S_dc']:.2f} "
                      f"S_carrier={r['S_carrier']:.2f} mbs={r['mean_burst_size']:.1f}")

        if plot:
            _plot_phase1(pk, alpha_vals, mbs_vals, gf_vals, T_dom_vals, bif)

        print()

    return alpha_vals, mbs_vals


def _plot_phase1(pk, alphas, mbs, gf, T_dom, bif):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not available — skipping plots)")
        return

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(alphas, mbs, "o-", color="steelblue")
    axes[0].set_ylabel("mean burst size")
    axes[0].set_title(f"Exp 30 Phase 1 — {pk}")
    for key, mult in [("alpha_1", 2), ("alpha_2", 4), ("alpha_3", 8)]:
        if bif[key] is not None:
            axes[0].axvline(bif[key], color="red", linestyle="--", alpha=0.6,
                            label=f"{key}={bif[key]:.2f} ({mult}×)")
    axes[0].legend(fontsize=8)

    axes[1].plot(alphas, T_dom, "o-", color="darkorange")
    axes[1].axhline(33, color="gray", linestyle=":", label="T=33t carrier")
    axes[1].axhline(66, color="gray", linestyle="-.", label="T=66t period-2")
    axes[1].set_ylabel("T_dom (tokens)")
    axes[1].legend(fontsize=8)

    axes[2].plot(alphas, gf, "o-", color="seagreen")
    axes[2].axhline(0.05, color="red", linestyle="--", alpha=0.5,
                    label="reliability threshold")
    axes[2].set_ylabel("gate_frac")
    axes[2].set_xlabel("α (attention gain)")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    fname = f"phase1_{pk}.png"
    plt.savefig(fname, dpi=150)
    print(f"  saved {fname}")
    plt.close()


# ── Phase 2 analysis ──────────────────────────────────────────────────────────

def load_loss_data(path="loss_data.json"):
    try:
        with open(path) as f:
            return {int(k): float(v) for k, v in json.load(f).items()}
    except FileNotFoundError:
        return {}


def kink_test(loss_data, s_c):
    """
    Test whether the CE loss curve has a kink (inflection in the second derivative)
    at the same step as the percolation transition s_c.

    A sharp percolation event should appear as a sudden change in the loss
    decay rate — the second derivative of loss vs log(step) peaks at s_c.
    A smooth crossover would show no localized peak.

    Returns: step of maximum |d²loss/d(log_step)²|, and distance to s_c.
    """
    if not loss_data or s_c is None:
        return None, None

    steps = sorted(loss_data.keys())
    if len(steps) < 4:
        return None, None

    log_steps = np.array([np.log10(s + 1) for s in steps])
    losses = np.array([loss_data[s] for s in steps])

    # Smooth with a 3-point moving average to reduce checkpoint noise
    if len(losses) >= 3:
        losses_smooth = np.convolve(losses, np.ones(3) / 3, mode="valid")
        log_smooth = log_steps[1:-1]
    else:
        losses_smooth, log_smooth = losses, log_steps

    # Second derivative via finite differences on log scale
    if len(losses_smooth) < 3:
        return None, None
    d2 = np.diff(np.diff(losses_smooth))
    log_d2 = log_smooth[1:-1]
    steps_d2 = [steps[i + 2] for i in range(len(d2))]

    kink_idx = np.argmax(np.abs(d2))
    kink_step = steps_d2[kink_idx]
    kink_magnitude = float(np.abs(d2[kink_idx]))

    # Distance between kink and s_c in log(step) space
    dist = abs(np.log10(kink_step + 1) - np.log10(s_c + 1))

    return kink_step, dist, kink_magnitude


def analyze_phase2(records, plot=False):
    print(f"\nPhase 2 — percolation transition analysis")
    print(f"{len(records)} records\n")

    loss_data = load_loss_data()
    if loss_data:
        print(f"CE loss data: {len(loss_data)} checkpoints loaded from loss_data.json")
    else:
        print("CE loss data: not found (run phase2_checkpoints.py to generate)")

    prompt_keys = sorted(set(r["prompt_key"] for r in records))

    for pk in prompt_keys:
        recs = sorted([r for r in records if r["prompt_key"] == pk],
                      key=lambda x: x["training_step"])
        steps = sorted(set(r["training_step"] for r in recs))

        print(f"── Prompt: {pk} ({len(steps)} checkpoints)")

        step_vals, T_dom_vals, mbs_vals, gf_vals = [], [], [], []
        for step in steps:
            runs = [r for r in recs if r["training_step"] == step]
            reliable = [r for r in runs if r["reliable"]]
            step_vals.append(step)
            mbs_vals.append(float(np.median([r["mean_burst_size"] for r in runs])))
            gf_vals.append(float(np.median([r["gate_frac"] for r in runs])))
            tdm = [r["T_dom"] for r in reliable if not np.isnan(r["T_dom"])]
            T_dom_vals.append(float(np.median(tdm)) if tdm else float("nan"))

        # Find percolation transition: first step with T_dom in carrier band [28, 40]
        carrier_steps = [(s, t) for s, t in zip(step_vals, T_dom_vals)
                         if not np.isnan(t) and 28 < t < 40]
        s_c = None
        if carrier_steps:
            s_c = carrier_steps[0][0]
            T_c = carrier_steps[0][1]
            print(f"  Percolation threshold s_c ≈ step {s_c} (T_dom={T_c:.1f}t)")
        else:
            print(f"  Percolation threshold: not yet visible")

        # Kink test: does the CE loss curve have an inflection at s_c?
        if loss_data and s_c is not None:
            result = kink_test(loss_data, s_c)
            if result[0] is not None:
                kink_step, dist, kink_mag = result
                print(f"\n  Kink test (CE loss vs log step):")
                print(f"    Max |d²loss/d(log_step)²| at step {kink_step} "
                      f"(magnitude={kink_mag:.4f})")
                print(f"    Distance from s_c in log(step): {dist:.2f} decades")
                if dist < 0.5:
                    print(f"    PASS: kink coincides with percolation threshold "
                          f"(< 0.5 decades)")
                    print(f"    → loss can't drop below s_c supports 'fixed point at "
                          f"threshold'")
                else:
                    print(f"    FAIL: kink at step {kink_step} is {dist:.2f} decades "
                          f"from s_c={s_c}")
                    print(f"    → loss curve does not show a kink at the percolation "
                          f"threshold; 'near' not 'exactly at' is the better claim")

        # Print the full progression
        print(f"  {'step':>8}  {'T_dom':>8}  {'gate_frac':>10}  {'mbs':>6}")
        for s, t, g, m in zip(step_vals, T_dom_vals, gf_vals, mbs_vals):
            t_str = f"{t:.1f}" if not np.isnan(t) else "  nan"
            flag = " ← percolation" if carrier_steps and s == carrier_steps[0][0] else ""
            print(f"  {s:>8}  {t_str:>8}  {g:>10.3f}  {m:>6.2f}{flag}")

        # Sharpness: is the transition a step function?
        # Measure: number of steps between "no carrier" and "stable carrier"
        no_carrier = [s for s, t in zip(step_vals, T_dom_vals)
                      if np.isnan(t) or t < 20 or t > 80]
        has_carrier = [s for s, t in zip(step_vals, T_dom_vals)
                       if not np.isnan(t) and 28 < t < 40]
        if no_carrier and has_carrier:
            gap = np.log10(has_carrier[0] + 1) - np.log10(no_carrier[-1] + 1)
            print(f"\n  Transition sharpness: {gap:.2f} decades in log(step)")
            print(f"  (< 0.5 decades = sharp step; > 1.5 decades = gradual crossover)")

        if plot:
            _plot_phase2(pk, step_vals, T_dom_vals, gf_vals, carrier_steps)
        print()


def _plot_phase2(pk, steps, T_dom, gf, carrier_steps):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not available — skipping plots)")
        return

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    steps_log = [np.log10(s + 1) for s in steps]
    T_clean = [t if not np.isnan(t) else 0 for t in T_dom]

    axes[0].plot(steps_log, T_clean, "o-", color="steelblue")
    axes[0].axhline(33, color="gray", linestyle=":", label="T=33t carrier")
    axes[0].axhline(66, color="gray", linestyle="-.", label="T=66t period-2")
    if carrier_steps:
        axes[0].axvline(np.log10(carrier_steps[0][0] + 1), color="red",
                        linestyle="--", label=f"s_c={carrier_steps[0][0]}")
    axes[0].set_ylabel("T_dom (tokens)")
    axes[0].set_title(f"Exp 30 Phase 2 — percolation transition — {pk}")
    axes[0].legend(fontsize=8)
    axes[0].set_xticks(steps_log[::3])
    axes[0].set_xticklabels([str(steps[i]) for i in range(0, len(steps), 3)],
                             rotation=45, fontsize=7)

    axes[1].plot(steps_log, gf, "o-", color="seagreen")
    axes[1].axhline(0.05, color="red", linestyle="--", alpha=0.5,
                    label="reliability threshold")
    axes[1].set_ylabel("gate_frac")
    axes[1].set_xlabel("training step")
    axes[1].legend(fontsize=8)
    axes[1].set_xticks(steps_log[::3])
    axes[1].set_xticklabels([str(steps[i]) for i in range(0, len(steps), 3)],
                             rotation=45, fontsize=7)

    plt.tight_layout()
    fname = f"phase2_{pk}.png"
    plt.savefig(fname, dpi=150)
    print(f"  saved {fname}")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    if args.phase2:
        path = "checkpoint_results.jsonl"
    else:
        path = "results.jsonl"

    try:
        records = load_jsonl(path)
    except FileNotFoundError:
        print(f"No data yet at {path}. Run the sweep first.")
        sys.exit(1)

    if not records:
        print(f"{path} is empty.")
        sys.exit(1)

    if args.phase2:
        analyze_phase2(records, plot=args.plot)
    else:
        analyze_phase1(records, plot=args.plot)


if __name__ == "__main__":
    main()
