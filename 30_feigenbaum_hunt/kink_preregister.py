"""
Exp 30 — Pre-registered kink prediction from Pythia-1B training loss.

Fetches the public W&B training loss for EleutherAI/pythia-1b (run 318z89xb),
computes d²(loss)/d(log_step)², finds the step of maximum curvature (the kink),
and saves it as a pre-registered prediction for s_c.

This runs BEFORE Phase 2 T_dom data exists. The kink step is the prediction;
Phase 2 will test whether the T_dom snap coincides with it.

Methodology:
  - loss curve in log(step) space
  - 5-point moving-average smooth before differencing (suppress checkpoint noise)
  - second finite difference on the smoothed curve
  - kink step = argmax |d²L/d(log s)²|

Output:
  pythia1b_loss.json           — full step→loss map (cache, avoid re-fetching)
  kink_prediction.json         — {kink_step, kink_magnitude, prediction_date}

Usage:
    python kink_preregister.py
    python kink_preregister.py --plot      # also save kink_plot.png
    python kink_preregister.py --no-fetch  # use cached pythia1b_loss.json
"""

import argparse
import json
import os
import sys
from datetime import date

import numpy as np


# ── W&B fetch ─────────────────────────────────────────────────────────────────

WANDB_RUN_ID = "318z89xb"   # Pythia-1b v2 bf16, rank-0, has train/lm_loss
WANDB_ENTITY = "eleutherai"
WANDB_PROJECT = "pythia"


def fetch_loss_from_wandb():
    """
    Fetch Pythia-1B train/lm_loss via W&B GraphQL + parquet.
    Returns {step: loss} dict, sorted by step.
    """
    import urllib.request, io
    import pandas as pd

    graphql_url = "https://api.wandb.ai/graphql"
    query = json.dumps({"query": f"""
    {{ project(entityName: "{WANDB_ENTITY}", name: "{WANDB_PROJECT}") {{
        run(name: "{WANDB_RUN_ID}") {{
            parquetHistory(liveKeys: ["train/lm_loss"]) {{
                parquetUrls
            }}
        }}
    }} }}
    """})
    req = urllib.request.Request(
        graphql_url, data=query.encode(),
        headers={"Content-Type": "application/json"}
    )
    resp = urllib.request.urlopen(req, timeout=30)
    data = json.loads(resp.read())
    urls = data["data"]["project"]["run"]["parquetHistory"]["parquetUrls"]

    if not urls:
        raise RuntimeError("No parquet URLs returned from W&B")

    # Download and concat all parquet shards
    dfs = []
    for url in urls:
        r = urllib.request.urlopen(url, timeout=60)
        dfs.append(pd.read_parquet(io.BytesIO(r.read())))

    import pandas as pd
    df = pd.concat(dfs, ignore_index=True)
    df = df[["_step", "train/lm_loss"]].dropna()
    df = df.sort_values("_step")

    # Aggregate: median loss per step (multiple workers may log same step)
    df = df.groupby("_step")["train/lm_loss"].median().reset_index()

    return {int(row["_step"]): float(row["train/lm_loss"])
            for _, row in df.iterrows()}


# Phase 2 checkpoint steps — analysis is done at this resolution, not raw 143k steps
CHECKPOINT_STEPS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
                    1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000]

# Loss range where percolation is plausible.
# Below ~5.0 the model has passed the initial random phase.
# The fold structure spans somewhere in the 2.5–5.0 range.
# We look for the kink only within this window.
LOSS_PERCOLATION_WINDOW = (2.3, 5.0)


def downsample_to_checkpoints(loss_dict, checkpoint_steps=CHECKPOINT_STEPS):
    """
    Median loss in a ±5% window around each checkpoint step.
    Returns {step: loss} at checkpoint resolution.
    """
    ckpt_loss = {}
    for s in checkpoint_steps:
        lo = max(1, int(s * 0.95))
        hi = int(s * 1.05) + 2
        vals = [loss_dict[k] for k in range(lo, hi) if k in loss_dict]
        if not vals:
            nearby = sorted([k for k in loss_dict if abs(k - s) < max(s * 0.2, 20)],
                            key=lambda k: abs(k - s))[:10]
            vals = [loss_dict[k] for k in nearby]
        if vals:
            ckpt_loss[s] = float(np.median(vals))
    return ckpt_loss


def find_kink(loss_dict):
    """
    Find the training step with the sharpest second derivative of loss
    in log(step) space, at checkpoint resolution, within the percolation window.

    Two kinks reported:
      kink_raw   — global argmax |d²L/d(log s)²| (may be early-training artifact)
      kink_perco — argmax within LOSS_PERCOLATION_WINDOW (the meaningful one)

    Returns dicts with step, magnitude, plus arrays for plotting.
    """
    ckpt_loss = downsample_to_checkpoints(loss_dict)
    steps = sorted(ckpt_loss.keys())
    losses = np.array([ckpt_loss[s] for s in steps])
    log_steps = np.array([np.log10(s + 1) for s in steps])

    if len(losses) < 3:
        raise ValueError("Too few checkpoint data points")

    d1 = np.diff(losses) / np.diff(log_steps)
    d2 = np.diff(d1) / np.diff(log_steps[:-1])
    steps_d2 = [steps[i + 1] for i in range(len(d2))]
    losses_d2 = [ckpt_loss[s] for s in steps_d2]

    # Raw kink
    raw_idx = int(np.argmax(np.abs(d2)))

    # Percolation-window kink: largest |d2| where loss is in plausible range
    lo, hi = LOSS_PERCOLATION_WINDOW
    perco_mask = [lo <= l <= hi for l in losses_d2]
    if any(perco_mask):
        perco_indices = [i for i, m in enumerate(perco_mask) if m]
        perco_idx = perco_indices[int(np.argmax(np.abs(d2[perco_indices])))]
    else:
        perco_idx = raw_idx

    return {
        "kink_raw":   {"step": int(steps_d2[raw_idx]),
                       "magnitude": float(abs(d2[raw_idx])),
                       "loss_at_kink": float(losses_d2[raw_idx])},
        "kink_perco": {"step": int(steps_d2[perco_idx]),
                       "magnitude": float(abs(d2[perco_idx])),
                       "loss_at_kink": float(losses_d2[perco_idx])},
        "steps": steps,
        "log_steps": log_steps,
        "losses": losses,
        "d2": d2,
        "steps_d2": steps_d2,
        "losses_d2": losses_d2,
        "ckpt_loss": ckpt_loss,
    }


# ── Plot ──────────────────────────────────────────────────────────────────────

def make_plot(result, kink_perco):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available — skipping plot")
        return

    steps = result["steps"]
    log_steps = result["log_steps"]
    losses = result["losses"]
    d2 = result["d2"]
    steps_d2 = result["steps_d2"]
    kink_step = kink_perco["step"]
    kink_magnitude = kink_perco["magnitude"]

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Panel 1: loss curve at checkpoint resolution
    ax = axes[0]
    ax.plot(log_steps, losses, "o-", color="crimson", linewidth=1.5,
            markersize=5, label="train/lm_loss (checkpoint median)")
    ax.axvline(np.log10(kink_step + 1), color="navy", linestyle="--",
               label=f"kink (perco window) @ step {kink_step}")
    lo, hi = LOSS_PERCOLATION_WINDOW
    ax.axhspan(lo, hi, alpha=0.08, color="navy",
               label=f"percolation window ({lo}–{hi} nats)")
    ax.set_ylabel("CE loss (nats)")
    ax.set_title("Pythia-1B training loss — kink pre-registration (checkpoint resolution)")
    ax.legend(fontsize=8)

    # Panel 2: second derivative
    ax2 = axes[1]
    log_d2 = np.array([np.log10(s + 1) for s in steps_d2])
    ax2.plot(log_d2, d2, "o-", color="darkorange", linewidth=1.5, markersize=5,
             label="d²loss/d(log step)²")
    ax2.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax2.axvline(np.log10(kink_step + 1), color="navy", linestyle="--",
                label=f"kink @ step {kink_step} (|d2|={kink_magnitude:.3f})")
    ax2.set_ylabel("d²L/d(log s)²")
    ax2.set_xlabel("log₁₀(training step + 1)")
    ax2.legend(fontsize=8)

    xticks = [np.log10(s + 1) for s in CHECKPOINT_STEPS]
    for a in [ax, ax2]:
        a.set_xticks(xticks)
        a.set_xticklabels([str(s) for s in CHECKPOINT_STEPS], rotation=45, fontsize=7)

    plt.tight_layout()
    plt.savefig("kink_plot.png", dpi=150)
    print("Saved kink_plot.png")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--no-fetch", action="store_true",
                        help="Use cached pythia1b_loss.json")
    args = parser.parse_args()

    cache_path = "pythia1b_loss.json"

    if args.no_fetch and os.path.exists(cache_path):
        print(f"Loading cached loss data from {cache_path}")
        with open(cache_path) as f:
            loss_dict = {int(k): float(v) for k, v in json.load(f).items()}
    else:
        print(f"Fetching Pythia-1B training loss from W&B (run {WANDB_RUN_ID})...")
        try:
            loss_dict = fetch_loss_from_wandb()
        except Exception as e:
            print(f"W&B fetch failed: {e}")
            sys.exit(1)
        with open(cache_path, "w") as f:
            json.dump(loss_dict, f)
        print(f"Cached to {cache_path} ({len(loss_dict)} steps)")

    print(f"Loss data: {len(loss_dict)} steps, "
          f"step range [{min(loss_dict)}, {max(loss_dict)}], "
          f"loss range [{min(loss_dict.values()):.4f}, {max(loss_dict.values()):.4f}]")

    result = find_kink(loss_dict)
    kink_raw   = result["kink_raw"]
    kink_perco = result["kink_perco"]

    print("\nLoss at checkpoint resolution:")
    for s, l in zip(result["steps"], result["losses"]):
        print(f"  step {s:>8}: {l:.4f}")

    print(f"\nKink analysis (checkpoint resolution):")
    print(f"  Raw kink (global):      step {kink_raw['step']:>8}  "
          f"|d2|={kink_raw['magnitude']:.3f}  loss={kink_raw['loss_at_kink']:.3f}")
    print(f"  Percolation-window kink: step {kink_perco['step']:>8}  "
          f"|d2|={kink_perco['magnitude']:.3f}  loss={kink_perco['loss_at_kink']:.3f}")
    print(f"  (window: loss in {LOSS_PERCOLATION_WINDOW})")

    kink_step = kink_perco["step"]
    print(f"\nPre-registered prediction:")
    print(f"  s_c should coincide with step ~{kink_step}")
    print(f"  (loss at kink: {kink_perco['loss_at_kink']:.3f} nats)")
    print(f"  Acceptance: Phase 2 T_dom snap within 0.5 log-decades")
    lo = int(10 ** (np.log10(kink_step + 1) - 0.5))
    hi = int(10 ** (np.log10(kink_step + 1) + 0.5))
    print(f"  => T_dom snap must appear between steps {lo} and {hi}")
    print(f"\n  Fischer cover argument: if loss can't drop below s_c,")
    print(f"  the T_dom snap should land ON the kink, not before or after.")
    print(f"  'Stops at threshold' = same checkpoint. 'Passes through' = different.")

    prediction = {
        "kink_step": kink_step,
        "kink_magnitude": kink_perco["magnitude"],
        "kink_log10_step": float(np.log10(kink_step + 1)),
        "loss_at_kink": kink_perco["loss_at_kink"],
        "kink_raw_step": kink_raw["step"],
        "acceptance_window_log_decades": 0.5,
        "acceptance_step_lo": lo,
        "acceptance_step_hi": hi,
        "prediction_date": str(date.today()),
        "wandb_runs": ["k70hh3gi", "339s0ka6", "1ena81fo", "318z89xb"],
        "percolation_loss_window": list(LOSS_PERCOLATION_WINDOW),
        "note": (
            "kink_step is the step where d²(loss)/d(log_step)² is largest "
            "within the plausible percolation loss range. "
            "If Phase 2 T_dom snap falls within acceptance window, "
            "the geometry-pins-the-optimum story has a spine. "
            "If carrier appears where loss is already smoothly grinding, "
            "the claim weakens to 'passes through' not 'stops at'."
        )
    }
    with open("kink_prediction.json", "w") as f:
        json.dump(prediction, f, indent=2)
    print(f"\nSaved kink_prediction.json")

    if args.plot:
        make_plot(result, kink_perco)


if __name__ == "__main__":
    main()
