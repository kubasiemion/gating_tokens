"""
Exp 30 Phase 2 — BLIND PLOT ONLY.

Reads checkpoint_results.jsonl.
Outputs T_dom_vs_step.png — one panel per prompt.
Nothing else. No coordination analysis. No cross-correlation. No δ estimate.

Run this FIRST after the checkpoint sweep completes.
Lock the plot before running analyze.py --phase2.
Separate script so nothing can be retrofitted into it.

Usage:
    python phase2_blind.py
    python phase2_blind.py --txt     # print table to stdout instead of plotting
"""

import argparse
import json
import sys

import numpy as np


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_loss_data(path="loss_data.json"):
    """Returns {step: ce_loss} or {} if not available."""
    try:
        with open(path) as f:
            return {int(k): float(v) for k, v in json.load(f).items()}
    except FileNotFoundError:
        return {}


def build_table(records):
    """Returns {prompt_key: [(step, median_T_dom, n_reliable), ...]} sorted by step."""
    prompt_keys = sorted(set(r["prompt_key"] for r in records))
    out = {}
    for pk in prompt_keys:
        recs = [r for r in records if r["prompt_key"] == pk]
        steps = sorted(set(r["training_step"] for r in recs))
        rows = []
        for step in steps:
            runs = [r for r in recs if r["training_step"] == step]
            reliable = [r for r in runs
                        if r.get("T_dom_reliable", False) and r["T_dom"] is not None]
            tdm_vals = [r["T_dom"] for r in reliable]
            median_T = float(np.median(tdm_vals)) if tdm_vals else float("nan")
            rows.append((step, median_T, len(reliable)))
        out[pk] = rows
    return out


def print_table(table):
    for pk, rows in table.items():
        print(f"\n── {pk}")
        print(f"  {'step':>8}  {'T_dom':>8}  {'n_reliable':>10}")
        for step, T, n in rows:
            T_str = f"{T:.1f}" if not np.isnan(T) else "   nan"
            print(f"  {step:>8}  {T_str:>8}  {n:>10}")


def make_plot(table, loss_data):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available — use --txt")
        sys.exit(1)

    n_prompts = len(table)
    has_loss = bool(loss_data)
    # One row per prompt; if loss data present, add one shared loss panel at top
    n_rows = n_prompts + (1 if has_loss else 0)
    fig, axes = plt.subplots(n_rows, 1, figsize=(10, 4 * n_rows), squeeze=False)

    row = 0

    # ── Loss panel (top, shared across prompts) ───────────────────────────────
    if has_loss:
        ax_loss = axes[row, 0]
        loss_steps = sorted(loss_data.keys())
        loss_vals = [loss_data[s] for s in loss_steps]
        loss_log = [np.log10(s + 1) for s in loss_steps]

        ax_loss.plot(loss_log, loss_vals, "o-", color="crimson", label="CE loss (eval text)")
        ax_loss.set_ylabel("CE loss (nats)")
        ax_loss.set_title("Phase 2 blind: CE loss vs training step")
        ax_loss.legend(fontsize=8)
        ax_loss.set_xticks(loss_log[::2])
        ax_loss.set_xticklabels([str(loss_steps[i]) for i in range(0, len(loss_steps), 2)],
                                rotation=45, fontsize=7)
        ax_loss.set_xlabel("training step")
        row += 1

    # ── T_dom panels (one per prompt) ─────────────────────────────────────────
    for pk, rows_data in table.items():
        ax = axes[row, 0]
        steps = [r[0] for r in rows_data]
        T_doms = [r[1] for r in rows_data]

        steps_log = [np.log10(s + 1) for s in steps]
        reliable_mask = [not np.isnan(t) for t in T_doms]

        ax.plot(
            [steps_log[i] for i in range(len(steps)) if reliable_mask[i]],
            [T_doms[i] for i in range(len(steps)) if reliable_mask[i]],
            "o-", color="steelblue", label="reliable T_dom"
        )
        ax.plot(
            [steps_log[i] for i in range(len(steps)) if not reliable_mask[i]],
            [0] * sum(1 for m in reliable_mask if not m),
            "o", color="steelblue", alpha=0.3, label="unreliable (gate_frac < 0.05)"
        )

        # If loss data present, shade the region where carrier first appears
        if has_loss:
            carrier_steps = [(s, t) for s, t in zip(steps, T_doms)
                             if not np.isnan(t) and 28 < t < 40]
            if carrier_steps:
                s_c_log = np.log10(carrier_steps[0][0] + 1)
                ax.axvline(s_c_log, color="red", linestyle="--", alpha=0.7,
                           label=f"s_c={carrier_steps[0][0]}")

        ax.axhline(33, color="gray", linestyle=":", linewidth=1, label="T=33t")
        ax.axhline(20, color="lightgray", linestyle="--", linewidth=0.8)
        ax.axhline(40, color="lightgray", linestyle="--", linewidth=0.8)

        ax.set_ylabel("T_dom (tokens)")
        ax.set_title(f"Phase 2 blind: T_dom vs training step — {pk}")
        ax.legend(fontsize=8)
        ax.set_xticks(steps_log[::2])
        ax.set_xticklabels([str(steps[i]) for i in range(0, len(steps), 2)],
                           rotation=45, fontsize=7)
        ax.set_xlabel("training step")
        row += 1

    plt.tight_layout()
    fname = "T_dom_vs_step.png"
    plt.savefig(fname, dpi=150)
    print(f"Saved {fname}" + (" (with CE loss overlay)" if has_loss else
                               " (no loss data — run phase2_checkpoints.py first)"))
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--txt", action="store_true", help="print table, no plot")
    args = parser.parse_args()

    try:
        records = load_jsonl("checkpoint_results.jsonl")
    except FileNotFoundError:
        print("checkpoint_results.jsonl not found. Run phase2_checkpoints.py first.")
        sys.exit(1)

    if not records:
        print("checkpoint_results.jsonl is empty.")
        sys.exit(1)

    table = build_table(records)
    loss_data = load_loss_data()

    if not loss_data:
        print("Note: loss_data.json not found — plotting T_dom only.")
        print("      Run phase2_checkpoints.py to generate CE loss measurements.")

    if args.txt:
        print_table(table)
        if loss_data:
            print("\n── CE loss per checkpoint")
            for step in sorted(loss_data):
                print(f"  step {step:>8}: {loss_data[step]:.4f}")
    else:
        make_plot(table, loss_data)


if __name__ == "__main__":
    main()
