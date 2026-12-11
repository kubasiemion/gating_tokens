#!/usr/bin/env python3
"""
download_pythia.py — Download Pythia training checkpoints for Exp 32.

Downloads a log-spaced subset of checkpoints for any Pythia model size.

Usage:
    python download_pythia.py [--model pythia-70m] [--dry-run] [--out DIR]

Supported models: pythia-14m, pythia-31m, pythia-70m, pythia-160m, pythia-410m, ...
"""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

# Log-spaced strategic subset: 13 checkpoints
STEPS = [
    "step0",       # random init — zero training
    "step1",       # 1 gradient step
    "step4",
    "step16",
    "step64",
    "step256",     # end of early doubling series
    "step1000",
    "step4000",
    "step16000",
    "step32000",
    "step64000",
    "step100000",
    "step143000",  # final trained model
]

# Only download these files — tokenizer is shared across checkpoints
MODEL_FILES   = ["model.safetensors", "config.json"]
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pythia-70m",
                        help="Model name, e.g. pythia-14m, pythia-31m, pythia-70m, pythia-160m")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", default=None,
                        help="Output directory (default: checkpoints/<model>)")
    args = parser.parse_args()

    REPO = f"EleutherAI/{args.model}"

    out_dir = Path(args.out) if args.out else \
              Path(__file__).parent / "checkpoints" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Repo:   {REPO}")
    print(f"Output: {out_dir}")
    print(f"Steps:  {len(STEPS)}  ({STEPS[0]} → {STEPS[-1]})")
    print(f"Est. size: ~{len(STEPS) * 282:.0f} MB")
    print()

    if args.dry_run:
        for step in STEPS:
            print(f"  [dry-run] would download {step}")
        return

    for i, step in enumerate(STEPS, 1):
        dest = out_dir / step
        if (dest / "model.safetensors").exists():
            print(f"[{i:2d}/{len(STEPS)}] {step:12s}  already present, skipping")
            continue

        print(f"[{i:2d}/{len(STEPS)}] {step:12s}  downloading ...", flush=True)
        snapshot_download(
            repo_id   = REPO,
            revision  = step,
            local_dir = str(dest),
            ignore_patterns = ["*.bin", "*.msgpack", "flax_model*", "tf_model*",
                               "rust_model*", "*.ot", "*.h5"],
        )
        size_mb = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()) / 1e6
        print(f"           {step:12s}  done  ({size_mb:.0f} MB)")

    print()
    print("All checkpoints downloaded.")
    total_mb = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()) / 1e6
    print(f"Total on disk: {total_mb:.0f} MB")
    print()
    print("Verify with:")
    print(f"  python download_pythia.py --dry-run")


if __name__ == "__main__":
    main()
