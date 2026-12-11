#!/usr/bin/env python3
"""
download_checkpoints.py — fetch Pythia training checkpoints for percolation sweep.

Downloads the same 9 training steps used for Pythia-70M to each target model size,
storing them in the same directory structure as the existing checkpoints.

Usage (from repo root or anywhere):
    python3 download_checkpoints.py [--dry-run] [--sizes 14m 31m 160m]
"""

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

# ── Config ────────────────────────────────────────────────────────────────────

CKPT_DIR = (Path(__file__).parent.parent /
            "32_strata_gates" / "checkpoints")

STEPS = [
    "step0", "step64", "step128", "step256", "step512",
    "step1000", "step2000", "step4000", "step143000",
]

MODELS = {
    "14m":  "EleutherAI/pythia-14m",
    "31m":  "EleutherAI/pythia-31m",
    "160m": "EleutherAI/pythia-160m",
}

# Revision names on HuggingFace (step0 is the random-init checkpoint)
def hf_revision(step: str) -> str:
    return step  # HF uses "step{N}" branch names directly


def load_token() -> str:
    env_path = Path(__file__).parent.parent.parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if line.startswith("HF_API_KEY="):
                return line.split("=", 1)[1].strip()
    return os.environ.get("HF_TOKEN", os.environ.get("HF_API_KEY", ""))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would be downloaded, don't download")
    parser.add_argument("--sizes", nargs="+", default=list(MODELS.keys()),
                        choices=list(MODELS.keys()),
                        help="Model sizes to download (default: all)")
    parser.add_argument("--steps", nargs="+", default=STEPS,
                        help="Training steps to download (default: all 9)")
    args = parser.parse_args()

    token = load_token()
    if not token:
        print("WARNING: no HF token found in .env (HF_API_KEY) or environment.")
        print("  Downloads will be rate-limited. Set HF_API_KEY in .env to authenticate.")

    total = 0
    skipped = 0

    for size in args.sizes:
        repo_id = MODELS[size]
        model_dir = CKPT_DIR / f"pythia-{size}"

        for step in args.steps:
            dest = model_dir / step
            if dest.exists() and (dest / "config.json").exists():
                print(f"  SKIP  {size}/{step}  (already on disk)")
                skipped += 1
                continue

            print(f"  {'DRY ' if args.dry_run else ''}FETCH {size}/{step}  "
                  f"→ {dest}", flush=True)
            total += 1

            if args.dry_run:
                continue

            dest.mkdir(parents=True, exist_ok=True)
            try:
                snapshot_download(
                    repo_id=repo_id,
                    revision=hf_revision(step),
                    local_dir=str(dest),
                    token=token if token else None,
                    ignore_patterns=["*.ot", "*.msgpack", "flax_model*",
                                     "tf_model*", "rust_model*"],
                )
                print(f"    done", flush=True)
            except Exception as e:
                print(f"    ERROR: {e}", flush=True)

    print(f"\nDone. Fetched {total}, skipped {skipped}.")


if __name__ == "__main__":
    main()
