#!/usr/bin/env python3
"""Download 5 strategic Pythia-160M checkpoints for size-scaling check."""
from pathlib import Path
from huggingface_hub import snapshot_download

REPO  = "EleutherAI/pythia-160m"
STEPS = ["step0", "step4000", "step32000", "step64000", "step143000"]
OUT   = Path(__file__).parent / "checkpoints" / "pythia-160m"

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Repo:  {REPO}")
    print(f"Steps: {STEPS}")
    print(f"Out:   {OUT}")
    print(f"Est.:  ~{len(STEPS) * 620:.0f} MB")
    print()
    for i, step in enumerate(STEPS, 1):
        dest = OUT / step
        if (dest / "model.safetensors").exists():
            print(f"[{i}/{len(STEPS)}] {step:10s}  already present")
            continue
        print(f"[{i}/{len(STEPS)}] {step:10s}  downloading ...", flush=True)
        snapshot_download(
            repo_id=REPO, revision=step, local_dir=str(dest),
            ignore_patterns=["*.bin","*.msgpack","flax_model*","tf_model*",
                             "rust_model*","*.ot","*.h5"],
        )
        mb = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()) / 1e6
        print(f"           {step:10s}  done ({mb:.0f} MB)")
    total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"\nTotal: {total:.0f} MB")

if __name__ == "__main__":
    main()
