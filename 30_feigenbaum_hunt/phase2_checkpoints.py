"""
Exp 30 Phase 2 — Pythia-1B training checkpoint sweep.

Primary question: does training stop at the percolation threshold?
The step-function in T_dom vs log(training_step) is the percolation transition.
Sharp = training finds and stops at threshold. Gradual = approaches it.

Requires: GPU, nnsight 0.7.0, internet (HuggingFace checkpoint download).
Output:   raw_phase2/checkpoint_<step>_<prompt>_r<run>.json
          checkpoint_results.jsonl

Usage:
    python phase2_checkpoints.py
    python phase2_checkpoints.py --steps 0 1 2 4 8 16 32   # subset
    python phase2_checkpoints.py --prompts irrational counting
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from nnsight import LanguageModel

from lib import summarise_run, schuster_periodogram, gate_spike_train, compute_H_trace

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_FAMILY = "EleutherAI/pythia-1b"

# Dense checkpoints released by EleutherAI
# Full list: 0,1,2,4,8,16,32,64,128,256,512,1000,2000,4000,8000,16000,32000,64000,143000
DEFAULT_STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
                 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000]

ALPHA = 1.0   # no attention gain modification — pure training dynamics
N_RUNS = 3
MAX_TOKENS = 400
W_BURST = 10

DEVICE = "cuda"
DTYPE = torch.float16

# Fixed eval text for CE loss measurement.
# Same text used across all checkpoints — gives a consistent loss curve.
# Chosen to be Pile-representative (natural language + light technical content).
# ~300 tokens in Pythia's tokenizer.
EVAL_TEXT = (
    "Mathematics is the study of abstract structures, patterns, and relationships. "
    "Number theory investigates the properties of integers and prime numbers. "
    "A prime number is a natural number greater than one that has no positive divisors "
    "other than one and itself. The infinitude of primes was proved by Euclid around "
    "300 BCE using a simple argument by contradiction. Suppose there were finitely many "
    "primes. Multiply them all together and add one. The resulting number is not divisible "
    "by any prime in the list, which is a contradiction. Therefore infinitely many primes "
    "exist. This argument has been generalized in many directions. The distribution of "
    "primes among the integers is described by the prime number theorem, which states that "
    "the number of primes less than n is approximately n divided by the natural logarithm "
    "of n. The Riemann hypothesis, one of the most famous open problems in mathematics, "
    "concerns the distribution of the zeros of the Riemann zeta function and is closely "
    "connected to the distribution of prime numbers. Many computational problems in "
    "cryptography rely on the difficulty of factoring large numbers into their prime factors."
)

PROMPTS = {
    "irrational": "Prove that the square root of 2 is irrational.",
    "counting": (
        "Count from 0 up to 3. Use the format:\n"
        "State is [N]\nIncrementing to [N+1]\nState is [N+1]\n"
        "Continue as long as possible while maintaining perfect logical consistency."
    ),
}


def compute_ce_loss(model, eval_text, device):
    """
    CE loss of the model on the fixed eval text. One forward pass.
    Saved once per checkpoint to loss_data.json.
    This is the loss curve that should show a kink at s_c.
    """
    import torch.nn.functional as F
    tokenizer = model.tokenizer
    input_ids = tokenizer(eval_text, return_tensors="pt").input_ids.to(device)
    input_ids = input_ids[:, :512]   # cap at 512 tokens

    with model.trace(input_ids, scan=False, validate=False):
        logits = model.embed_out.output.save()

    logits_val = logits.value[0, :-1].float()     # [T-1, vocab]
    targets = input_ids[0, 1:].cpu()              # [T-1]
    ce = F.cross_entropy(logits_val.cpu(), targets)
    return float(ce)


def generate_greedy(model, prompt, max_tokens, device):
    """Greedy decode, no attention modification. Returns logprobs_seq."""
    tokenizer = model.tokenizer
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    generated = input_ids.clone()
    all_logprobs = []

    for _ in range(max_tokens):
        with model.trace(generated, scan=False, validate=False):
            logits = model.embed_out.output.save()

        next_logits = logits.value[0, -1].float()
        lp = torch.log_softmax(next_logits, dim=-1)
        top_lps, _ = lp.topk(5)
        all_logprobs.append(top_lps.cpu().tolist())

        next_tok = next_logits.argmax().unsqueeze(0).unsqueeze(0)
        generated = torch.cat([generated, next_tok.long().cpu()], dim=1)

        if next_tok.item() == tokenizer.eos_token_id:
            break

    return all_logprobs


def load_checkpoint(step):
    """Load Pythia-1B at a specific training step."""
    revision = f"step{step}"
    print(f"  Loading {MODEL_FAMILY} @ {revision} ...", flush=True)
    model = LanguageModel(MODEL_FAMILY, revision=revision,
                          device_map=DEVICE, torch_dtype=DTYPE)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", nargs="+", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--prompts", nargs="+", choices=list(PROMPTS.keys()),
                        default=list(PROMPTS.keys()))
    parser.add_argument("--runs", type=int, default=N_RUNS)
    args = parser.parse_args()

    os.makedirs("raw_phase2", exist_ok=True)

    # Load existing loss_data if resuming
    loss_data_path = "loss_data.json"
    if os.path.exists(loss_data_path):
        with open(loss_data_path) as f:
            loss_data = {int(k): v for k, v in json.load(f).items()}
    else:
        loss_data = {}

    total = len(args.steps) * len(args.prompts) * args.runs
    done = 0
    t_start = time.time()

    with open("checkpoint_results.jsonl", "a") as fout:
        for step in args.steps:
            model = load_checkpoint(step)

            # CE loss: once per checkpoint, not per prompt/run
            if step not in loss_data:
                ce = compute_ce_loss(model, EVAL_TEXT, DEVICE)
                loss_data[step] = ce
                with open(loss_data_path, "w") as f:
                    json.dump(loss_data, f, indent=2)
                print(f"  CE loss @ step {step}: {ce:.4f}")

            for prompt_key in args.prompts:
                prompt = PROMPTS[prompt_key]

                for run_idx in range(args.runs):
                    tag = f"step{step:07d}_{prompt_key}_r{run_idx}"
                    raw_path = f"raw_phase2/{tag}.json"

                    if os.path.exists(raw_path):
                        done += 1
                        continue

                    lps = generate_greedy(model, prompt, MAX_TOKENS, DEVICE)

                    with open(raw_path, "w") as f:
                        json.dump({"step": step, "prompt_key": prompt_key,
                                   "run": run_idx, "logprobs": lps}, f)

                    rec = summarise_run(lps, alpha=1.0, prompt_key=prompt_key,
                                       run_idx=run_idx, W_BURST=W_BURST)
                    rec["training_step"] = step
                    rec["alpha"] = ALPHA

                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()

                    done += 1
                    elapsed = time.time() - t_start
                    eta = elapsed / done * (total - done) if done < total else 0
                    print(f"[{done}/{total}] step={step} {prompt_key} r{run_idx} "
                          f"T_dom={rec['T_dom']:.1f} "
                          f"gf={rec['gate_frac']:.3f} "
                          f"mbs={rec['mean_burst_size']:.2f} "
                          f"ETA {eta/60:.1f}min")

            # Free GPU memory before next checkpoint
            del model
            torch.cuda.empty_cache()

    print("Done. Run analyze.py --phase2 to plot the percolation transition.")


if __name__ == "__main__":
    main()
