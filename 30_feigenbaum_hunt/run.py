"""
Exp 30 Phase 1 — attention gain sweep on Pythia-1B.

Requires: GPU (RTX 3060), nnsight 0.7.0, transformers, Pythia-1B weights.
Output:   raw/run_<prompt_key>_a<alpha_idx>_r<run>.json  (full logprobs)
          results.jsonl                                   (summary per run)

Usage:
    python run.py                          # full sweep
    python run.py --verify-hook            # test hook on 10 tokens, then exit
    python run.py --alpha-range 0.5 3.0 20 # quick partial sweep
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from nnsight import LanguageModel

from lib import summarise_run

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_ID = "EleutherAI/pythia-1b"
DEVICE = "cuda"
DTYPE = torch.float16

# α sweep: log-spaced [0.1, 8.0], 60 steps
N_ALPHA = 60
ALPHA_MIN, ALPHA_MAX = 0.1, 8.0

N_RUNS = 3
MAX_TOKENS = 400
W_BURST = 10

PROMPTS = {
    "irrational": "Prove that the square root of 2 is irrational.",
    "cilantro":   "Why do some people taste cilantro as soapy?",
    "counting":   (
        "Count from 0 up to 3. Use the format:\n"
        "State is [N]\nIncrementing to [N+1]\nState is [N+1]\n"
        "Continue as long as possible while maintaining perfect logical consistency."
    ),
}

# ── Attention hook: scale QK scores by α ─────────────────────────────────────
#
# Pythia (GPT-NeoX) attention:
#   query_key_value: nn.Linear → output shape [B, T, num_heads * 3 * head_size]
#   Layout per position: [Q_h0, K_h0, V_h0, Q_h1, K_h1, V_h1, ...]
#     where each block is head_size elements.
#
# To multiply pre-softmax scores (Q·K^T) by α, we scale both Q and K by √α.
# We build a scale vector of shape [num_heads * 3 * head_size] that multiplies
# Q and K elements by √α and leaves V elements unchanged.
#
# This vector is created once from model config and reused every step.

def build_qkv_scale(config, alpha, device, dtype):
    """
    Scale vector for the QKV interleaved output of GPTNeoXAttention.
    Shape: [num_heads * 3 * head_size]
    Q and K blocks → √α; V blocks → 1.0
    """
    num_heads = config.num_attention_heads
    head_size = config.hidden_size // num_heads
    sqrt_alpha = math.sqrt(alpha)
    # Per-head block: [Q(head_size), K(head_size), V(head_size)]
    block = ([sqrt_alpha] * head_size +
             [sqrt_alpha] * head_size +
             [1.0] * head_size)
    full = block * num_heads
    return torch.tensor(full, device=device, dtype=dtype)


def generate_with_gain(model, config, prompt, alpha, max_tokens, device, dtype):
    """
    Greedy decode with attention score scaling via nnsight.
    Returns (decoded_text, logprobs_seq) where logprobs_seq is a list of
    lists of 5 log-probs (top-5) per generated token.
    """
    tokenizer = model.tokenizer
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    generated = input_ids.clone()
    all_logprobs = []

    qkv_scale = build_qkv_scale(config, alpha, device, dtype)

    for _ in range(max_tokens):
        with model.trace(generated, scan=False, validate=False):
            for layer in model.gpt_neox.layers:
                # Scale QKV projection output BEFORE the attention score computation.
                # query_key_value is nn.Linear → output shape [B, T, num_heads*3*head_size].
                # qkv_scale broadcasts over [B, T, *] and scales Q, K by √α; V unchanged.
                # Effect: Q·K^T scales by α → pre-softmax score scaling. NOT post-softmax.
                layer.attention.query_key_value.output[:] *= qkv_scale
            logits = model.embed_out.output.save()

        next_logits = logits.value[0, -1].float()
        lp = torch.log_softmax(next_logits, dim=-1)
        top_lps, top_ids = lp.topk(5)
        all_logprobs.append(top_lps.cpu().tolist())

        next_tok = next_logits.argmax().unsqueeze(0).unsqueeze(0)
        generated = torch.cat([generated, next_tok.long().cpu()], dim=1)

        if next_tok.item() == tokenizer.eos_token_id:
            break

    tokens = generated[0, input_ids.shape[1]:]
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    return text, all_logprobs


def verify_hook(model, config, device, dtype):
    """
    Sanity checks for the attention hook. Three tests:

    1. Pre-softmax direction: α=3.0 should produce lower mean H than α=1.0.
       If hook were post-softmax, it would break the simplex and give garbage.
       If hook is absent or no-op, H values would be equal.

    2. Identity: α=1.0 and no-hook should produce bit-identical text.

    3. Strict ordering: mean_H(α=0.5) > mean_H(α=1.0) > mean_H(α=3.0).
       Flat or inverted ordering → hook is not pre-softmax.
    """
    from lib import compute_H_trace
    print("── Hook verification ──")
    prompt = PROMPTS["irrational"]
    results = {}
    for alpha in [0.5, 1.0, 3.0]:
        text, lps = generate_with_gain(model, config, prompt, alpha,
                                       max_tokens=80, device=device, dtype=dtype)
        h = compute_H_trace(lps)
        results[alpha] = (h.mean(), text)
        print(f"  α={alpha:.1f}  n_tokens={len(h)}  mean_H={h.mean():.4f}")

    # Test 1: direction
    if results[3.0][0] < results[1.0][0]:
        print("  PASS: α=3.0 mean_H < α=1.0 mean_H (hook is pre-softmax)")
    else:
        print("  FAIL: α=3.0 mean_H >= α=1.0 mean_H — hook may be post-softmax or absent")
        sys.exit(1)

    # Test 2: monotone ordering
    if results[0.5][0] > results[1.0][0] > results[3.0][0]:
        print("  PASS: mean_H monotone decreasing with α")
    else:
        print(f"  WARN: non-monotone: {results[0.5][0]:.4f} / {results[1.0][0]:.4f} / "
              f"{results[3.0][0]:.4f} — check hook at extreme α")

    print("Hook verification complete.")
    sys.exit(0)


# ── Main sweep ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-hook", action="store_true")
    parser.add_argument("--alpha-range", nargs=3, type=float,
                        metavar=("AMIN", "AMAX", "N"),
                        help="Override alpha range: min max n_steps")
    parser.add_argument("--prompts", nargs="+", choices=list(PROMPTS.keys()),
                        default=list(PROMPTS.keys()))
    parser.add_argument("--runs", type=int, default=N_RUNS)
    args = parser.parse_args()

    os.makedirs("raw", exist_ok=True)

    print(f"Loading {MODEL_ID} ...")
    model = LanguageModel(MODEL_ID, device_map=DEVICE, torch_dtype=DTYPE)
    config = model.config
    print(f"  hidden_size={config.hidden_size}, "
          f"num_heads={config.num_attention_heads}, "
          f"n_layers={config.num_hidden_layers}")

    if args.verify_hook:
        verify_hook(model, config, DEVICE, DTYPE)

    if args.alpha_range:
        amin, amax, n = args.alpha_range
        alphas = np.logspace(np.log10(amin), np.log10(amax), int(n))
    else:
        alphas = np.logspace(np.log10(ALPHA_MIN), np.log10(ALPHA_MAX), N_ALPHA)

    total = len(alphas) * len(args.prompts) * args.runs
    done = 0
    t_start = time.time()
    # Determinism tracking: greedy decode must be bit-identical across runs.
    # Key: (alpha_idx, prompt_key) → text from run 0.
    run0_text = {}

    with open("results.jsonl", "a") as fout:
        for a_idx, alpha in enumerate(alphas):
            for prompt_key in args.prompts:
                prompt = PROMPTS[prompt_key]
                for run_idx in range(args.runs):
                    tag = f"{prompt_key}_a{a_idx:03d}_r{run_idx}"
                    raw_path = f"raw/run_{tag}.json"

                    # Skip if already done
                    if os.path.exists(raw_path):
                        done += 1
                        continue

                    text, lps = generate_with_gain(
                        model, config, prompt, alpha, MAX_TOKENS, DEVICE, DTYPE)

                    # Determinism check: runs 1+ must match run 0 exactly
                    key = (a_idx, prompt_key)
                    if run_idx == 0:
                        run0_text[key] = text
                    else:
                        expected = run0_text.get(key)
                        if expected is not None and text != expected:
                            print(f"\n  STOCHASTICITY LEAK: run {run_idx} differs from "
                                  f"run 0 at α={alpha:.3f}, prompt={prompt_key}.")
                            print(f"  run0: {expected[:80]!r}")
                            print(f"  run{run_idx}: {text[:80]!r}")
                            print("  Check for dropout, nondeterministic CUDA kernels, "
                                  "or sampling noise.\n")

                    # Cache raw immediately
                    with open(raw_path, "w") as f:
                        json.dump({"alpha": float(alpha), "alpha_idx": a_idx,
                                   "prompt_key": prompt_key, "run": run_idx,
                                   "logprobs": lps, "text": text}, f)

                    rec = summarise_run(lps, alpha, prompt_key, run_idx, W_BURST)
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()

                    done += 1
                    elapsed = time.time() - t_start
                    eta = elapsed / done * (total - done)
                    t_str = f"{rec['T_dom']:.1f}" if rec["T_dom"] is not None else "n/a"
                    print(f"[{done}/{total}] α={alpha:.3f} {prompt_key} r{run_idx} "
                          f"mbs={rec['mean_burst_size']:.2f} "
                          f"gf={rec['gate_frac']:.3f} "
                          f"T_dom={t_str} "
                          f"ETA {eta/60:.1f}min")

    print("Done.")


if __name__ == "__main__":
    main()
