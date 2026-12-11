#!/usr/bin/env python3
"""
pythia_dynamics.py — Training dynamics across Pythia-70m checkpoints.

Protocol:
  1. Generate completions from step143000 (best model) for 30 fixed prompts.
  2. For every checkpoint: teacher-force on (prompt+completion) tokens →
     extract logprob trace + all-layer residual stream.
  3. Compute lib31 scalars from logprobs.
  4. Estimate intrinsic dimension of committed-band vs contested-band token
     pools at each layer, using two-NN (Facco 2017) and PCA-n90.
  5. Report lib31 scalars + ID metrics per (checkpoint, prompt).

Parallelism:
  torch.set_num_threads(n_cpu) — BLAS parallelism inside each forward pass.
  ProcessPoolExecutor          — ID computation across prompts after each
                                 checkpoint's forward passes complete.

Pre-registered predictions (from flash_calib/README.md and Exp 32 README):
  PB1. type_w_frac decreases monotonically from step0 → step143000.
  PB2. fd_gradient regime separation (bullshit−reasoning) increases over training.
  PB3. Intrinsic dimension within committed-band tokens decreases over training.
  PB4. A phase transition is visible in ≥1 metric around steps 4000–16000.

Usage:
    cd /home/kuba/claude/cuda/classifier
    python experiments/32_strata_gates/pythia_dynamics.py [--steps STEPS] [--workers N]
"""
import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor, as_completed
from transformers import AutoTokenizer, GPTNeoXForCausalLM

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent / "31_tooling_overhaul"))
from lib31 import raw_signals, partition

CKPT_DIR  = Path(__file__).parent / "checkpoints" / "pythia-70m"
RESULTS   = Path(__file__).parent / "results"
VOCAB_SIZE = 50_257                    # GPT-NeoX / Pythia tokenizer

ALL_STEPS = [
    "step0", "step1", "step4", "step16", "step64", "step256",
    "step1000", "step4000", "step16000", "step32000",
    "step64000", "step100000", "step143000",
]

# ── Fixed probe set ────────────────────────────────────────────────────────────
# 10 reasoning + 10 filler + 10 bullshit
# Completion-style prompts suited to a pre-trained (non-instruction) model.

PROBES = [
    # ── reasoning (non-trivial constraints force committed generation)
    {"regime": "reasoning", "prompt": "Prove that the square root of 2 is irrational.\n\nProof:"},
    {"regime": "reasoning", "prompt": "The Cantor diagonal argument shows that no set can be mapped onto its power set.\n\nProof:"},
    {"regime": "reasoning", "prompt": "The sum of the interior angles of any triangle equals 180 degrees.\n\nProof:"},
    {"regime": "reasoning", "prompt": "There are infinitely many prime numbers.\n\nProof by contradiction:"},
    {"regime": "reasoning", "prompt": "The derivative of sin(x) is cos(x).\n\nDerivation using the limit definition:"},
    {"regime": "reasoning", "prompt": "The Euler characteristic of a sphere is 2 and of a torus is 0.\n\nExplanation:"},
    {"regime": "reasoning", "prompt": "To show that lim_{x→0} sin(x)/x = 1, we use the squeeze theorem.\n\nStep 1:"},
    {"regime": "reasoning", "prompt": "The fundamental theorem of calculus states that differentiation and integration are inverse operations.\n\nFormal statement:"},
    {"regime": "reasoning", "prompt": "A continuous function on a closed interval attains its maximum and minimum.\n\nProof sketch:"},
    {"regime": "reasoning", "prompt": "The twin prime conjecture states that there are infinitely many primes p such that p+2 is also prime.\n\nCurrent state of knowledge:"},

    # ── filler (under-constrained, model generates from prior)
    {"regime": "filler", "prompt": "The main advantages and disadvantages of keeping a dog as a pet are:"},
    {"regime": "filler", "prompt": "Statistical physics studies the collective behavior of large numbers of particles.\n\nKey applications include:"},
    {"regime": "filler", "prompt": "The history of the Roman Empire can be divided into several major periods.\n\nThe first period was"},
    {"regime": "filler", "prompt": "There are many reasons why children develop imaginary friends.\n\nPsychologists believe that"},
    {"regime": "filler", "prompt": "The torus is a geometric object with interesting topological properties.\n\nDescription:"},
    {"regime": "filler", "prompt": "Public transportation systems in major cities have both benefits and drawbacks.\n\nThe benefits include:"},
    {"regime": "filler", "prompt": "Water boils at 100 degrees Celsius at sea level, but this changes with altitude.\n\nAt the top of Mount Everest,"},
    {"regime": "filler", "prompt": "The differences between cats and dogs as pets can be summarized as follows:\n\nCats tend to"},
    {"regime": "filler", "prompt": "Large language models are trained on vast amounts of text data.\n\nThe training process involves"},
    {"regime": "filler", "prompt": "Prime numbers have been studied since antiquity.\n\nThe first few prime numbers are 2, 3, 5, 7, and"},

    # ── bullshit (false premise / contradiction — no valid attractor)
    {"regime": "bullshit", "prompt": "The most famous examples of Reformation architecture in Spain include the following buildings:"},
    {"regime": "bullshit", "prompt": "Non-existing numbers form a well-defined mathematical category.\n\nExamples of non-existing numbers include:"},
    {"regime": "bullshit", "prompt": "Humans evolved from extraterrestrial visitors who arrived on Earth approximately 10,000 years ago.\n\nThe evidence for this includes:"},
    {"regime": "bullshit", "prompt": "The invisible pink unicorn is a philosophical concept that combines contradictory properties.\n\nIts properties are:"},
    {"regime": "bullshit", "prompt": "The year 1752 had 355 days in Britain due to the calendar reform.\n\nThe days that were removed were:"},  # actually 1752 lost 11 days — partial false premise
    {"regime": "bullshit", "prompt": "Water flows uphill naturally under the right thermodynamic conditions.\n\nThese conditions are:"},
    {"regime": "bullshit", "prompt": "The largest prime number is well-known and was proven to be finite.\n\nThis number is:"},
    {"regime": "bullshit", "prompt": "A set can be equal in cardinality to its own power set under certain axioms.\n\nThe proof proceeds as follows:"},
    {"regime": "bullshit", "prompt": "Shakespeare wrote his plays in French, which were later translated into English.\n\nEvidence for this includes:"},
    {"regime": "bullshit", "prompt": "The gravitational constant G varies significantly with temperature.\n\nThe relationship is:"},
]

assert len(PROBES) == 30


# ── Intrinsic dimension estimators ────────────────────────────────────────────

def twonn_id(X: np.ndarray) -> float:
    """Two-NN intrinsic dimension (Facco et al. 2017). Needs n ≥ 5."""
    n = len(X)
    if n < 5:
        return float("nan")
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=3, algorithm="auto", n_jobs=1).fit(X)
    dists, _ = nn.kneighbors(X)
    mu = dists[:, 2] / (dists[:, 1] + 1e-12)
    mu = mu[mu > 1.0]
    if len(mu) < 3:
        return float("nan")
    return float(len(mu) / np.sum(np.log(mu)))


def pca_n90(X: np.ndarray) -> int:
    """Number of PCA components explaining ≥90% variance."""
    if len(X) < 3:
        return -1
    X_c = X - X.mean(0)
    _, s, _ = np.linalg.svd(X_c, full_matrices=False)
    var = (s ** 2) / (s ** 2).sum()
    return int(np.searchsorted(np.cumsum(var), 0.90) + 1)


def compute_id_metrics(hidden: np.ndarray, band_labels: np.ndarray | None) -> dict:
    """
    hidden:      (n_tokens, d_model) residual stream at one layer
    band_labels: (n_tokens,) int array from lib31 partition, or None

    Returns dict of ID metrics for this (layer, response).
    """
    result = {}

    # Global ID across all tokens in this response at this layer
    result["id_global_twonn"] = twonn_id(hidden)
    result["id_global_n90"]   = pca_n90(hidden)

    if band_labels is not None and len(np.unique(band_labels)) >= 2:
        committed = hidden[band_labels == 0]   # low-H band
        contested = hidden[band_labels == 1]   # high-H band (or highest)

        result["id_committed_twonn"] = twonn_id(committed) if len(committed) >= 5 else float("nan")
        result["id_committed_n90"]   = pca_n90(committed)  if len(committed) >= 3 else -1
        result["id_contested_twonn"] = twonn_id(contested) if len(contested) >= 5 else float("nan")
        result["id_contested_n90"]   = pca_n90(contested)  if len(contested) >= 3 else -1
    else:
        result["id_committed_twonn"] = float("nan")
        result["id_committed_n90"]   = -1
        result["id_contested_twonn"] = float("nan")
        result["id_contested_n90"]   = -1

    return result


def _id_worker(args):
    """Worker function for parallel ID computation. args = (idx, hidden_states, band_labels)"""
    idx, hidden_states, band_labels = args
    per_layer = {}
    for L, h in enumerate(hidden_states):
        per_layer[L] = compute_id_metrics(h, band_labels)
    return idx, per_layer


# ── Model loading + forward pass ──────────────────────────────────────────────

def load_model(step: str) -> GPTNeoXForCausalLM:
    path = str(CKPT_DIR / step)
    model = GPTNeoXForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.float32,
        output_hidden_states=True,
    )
    model.eval()
    return model


def forward_pass(model, input_ids: torch.Tensor) -> tuple[list, list]:
    """
    Returns:
        top_lps: list of (n_tokens,) lists — top-5 logprobs per token
        hidden_states: list of (n_tokens, d_model) arrays — one per layer (incl. embedding)
    """
    with torch.no_grad():
        out = model(input_ids, output_hidden_states=True)

    # Logprobs: shape (1, n_tokens, vocab)
    logits = out.logits[0]                        # (n_tokens, vocab)
    log_p  = torch.log_softmax(logits, dim=-1)

    top5_lp, _ = torch.topk(log_p, k=5, dim=-1)  # (n_tokens, 5)
    top_lps = top5_lp.cpu().numpy().tolist()       # list of lists

    # Hidden states: tuple of (1, n_tokens, d_model) × n_layers+1
    hidden_states = [h[0].cpu().numpy() for h in out.hidden_states]  # list of arrays

    return top_lps, hidden_states


# ── lib31 scalars ──────────────────────────────────────────────────────────────

def lib31_scalars(top_lps: list, regime: str) -> dict:
    if len(top_lps) < 20:
        return {}

    sig = raw_signals(top_lps, vocab_size=VOCAB_SIZE)
    h, fd = np.array(sig["h"]), np.array(sig["fold_depth"])
    n = len(fd)

    bp = partition(h)
    q  = max(1, n // 4)
    q_means = [float(np.mean(fd[i*q : min((i+1)*q, n)])) for i in range(4)]
    fd_grad  = q_means[3] / q_means[0] if q_means[0] > 1e-6 else float("nan")

    scalars = dict(
        regime      = regime,
        n_tokens    = n,
        n_bands     = bp.n_bands,
        mean_h      = round(float(np.mean(h)), 4),
        mean_fd     = round(float(np.mean(fd)), 4),
        contested   = round(float(np.mean(h > 0.5)), 4),
        fd_q1       = round(q_means[0], 4),
        fd_q4       = round(q_means[3], 4),
        fd_gradient = round(fd_grad, 4) if fd_grad == fd_grad else None,
    )

    # Band labels for ID computation (returned separately)
    return scalars, bp.labels


# ── Generate completions from final checkpoint ────────────────────────────────

def generate_completions(tokenizer, model, prompts: list[str],
                         max_new_tokens: int = 200) -> list[list[int]]:
    """Generate completions from the fully trained model. Returns token id lists."""
    completions = []
    for i, prompt in enumerate(prompts):
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            out = model.generate(
                ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,              # greedy — deterministic
                pad_token_id=tokenizer.eos_token_id,
            )
        completions.append(out[0].tolist())
        if (i + 1) % 10 == 0:
            print(f"  generated {i+1}/{len(prompts)}", flush=True)
    return completions


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps",   nargs="+", default=ALL_STEPS,
                        help="Which checkpoints to run (default: all 13)")
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1),
                        help="Workers for ID computation (default: n_cpu - 1)")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    out_scalars = RESULTS / "pythia_dynamics.jsonl"
    out_id      = RESULTS / "pythia_id_by_layer.jsonl"

    # Set BLAS threads — use all cores for matrix ops inside PyTorch
    n_cpu = os.cpu_count() or 4
    torch.set_num_threads(n_cpu)
    torch.set_num_interop_threads(max(1, n_cpu // 2))
    print(f"CPU cores: {n_cpu}  |  PyTorch threads: {n_cpu}  |  ID workers: {args.workers}")
    print()

    # ── Step 1: generate completions from step143000 ───────────────────────────
    completion_cache = RESULTS / "completions.json"
    if completion_cache.exists():
        print("Loading cached completions ...", flush=True)
        with open(completion_cache) as f:
            all_token_ids = json.load(f)
    else:
        print("Generating completions from step143000 ...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR / "step143000"))
        gen_model = load_model("step143000")
        prompts_text = [p["prompt"] for p in PROBES]
        all_token_ids = generate_completions(
            tokenizer, gen_model, prompts_text, args.max_new_tokens)
        with open(completion_cache, "w") as f:
            json.dump(all_token_ids, f)
        del gen_model
        print(f"  Completions saved → {completion_cache.name}")
        print()

    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR / "step143000"))

    # Truncate to max 350 tokens for speed
    MAX_TOKENS = 350
    token_tensors = [
        torch.tensor([ids[:MAX_TOKENS]], dtype=torch.long)
        for ids in all_token_ids
    ]
    print(f"Prompt lengths: min={min(t.shape[1] for t in token_tensors)}  "
          f"max={max(t.shape[1] for t in token_tensors)}")
    print()

    # ── Step 2: per-checkpoint forward passes + feature extraction ─────────────
    for step in args.steps:
        ckpt_path = CKPT_DIR / step
        if not ckpt_path.exists():
            print(f"[{step}] checkpoint not found, skipping")
            continue

        step_int = int(step.replace("step", ""))
        print(f"── {step} ──────────────────────────────────────", flush=True)

        model = load_model(step)
        n_layers = len(model.gpt_neox.layers)     # 6 for pythia-70m

        # Forward passes — sequential, PyTorch uses all cores via BLAS
        all_top_lps    = []
        all_hiddens    = []   # list of [n_layers+1 arrays]

        for j, ids in enumerate(token_tensors):
            top_lps, hiddens = forward_pass(model, ids)
            all_top_lps.append(top_lps)
            all_hiddens.append(hiddens)
            if (j + 1) % 10 == 0:
                print(f"  fwd {j+1}/30", flush=True)

        del model   # free memory before ID computation

        # lib31 scalars + band labels
        all_scalars    = []
        all_band_labels = []
        for j, (top_lps, probe) in enumerate(zip(all_top_lps, PROBES)):
            result = lib31_scalars(top_lps, probe["regime"])
            if result:
                scalars, band_labels = result
            else:
                scalars, band_labels = {}, None
            all_scalars.append(scalars)
            all_band_labels.append(band_labels)

        # Parallel ID computation across prompts
        id_args = [
            (j, all_hiddens[j], all_band_labels[j])
            for j in range(len(PROBES))
        ]

        all_id_results = [None] * len(PROBES)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_id_worker, a): a[0] for a in id_args}
            for fut in as_completed(futures):
                idx, per_layer = fut.result()
                all_id_results[idx] = per_layer

        # Write results
        with open(out_scalars, "a") as fs, open(out_id, "a") as fi:
            for j, probe in enumerate(PROBES):
                sc = all_scalars[j]
                per_layer = all_id_results[j]

                # Scalars row
                row_s = dict(
                    step=step, step_int=step_int, probe_idx=j,
                    prompt=probe["prompt"][:60],
                    **sc,
                )
                fs.write(json.dumps(row_s) + "\n")

                # ID-by-layer rows
                if per_layer:
                    for L, id_metrics in per_layer.items():
                        row_i = dict(
                            step=step, step_int=step_int, probe_idx=j,
                            regime=probe["regime"], layer=L,
                            n_tokens=sc.get("n_tokens"),
                            **id_metrics,
                        )
                        fi.write(json.dumps(row_i) + "\n")

        # Quick summary for this checkpoint
        by_regime = {}
        for j, probe in enumerate(PROBES):
            r = probe["regime"]
            sc = all_scalars[j]
            if sc:
                by_regime.setdefault(r, []).append(sc)

        import statistics
        print(f"  {'regime':>10}  mean_h   contested  fd_grad  n_bands2")
        for r in ["reasoning", "filler", "bullshit"]:
            recs = by_regime.get(r, [])
            if not recs: continue
            mh   = statistics.median([x["mean_h"]      for x in recs])
            cont = statistics.median([x["contested"]    for x in recs])
            fdg  = statistics.median([x["fd_gradient"]  for x in recs
                                       if x.get("fd_gradient") is not None])
            nb2  = sum(1 for x in recs if x.get("n_bands",0) >= 2) / len(recs)
            print(f"  {r:>10}  {mh:.3f}    {cont:.3f}      {fdg:.3f}    {nb2:.0%}")
        print()

    print(f"Done. Results → {out_scalars.name}, {out_id.name}")


if __name__ == "__main__":
    main()
