"""
Exp 30 — null and surrogate baselines.

Every reported step-function or δ must beat these three nulls or it's pareidolia.

Null 1 — Shuffled gate trains (CPU, from results.jsonl):
    Shuffle the spike train, recompute T_dom. Distribution across all runs
    gives the T_dom null distribution. Reported T_dom must exceed the 95th
    percentile of this distribution.

Null 2 — Phase-randomized surrogates (CPU, from results.jsonl):
    FFT the spike train, randomize phases while preserving the power spectrum,
    IFFT, threshold, recompute T_dom. Tests whether spectral structure is
    real or an artifact of the power spectrum shape.

Null 3 — Random-init model (GPU required):
    Generate from a randomly initialized Pythia-1B (no training), measure
    T_dom. Run on GPU separately: python null_baselines.py --random-init

Usage:
    python null_baselines.py                   # Nulls 1 and 2 from results.jsonl
    python null_baselines.py --phase2          # Same for checkpoint_results.jsonl
    python null_baselines.py --random-init     # Null 3 (GPU required)
    python null_baselines.py --n-surrogates 500
"""

import argparse
import json
import sys

import numpy as np

from lib import (gate_spike_train, gate_frac, schuster_periodogram,
                 GATE_FRAC_MIN, compute_H_trace)

N_SURROGATES_DEFAULT = 200
RNG_SEED = 42


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_raw_spike_trains(records):
    """
    Reconstruct gate spike trains from summarised records.
    Returns list of (alpha, prompt_key, run, spike_train) tuples.
    Only returns reliable records (gate_frac >= GATE_FRAC_MIN).
    """
    results = []
    for r in records:
        if not r.get("T_dom_reliable", False):
            continue
        # Reconstruct H trace from burst_centers — we only have burst_centers,
        # not the full H trace. We need the raw logprobs for a full reconstruction.
        # Without raw files, we can only test the distribution of T_dom from stored values.
        results.append(r)
    return results


def null_shuffle(spike_train, n_surrogates, rng):
    """Shuffle spike train n_surrogates times, return T_dom distribution."""
    T_doms = []
    spikes = spike_train.copy()
    for _ in range(n_surrogates):
        rng.shuffle(spikes)
        gf = gate_frac(spikes)
        if gf >= GATE_FRAC_MIN:
            result = schuster_periodogram(spikes)
            if result["T_dom"] is not None and not np.isnan(result["T_dom"]):
                T_doms.append(result["T_dom"])
    return T_doms


def null_phase_randomize(spike_train, n_surrogates, rng):
    """
    Phase-randomized surrogates: preserve power spectrum, randomize phases.
    Returns T_dom distribution.
    """
    N = len(spike_train)
    spikes_f = np.fft.rfft(spike_train.astype(float))
    amplitudes = np.abs(spikes_f)
    T_doms = []
    for _ in range(n_surrogates):
        phases = rng.uniform(0, 2 * np.pi, len(spikes_f))
        surrogate_f = amplitudes * np.exp(1j * phases)
        surrogate = np.fft.irfft(surrogate_f, n=N)
        # Threshold at median to get a binary spike train
        theta = float(np.median(surrogate))
        surrogate_spikes = (surrogate > theta).astype(np.int32)
        gf = gate_frac(surrogate_spikes)
        if gf >= GATE_FRAC_MIN:
            result = schuster_periodogram(surrogate_spikes)
            if result["T_dom"] is not None and not np.isnan(result["T_dom"]):
                T_doms.append(result["T_dom"])
    return T_doms


def reconstruct_spike_train(n_tokens, burst_sizes, burst_centers, otsu_theta=None):
    """
    Approximate spike train reconstruction from burst_centers and burst_sizes.
    Places burst_sizes[i] consecutive spikes centred at burst_centers[i].
    """
    spikes = np.zeros(n_tokens, dtype=np.int32)
    for size, center in zip(burst_sizes, burst_centers):
        start = max(0, center - size // 2)
        for k in range(size):
            if start + k < n_tokens:
                spikes[start + k] = 1
    return spikes


def run_nulls(records, n_surrogates, label=""):
    rng = np.random.default_rng(RNG_SEED)
    reliable = [r for r in records if r.get("T_dom_reliable", False)
                and r["T_dom"] is not None]
    if not reliable:
        print(f"No reliable records in {label}. Run the sweep first.")
        return

    print(f"\n── {label}: {len(reliable)} reliable records, "
          f"{n_surrogates} surrogates each\n")

    all_shuffle_T = []
    all_phase_T = []
    real_T_doms = []

    for r in reliable:
        if not r["burst_sizes"] or not r["burst_centers"]:
            continue
        spikes = reconstruct_spike_train(r["n_tokens"], r["burst_sizes"],
                                         r["burst_centers"])
        if gate_frac(spikes) < GATE_FRAC_MIN:
            continue

        real_T_doms.append(r["T_dom"])

        shuffle_T = null_shuffle(spikes, n_surrogates, rng)
        phase_T = null_phase_randomize(spikes, n_surrogates, rng)

        all_shuffle_T.extend(shuffle_T)
        all_phase_T.extend(phase_T)

    if not real_T_doms:
        print("Could not reconstruct spike trains from stored summaries.")
        print("For exact null comparison, re-run with raw logprob files present.")
        return

    real_arr = np.array(real_T_doms)
    print(f"Real T_dom: mean={real_arr.mean():.1f}  "
          f"median={np.median(real_arr):.1f}  "
          f"std={real_arr.std():.1f}  n={len(real_arr)}")

    if all_shuffle_T:
        sh = np.array(all_shuffle_T)
        p95 = np.percentile(sh, 95)
        frac_real_above = (real_arr > p95).mean()
        print(f"\nNull 1 (shuffle):  median={np.median(sh):.1f}  "
              f"95th pct={p95:.1f}")
        print(f"  Real T_dom > null 95th pct: {frac_real_above*100:.0f}% of runs")
        if frac_real_above > 0.5:
            print("  PASS: real T_dom exceeds shuffle null")
        else:
            print("  FAIL: real T_dom NOT distinguishable from shuffled null")

    if all_phase_T:
        ph = np.array(all_phase_T)
        p95_ph = np.percentile(ph, 95)
        frac_real_above_ph = (real_arr > p95_ph).mean()
        print(f"\nNull 2 (phase-rand): median={np.median(ph):.1f}  "
              f"95th pct={p95_ph:.1f}")
        print(f"  Real T_dom > null 95th pct: {frac_real_above_ph*100:.0f}% of runs")
        if frac_real_above_ph > 0.5:
            print("  PASS: real T_dom exceeds phase-randomized null")
        else:
            print("  FAIL: real T_dom NOT distinguishable from phase-randomized null")


def run_random_init(n_surrogates):
    """Null 3: randomly initialized model. Requires GPU."""
    try:
        import torch
        from nnsight import LanguageModel
        from lib import summarise_run
    except ImportError as e:
        print(f"GPU dependencies not available: {e}")
        sys.exit(1)

    print("\n── Null 3: random-init Pythia-1B")
    print("Loading randomly initialized model (no trained weights)...")

    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, AutoTokenizer
    config = GPTNeoXConfig.from_pretrained("EleutherAI/pythia-1b")
    raw_model = GPTNeoXForCausalLM(config).half().cuda()
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-1b")

    model = LanguageModel(raw_model, tokenizer=tokenizer)

    prompts = {
        "irrational": "Prove that the square root of 2 is irrational.",
        "counting": (
            "Count from 0 up to 3. Use the format:\n"
            "State is [N]\nIncrementing to [N+1]\nState is [N+1]\n"
            "Continue as long as possible while maintaining perfect logical consistency."
        ),
    }

    for pk, prompt in prompts.items():
        T_doms = []
        for run in range(n_surrogates):
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
            generated = input_ids.clone()
            lps = []
            with torch.no_grad():
                for _ in range(200):
                    with model.trace(generated, scan=False, validate=False):
                        logits = model.embed_out.output.save()
                    next_logits = logits.value[0, -1].float()
                    lp = torch.log_softmax(next_logits, dim=-1)
                    top_lps, _ = lp.topk(5)
                    lps.append(top_lps.cpu().tolist())
                    next_tok = next_logits.argmax().unsqueeze(0).unsqueeze(0)
                    generated = torch.cat([generated, next_tok.long().cpu()], dim=1)

            rec = summarise_run(lps, alpha=1.0, prompt_key=pk, run_idx=run)
            if rec["T_dom_reliable"] and rec["T_dom"] is not None:
                T_doms.append(rec["T_dom"])

        if T_doms:
            arr = np.array(T_doms)
            print(f"  {pk}: T_dom mean={arr.mean():.1f}  "
                  f"median={np.median(arr):.1f}  n={len(arr)}")
        else:
            print(f"  {pk}: no reliable T_dom measurements (gate_frac < 0.05 throughout)")
            print("  → random-init model never enters structured generation (expected)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2", action="store_true",
                        help="Use checkpoint_results.jsonl instead of results.jsonl")
    parser.add_argument("--random-init", action="store_true",
                        help="Run Null 3 (GPU required)")
    parser.add_argument("--n-surrogates", type=int, default=N_SURROGATES_DEFAULT)
    args = parser.parse_args()

    if args.random_init:
        run_random_init(args.n_surrogates)
        return

    path = "checkpoint_results.jsonl" if args.phase2 else "results.jsonl"
    label = "Phase 2 checkpoint sweep" if args.phase2 else "Phase 1 α sweep"

    try:
        records = load_jsonl(path)
    except FileNotFoundError:
        print(f"{path} not found.")
        sys.exit(1)

    run_nulls(records, args.n_surrogates, label)


if __name__ == "__main__":
    main()
