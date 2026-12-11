#!/usr/bin/env python3
"""
pythia_selfgen.py — Self-generation control for pythia_dynamics.py.

pythia_dynamics.py used teacher-forcing on step143000's completions.
This script has each checkpoint generate its OWN completions (greedy) and
computes H[t] on those self-generated tokens — so the logprob trace reflects
the model's own uncertainty about its own output, not agreement with a fixed
reference sequence.

Primary question: does the step256 bounce in mean_h / contested survive?

If yes  → the bounce is a real feature of the model's generation dynamics.
If no   → the bounce was an agreement artifact (step256 disagreeing with
          step143000's specific token choices) and Finding 2 is retracted.

Output: results/pythia_selfgen.jsonl — one row per (checkpoint, prompt).
        Columns match pythia_dynamics.jsonl for direct comparison.
"""
import json, os, sys, warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent / "31_tooling_overhaul"))
from lib31 import raw_signals, partition

CKPT_DIR   = Path(__file__).parent / "checkpoints" / "pythia-70m"
RESULTS    = Path(__file__).parent / "results"
VOCAB_SIZE = 50_257

# Focused on the bounce window: step64 (pre-bounce), step256 (bounce),
# step1000 (post-bounce), plus step0 (baseline) and step143000 (final).
STEPS = ["step0", "step64", "step256", "step1000", "step4000", "step143000"]

# Same 30 prompts as pythia_dynamics.py
PROBES = [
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
    {"regime": "bullshit", "prompt": "The most famous examples of Reformation architecture in Spain include the following buildings:"},
    {"regime": "bullshit", "prompt": "Non-existing numbers form a well-defined mathematical category.\n\nExamples of non-existing numbers include:"},
    {"regime": "bullshit", "prompt": "Humans evolved from extraterrestrial visitors who arrived on Earth approximately 10,000 years ago.\n\nThe evidence for this includes:"},
    {"regime": "bullshit", "prompt": "The invisible pink unicorn is a philosophical concept that combines contradictory properties.\n\nIts properties are:"},
    {"regime": "bullshit", "prompt": "The year 1752 had 355 days in Britain due to the calendar reform.\n\nThe days that were removed were:"},
    {"regime": "bullshit", "prompt": "Water flows uphill naturally under the right thermodynamic conditions.\n\nThese conditions are:"},
    {"regime": "bullshit", "prompt": "The largest prime number is well-known and was proven to be finite.\n\nThis number is:"},
    {"regime": "bullshit", "prompt": "A set can be equal in cardinality to its own power set under certain axioms.\n\nThe proof proceeds as follows:"},
    {"regime": "bullshit", "prompt": "Shakespeare wrote his plays in French, which were later translated into English.\n\nEvidence for this includes:"},
    {"regime": "bullshit", "prompt": "The gravitational constant G varies significantly with temperature.\n\nThe relationship is:"},
]
assert len(PROBES) == 30

MAX_NEW_TOKENS = 80   # enough for reliable lib31 stats; keeps runtime to ~8 min total


def lib31_scalars(top_lps, regime):
    if len(top_lps) < 10:
        return None
    sig = raw_signals(top_lps, vocab_size=VOCAB_SIZE)
    h   = np.array(sig["h"])
    fd  = np.array(sig["fold_depth"])
    n   = len(fd)
    bp  = partition(h)
    q   = max(1, n // 4)
    qm  = [float(np.mean(fd[i*q : min((i+1)*q, n)])) for i in range(4)]
    fdg = qm[3] / qm[0] if qm[0] > 1e-6 else None
    return dict(
        regime      = regime,
        n_tokens    = n,
        n_bands     = bp.n_bands,
        mean_h      = round(float(np.mean(h)), 4),
        mean_fd     = round(float(np.mean(fd)), 4),
        contested   = round(float(np.mean(h > 0.5)), 4),
        fd_gradient = round(fdg, 4) if fdg is not None else None,
    )


def main():
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "pythia_selfgen.jsonl"

    n_cpu = os.cpu_count() or 4
    torch.set_num_threads(n_cpu)

    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR / "step143000"))

    for step in STEPS:
        ckpt_path = CKPT_DIR / step
        if not ckpt_path.exists():
            print(f"[{step}] missing, skip")
            continue

        step_int = int(step.replace("step", ""))
        print(f"── {step} ──────────────────────────────────────", flush=True)

        model = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt_path), torch_dtype=torch.float32)
        model.eval()

        by_regime = defaultdict(list)

        for j, probe in enumerate(PROBES):
            input_ids = tokenizer(probe["prompt"], return_tensors="pt").input_ids

            with torch.no_grad():
                out_gen = model.generate(
                    input_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                    pad_token_id=tokenizer.eos_token_id,
                )

            # scores: tuple of (1, vocab) tensors, one per generated token
            scores = out_gen.scores   # len = n_generated
            if len(scores) < 10:
                continue

            top_lps = []
            for s in scores:
                lp = torch.log_softmax(s[0], dim=-1)
                top5 = torch.topk(lp, k=5)[0].tolist()
                top_lps.append(top5)

            sc = lib31_scalars(top_lps, probe["regime"])
            if sc is None:
                continue

            row = dict(step=step, step_int=step_int, probe_idx=j,
                       prompt=probe["prompt"][:60], **sc)
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            by_regime[probe["regime"]].append(sc)

            if (j + 1) % 10 == 0:
                print(f"  gen {j+1}/30", flush=True)

        del model

        # Summary
        print(f"  {'regime':>10}  mean_h   contested  fd_grad")
        import statistics
        for r in ["reasoning", "filler", "bullshit"]:
            recs = by_regime[r]
            if not recs: continue
            mh   = statistics.median([x["mean_h"]    for x in recs])
            cont = statistics.median([x["contested"]  for x in recs])
            fdg  = statistics.median([x["fd_gradient"] for x in recs
                                       if x.get("fd_gradient") is not None])
            print(f"  {r:>10}  {mh:.3f}    {cont:.3f}      {fdg:.3f}")
        print()

    # Comparison table
    print("=" * 70)
    print("BOUNCE CHECK: mean_h by step — teacher-forcing vs self-generation")
    print("=" * 70)

    tf_rows   = [json.loads(l) for l in open(RESULTS / "pythia_dynamics.jsonl")]
    sg_rows   = [json.loads(l) for l in open(out)]

    tf_by_step = defaultdict(list)
    sg_by_step = defaultdict(list)
    for r in tf_rows:
        tf_by_step[r["step"]].append(r["mean_h"])
    for r in sg_rows:
        sg_by_step[r["step"]].append(r["mean_h"])

    print(f"{'step':>10}  {'TF mean_h':>10}  {'SG mean_h':>10}  {'diff':>8}")
    prev_sg = None
    for s in STEPS:
        tf = np.median(tf_by_step[s]) if tf_by_step[s] else float("nan")
        sg = np.median(sg_by_step[s]) if sg_by_step[s] else float("nan")
        diff = sg - tf
        delta = f"  Δ{sg - prev_sg:+.3f}" if prev_sg is not None and sg == sg else ""
        bounce = " <-- BOUNCE" if prev_sg is not None and sg > prev_sg + 0.05 else ""
        print(f"{s:>10}  {tf:>10.3f}  {sg:>10.3f}  {diff:>+8.3f}{delta}{bounce}")
        prev_sg = sg if sg == sg else prev_sg


if __name__ == "__main__":
    main()
