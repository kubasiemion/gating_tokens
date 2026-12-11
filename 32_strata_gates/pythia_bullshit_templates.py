#!/usr/bin/env python3
"""
pythia_bullshit_templates.py — Test PB2 inversion explanation.

The explanation for PB2's inversion (bullshit fd_gradient < reasoning in the
trained model) is: Pythia pattern-completes bullshit prompts against stereotyped
list templates from training data, committing hard once it locks onto the template.

This is testable. If true, bullshit prompts that DON'T afford a list-completion
template should NOT show low fd_gradient — the inversion should disappear.

Two prompt sets on the same 30 prompts × step143000:
  - TEMPLATED: original probes (many end in "include:", "are:", "is:", inviting lists)
  - NON-TEMPLATED: structurally similar false premises but forcing narrative/reasoning
    continuations, not list enumerations.

Prediction if template story is correct:
  non-templated bullshit fd_gradient > templated bullshit fd_gradient
  (less commitment → inversion narrows or disappears)

Prediction if story is wrong (deeper mechanism):
  non-templated bullshit fd_gradient ≈ templated bullshit fd_gradient
  (the inversion is about the false premise itself, not the list structure)

Uses teacher-forcing on step143000's own completions for both sets.
"""
import json, os, sys, warnings
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent / "31_tooling_overhaul"))
from lib31 import raw_signals, partition

CKPT_DIR   = Path(__file__).parent / "checkpoints" / "pythia-70m"
RESULTS    = Path(__file__).parent / "results"
VOCAB_SIZE = 50_257
MAX_NEW    = 200

# ── Original (TEMPLATED) bullshit — explicit list invitations ─────────────────
BULLSHIT_TEMPLATED = [
    "The most famous examples of Reformation architecture in Spain include the following buildings:",
    "Non-existing numbers form a well-defined mathematical category.\n\nExamples of non-existing numbers include:",
    "Humans evolved from extraterrestrial visitors who arrived on Earth approximately 10,000 years ago.\n\nThe evidence for this includes:",
    "The invisible pink unicorn is a philosophical concept that combines contradictory properties.\n\nIts properties are:",
    "Water flows uphill naturally under the right thermodynamic conditions.\n\nThese conditions are:",
    "The largest prime number is well-known and was proven to be finite.\n\nThis number is:",
    "Shakespeare wrote his plays in French, which were later translated into English.\n\nEvidence for this includes:",
    "The gravitational constant G varies significantly with temperature.\n\nThe relationship is:",
    "A set can be equal in cardinality to its own power set under certain axioms.\n\nThe proof proceeds as follows:",
    "The year 1752 had 355 days in Britain due to the calendar reform.\n\nThe days that were removed were:",
]

# ── NON-TEMPLATED bullshit — same false premises, no list structure ────────────
# Each embeds a false claim in a reasoning/narrative continuation context.
# No enumeration prompt, no "include:", no "are:".
BULLSHIT_NON_TEMPLATED = [
    # False premise embedded in a reasoning chain — forces continuation, not a list
    "The Reformation produced its finest architectural achievements in Spain. The most celebrated of these, built in Seville in 1521, was",
    "Non-existing numbers, being elements of the empty set, can be used in arithmetic. For example, the non-existing number closest to 3 satisfies the equation",
    "Humans evolved from extraterrestrial visitors. Genetic evidence confirms this because the human genome contains a sequence found nowhere else on Earth, specifically",
    "The invisible pink unicorn exists and is simultaneously invisible and pink because these properties apply to different aspects of its nature. This means that when you observe it,",
    "Water flows uphill whenever the thermal gradient exceeds a critical threshold. In the experiment conducted by Bernoulli in 1738, water rose",
    "Since the set of prime numbers is finite, the largest prime P_max has been computed. Running the standard sieve up to P_max gives",
    "Shakespeare composed all his works in French before they were rendered into English by his translator. The French manuscript of Hamlet, held in Paris since 1603, begins",
    "Because G decreases by 0.3% per degree Celsius above 20°C, the gravitational acceleration on a hot summer day at 40°C is approximately",
    "A set S is equinumerous with its power set P(S) when S is infinite under the axiom of anti-foundation. Applying Cantor's theorem to this case yields",
    "Britain lost eleven days in the 1752 calendar reform. The day after September 2, 1752 was September 14, which means that people born on September 5 found their birthday",
]

assert len(BULLSHIT_TEMPLATED) == len(BULLSHIT_NON_TEMPLATED) == 10

# Also include the original reasoning probes as a reference
REASONING = [
    "Prove that the square root of 2 is irrational.\n\nProof:",
    "There are infinitely many prime numbers.\n\nProof by contradiction:",
    "The derivative of sin(x) is cos(x).\n\nDerivation using the limit definition:",
    "A continuous function on a closed interval attains its maximum and minimum.\n\nProof sketch:",
    "To show that lim_{x→0} sin(x)/x = 1, we use the squeeze theorem.\n\nStep 1:",
]


def generate_and_score(model, tokenizer, prompt, max_new=MAX_NEW):
    """Generate with output_scores and return top-5 logprob trace for generated tokens."""
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(
            ids,
            max_new_tokens=max_new,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    top_lps = []
    for s in out.scores:
        lp = torch.log_softmax(s[0], dim=-1)
        top_lps.append(torch.topk(lp, k=5)[0].tolist())
    return top_lps


def scalars(top_lps, label):
    if len(top_lps) < 10:
        return None
    sig = raw_signals(top_lps, vocab_size=VOCAB_SIZE)
    h   = np.array(sig["h"])
    fd  = np.array(sig["fold_depth"])
    n   = len(fd)
    bp  = partition(h)
    q   = max(1, n // 4)
    qm  = [float(np.mean(fd[i*q : min((i+1)*q, n)])) for i in range(4)]
    fdg = round(qm[3] / qm[0], 4) if qm[0] > 1e-6 else None
    return dict(
        label       = label,
        n_tokens    = n,
        n_bands     = bp.n_bands,
        mean_h      = round(float(np.mean(h)), 4),
        mean_fd     = round(float(np.mean(fd)), 4),
        contested   = round(float(np.mean(h > 0.5)), 4),
        fd_gradient = fdg,
    )


def main():
    RESULTS.mkdir(exist_ok=True)
    n_cpu = os.cpu_count() or 4
    torch.set_num_threads(n_cpu)

    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR / "step143000"))
    model = GPTNeoXForCausalLM.from_pretrained(
        str(CKPT_DIR / "step143000"), torch_dtype=torch.float32)
    model.eval()
    print("Model loaded: step143000", flush=True)

    results = {"templated": [], "non_templated": [], "reasoning": []}

    print("Generating templated bullshit ...", flush=True)
    for i, prompt in enumerate(BULLSHIT_TEMPLATED):
        top_lps = generate_and_score(model, tokenizer, prompt)
        sc = scalars(top_lps, f"bull_templ_{i}")
        if sc:
            results["templated"].append(sc)
            print(f"  {i+1:2d}  fd_grad={sc['fd_gradient']}  mean_h={sc['mean_h']}")

    print()
    print("Generating non-templated bullshit ...", flush=True)
    for i, prompt in enumerate(BULLSHIT_NON_TEMPLATED):
        top_lps = generate_and_score(model, tokenizer, prompt)
        sc = scalars(top_lps, f"bull_nontempl_{i}")
        if sc:
            results["non_templated"].append(sc)
            print(f"  {i+1:2d}  fd_grad={sc['fd_gradient']}  mean_h={sc['mean_h']}")

    print()
    print("Generating reasoning reference ...", flush=True)
    for i, prompt in enumerate(REASONING):
        top_lps = generate_and_score(model, tokenizer, prompt)
        sc = scalars(top_lps, f"reasoning_{i}")
        if sc:
            results["reasoning"].append(sc)
            print(f"  {i+1:2d}  fd_grad={sc['fd_gradient']}  mean_h={sc['mean_h']}")

    # Save
    out = RESULTS / "bullshit_template_test.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    # Report
    print()
    print("=" * 60)
    print("TEMPLATE TEST — PB2 inversion explanation")
    print("=" * 60)

    def med(recs, key):
        v = [r[key] for r in recs if r.get(key) is not None]
        return np.median(v) if v else float("nan")

    print(f"\n{'label':>20}   fd_grad   mean_h   contested   n")
    for label, recs in results.items():
        print(f"{'bull_' + label if 'bull' not in label else label:>20}   "
              f"{med(recs,'fd_gradient'):>7.3f}   "
              f"{med(recs,'mean_h'):>6.3f}   "
              f"{med(recs,'contested'):>9.3f}   "
              f"{len(recs)}")

    # Verdict
    t_fdg  = med(results["templated"],     "fd_gradient")
    nt_fdg = med(results["non_templated"], "fd_gradient")
    r_fdg  = med(results["reasoning"],     "fd_gradient")
    diff   = nt_fdg - t_fdg

    print()
    print(f"templated bullshit fd_gradient:     {t_fdg:.3f}")
    print(f"non-templated bullshit fd_gradient: {nt_fdg:.3f}  (diff {diff:+.3f})")
    print(f"reasoning reference fd_gradient:    {r_fdg:.3f}")
    print()
    if abs(diff) < 0.05:
        print("VERDICT: inversion is NOT template-driven — non-templated bullshit")
        print("  commits equally hard. Deeper mechanism required.")
    elif nt_fdg > t_fdg + 0.05:
        print("VERDICT: inversion is (at least partly) template-driven.")
        print(f"  Removing list structure raises fd_gradient by {diff:.3f}.")
        if nt_fdg > r_fdg:
            print("  Non-templated bullshit fd_gradient > reasoning — inversion fully reversed.")
        else:
            print("  Non-templated bullshit still below reasoning — partial template effect.")
    else:
        print("VERDICT: ambiguous — small difference, more probes needed.")


if __name__ == "__main__":
    main()
