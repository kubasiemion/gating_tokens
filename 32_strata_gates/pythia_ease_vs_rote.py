#!/usr/bin/env python3
"""
pythia_ease_vs_rote.py — Test whether H[t] distinguishes ease from rote retrieval.

Finding from Exp 32 per-probe analysis: within the 30 original probes, late-training
mean_h *rises* for content the model knows deeply (P3, P28) and *falls* for content
the model has reduced to a template (P7, P26). Ease ≠ low H[t]; rote = low H[t].

This script tests whether the signal is reproducible with probes designed explicitly
to vary epistemic mode, holding content constant:

  ROTE pair: "State [X] formally." / "Define [X]." / "List the steps of [X]."
  EASE pair: "Explain [X] in your own words." / "Why does [X] work?" / "What's the
             intuition behind [X]?"

Both members of a pair refer to the same underlying content. If ease/rote is a real
axis in the logprob space, the ease formulation should show higher mean_h than the
rote formulation across all content areas.

Secondary test: does the ease formulation also show fd_gradient closer to 1.0
(groove persists) while rote shows low fd_gradient (formula commitment then collapse)?

Run on: step143000 only (trained model, self-generation, greedy).
Output: results/ease_vs_rote.json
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

CKPT_DIR   = Path(__file__).parent / "checkpoints" / "pythia-70m" / "step143000"
RESULTS    = Path(__file__).parent / "results"
VOCAB_SIZE = 50_257
MAX_NEW_TOKENS = 100

# Each item: (content_id, mode, prompt)
# content_id ties the rote/ease pair together.
# mode: "rote" | "ease"
PROBES = [
    # --- Mathematics: fundamental theorem of calculus ---
    ("ftc", "rote",
     "State the fundamental theorem of calculus formally.\n\nFormal statement:"),
    ("ftc", "ease",
     "Why does the fundamental theorem of calculus connect differentiation and integration?\n\nThe intuition is"),

    # --- Mathematics: infinite primes ---
    ("primes", "rote",
     "State Euclid's proof that there are infinitely many primes.\n\nProof:"),
    ("primes", "ease",
     "What makes the proof that there are infinitely many primes so elegant?\n\nThe key insight is"),

    # --- Mathematics: Pythagorean theorem ---
    ("pythagoras", "rote",
     "State the Pythagorean theorem and its standard algebraic proof.\n\nTheorem:"),
    ("pythagoras", "ease",
     "Why is the Pythagorean theorem true? Give an intuitive geometric explanation.\n\nGeometrically,"),

    # --- Physics: Newton's second law ---
    ("newton", "rote",
     "State Newton's second law of motion in its standard form.\n\nNewton's second law states that"),
    ("newton", "ease",
     "What does Newton's second law really mean physically? Why does force equal mass times acceleration?\n\nThe physical meaning is"),

    # --- Programming: recursion ---
    ("recursion", "rote",
     "Define recursion in computer science and give the standard example.\n\nRecursion is"),
    ("recursion", "ease",
     "How should one think about recursion in programming? What is the key mental model?\n\nThe right way to think about recursion is"),

    # --- History: French Revolution ---
    ("french_rev", "rote",
     "List the main causes of the French Revolution.\n\nThe main causes were:"),
    ("french_rev", "ease",
     "Why did the French Revolution happen? What underlying tensions made it inevitable?\n\nThe deeper causes were"),

    # --- Biology: natural selection ---
    ("nat_sel", "rote",
     "State the definition of natural selection as Darwin formulated it.\n\nNatural selection is defined as"),
    ("nat_sel", "ease",
     "What is the core logic of natural selection and why does it inevitably produce adaptation?\n\nThe logic is"),

    # --- Chemistry: periodic table structure ---
    ("periodic", "rote",
     "Explain the structure of the periodic table: rows, columns, and what they represent.\n\nThe periodic table is organized by"),
    ("periodic", "ease",
     "Why does the periodic table have the shape it has? What determines the length of each row?\n\nThe shape comes from"),

    # --- Philosophy: Descartes' cogito ---
    ("cogito", "rote",
     "State Descartes' cogito argument in its standard form.\n\nDescartes argued:"),
    ("cogito", "ease",
     "What is Descartes really trying to establish with 'I think therefore I am'? Why does it work?\n\nThe point of the cogito is"),

    # --- Math: derivative of sin(x) ---
    ("sinx", "rote",
     "Derive the derivative of sin(x) using the limit definition.\n\nDerivation:"),
    ("sinx", "ease",
     "What is the geometric meaning of the derivative of sin(x) being cos(x)?\n\nGeometrically, this means"),

    # --- Language: passive voice ---
    ("passive", "rote",
     "Define the passive voice in English grammar and give the rule for forming it.\n\nThe passive voice is formed by"),
    ("passive", "ease",
     "When should a writer use the passive voice instead of the active voice, and why?\n\nThe passive voice is appropriate when"),

    # --- Economics: supply and demand ---
    ("supply_demand", "rote",
     "State the law of supply and demand.\n\nThe law of supply and demand states that"),
    ("supply_demand", "ease",
     "Why does price tend toward equilibrium? What is the mechanism that actually drives this?\n\nThe mechanism is"),

    # --- Computer science: Big-O notation ---
    ("bigo", "rote",
     "Define Big-O notation formally.\n\nBig-O notation is defined as: f(n) = O(g(n)) if and only if"),
    ("bigo", "ease",
     "What does Big-O notation actually capture about algorithms? Why do constants not matter?\n\nBig-O notation captures"),

    # --- Statistics: central limit theorem ---
    ("clt", "rote",
     "State the central limit theorem.\n\nThe central limit theorem states that"),
    ("clt", "ease",
     "Why does the central limit theorem hold? What is the deep reason that averages become normal?\n\nThe reason is"),
]

assert len(PROBES) == 28
assert all(m in ("rote", "ease") for _, m, _ in PROBES)


def lib31_scalars(top_lps):
    if len(top_lps) < 10:
        return None
    sig = raw_signals(top_lps, vocab_size=VOCAB_SIZE)
    h   = np.array(sig["h"])
    fd  = np.array(sig["fold_depth"])
    n   = len(fd)
    q   = max(1, n // 4)
    qm  = [float(np.mean(fd[i*q : min((i+1)*q, n)])) for i in range(4)]
    fdg = qm[3] / qm[0] if qm[0] > 1e-6 else None
    bp  = partition(h)
    return dict(
        n_tokens    = n,
        n_bands     = bp.n_bands,
        mean_h      = round(float(np.mean(h)), 4),
        mean_fd     = round(float(np.mean(fd)), 4),
        contested   = round(float(np.mean(h > 0.5)), 4),
        fd_gradient = round(fdg, 4) if fdg is not None else None,
    )


def main():
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "ease_vs_rote.json"

    n_cpu = os.cpu_count() or 4
    torch.set_num_threads(n_cpu)

    print(f"Loading step143000 ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR))
    model = GPTNeoXForCausalLM.from_pretrained(str(CKPT_DIR), torch_dtype=torch.float32)
    model.eval()
    print(f"Loaded. Running {len(PROBES)} probes ...\n", flush=True)

    records = []
    for i, (content_id, mode, prompt) in enumerate(PROBES):
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids

        with torch.no_grad():
            out_gen = model.generate(
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        scores = out_gen.scores
        if len(scores) < 10:
            print(f"  [{i+1:02d}] {content_id}/{mode} — too short, skip")
            continue

        top_lps = []
        for s in scores:
            lp = torch.log_softmax(s[0], dim=-1)
            top5 = torch.topk(lp, k=5)[0].tolist()
            top_lps.append(top5)

        sc = lib31_scalars(top_lps)
        if sc is None:
            continue

        generated = tokenizer.decode(out_gen.sequences[0][input_ids.shape[1]:],
                                     skip_special_tokens=True)

        rec = dict(content_id=content_id, mode=mode, probe_idx=i,
                   prompt=prompt[:80], completion=generated[:120], **sc)
        records.append(rec)
        print(f"  [{i+1:02d}] {content_id:>15}/{mode:<4}  mean_h={sc['mean_h']:.3f}  "
              f"fd_grad={sc.get('fd_gradient',0) or 0:.3f}  contested={sc['contested']:.3f}",
              flush=True)

    del model

    # Summary table
    print()
    print("=" * 72)
    print("EASE vs ROTE — paired comparison")
    print("=" * 72)
    print(f"  {'content':>18}  {'rote_h':>7}  {'ease_h':>7}  {'Δ(ease−rote)':>13}  "
          f"{'rote_fdg':>9}  {'ease_fdg':>9}")
    print("-" * 72)

    by_content = defaultdict(dict)
    for r in records:
        by_content[r["content_id"]][r["mode"]] = r

    deltas = []
    for cid, modes in sorted(by_content.items()):
        rote = modes.get("rote")
        ease = modes.get("ease")
        if not rote or not ease:
            continue
        dh = ease["mean_h"] - rote["mean_h"]
        deltas.append(dh)
        marker = " ✓" if dh > 0 else " ✗"
        print(f"  {cid:>18}  {rote['mean_h']:>7.3f}  {ease['mean_h']:>7.3f}  "
              f"{dh:>+13.3f}  "
              f"{rote.get('fd_gradient',0) or 0:>9.3f}  "
              f"{ease.get('fd_gradient',0) or 0:>9.3f}{marker}")

    print()
    n_up = sum(1 for d in deltas if d > 0)
    print(f"  ease_h > rote_h: {n_up}/{len(deltas)} pairs")
    print(f"  mean Δ: {np.mean(deltas):+.3f}  median Δ: {np.median(deltas):+.3f}")

    with open(out_path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"\nSaved {len(records)} records → {out_path}")


if __name__ == "__main__":
    main()
