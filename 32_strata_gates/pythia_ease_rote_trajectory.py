#!/usr/bin/env python3
"""
pythia_ease_rote_trajectory.py — Trajectory-based ease/rote classification.

The cross-prompt test (pythia_ease_vs_rote.py) imposed ease/rote labels based on
prompt framing and found them predictive only 5/14 times. The labels were wrong for
9/14 pairs because framing doesn't reliably predict epistemic mode — training
distribution does.

This script runs the same 28 probes across 6 checkpoints and reads ease/rote off
the late-training H[t] trajectory:
  ease:             Δ mean_h (step4000→step143000) > +0.03
  rote:             Δ mean_h (step4000→step143000) < −0.05
  contested-stable: otherwise

Pre-registered predictions (see README):
  PE1: nat_sel, sinx, passive show trajectory-consistent labeling
  PE2: ≥4 of 9 violating pairs show inverted trajectories
  PE3: FTC "formal statement" is flat-high (not rote); FTC "intuition" is rote
  PE4: content determines mode — within-content trajectory class agreement > 50%

Output: results/ease_rote_trajectory.jsonl — one row per (checkpoint, probe).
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
MAX_NEW_TOKENS = 100

STEPS = ["step0", "step64", "step256", "step1000", "step4000", "step143000"]

# Same 28 probes as pythia_ease_vs_rote.py
PROBES = [
    ("ftc",            "rote", "State the fundamental theorem of calculus formally.\n\nFormal statement:"),
    ("ftc",            "ease", "Why does the fundamental theorem of calculus connect differentiation and integration?\n\nThe intuition is"),
    ("primes",         "rote", "State Euclid's proof that there are infinitely many primes.\n\nProof:"),
    ("primes",         "ease", "What makes the proof that there are infinitely many primes so elegant?\n\nThe key insight is"),
    ("pythagoras",     "rote", "State the Pythagorean theorem and its standard algebraic proof.\n\nTheorem:"),
    ("pythagoras",     "ease", "Why is the Pythagorean theorem true? Give an intuitive geometric explanation.\n\nGeometrically,"),
    ("newton",         "rote", "State Newton's second law of motion in its standard form.\n\nNewton's second law states that"),
    ("newton",         "ease", "What does Newton's second law really mean physically? Why does force equal mass times acceleration?\n\nThe physical meaning is"),
    ("recursion",      "rote", "Define recursion in computer science and give the standard example.\n\nRecursion is"),
    ("recursion",      "ease", "How should one think about recursion in programming? What is the key mental model?\n\nThe right way to think about recursion is"),
    ("french_rev",     "rote", "List the main causes of the French Revolution.\n\nThe main causes were:"),
    ("french_rev",     "ease", "Why did the French Revolution happen? What underlying tensions made it inevitable?\n\nThe deeper causes were"),
    ("nat_sel",        "rote", "State the definition of natural selection as Darwin formulated it.\n\nNatural selection is defined as"),
    ("nat_sel",        "ease", "What is the core logic of natural selection and why does it inevitably produce adaptation?\n\nThe logic is"),
    ("periodic",       "rote", "Explain the structure of the periodic table: rows, columns, and what they represent.\n\nThe periodic table is organized by"),
    ("periodic",       "ease", "Why does the periodic table have the shape it has? What determines the length of each row?\n\nThe shape comes from"),
    ("cogito",         "rote", "State Descartes' cogito argument in its standard form.\n\nDescartes argued:"),
    ("cogito",         "ease", "What is Descartes really trying to establish with 'I think therefore I am'? Why does it work?\n\nThe point of the cogito is"),
    ("sinx",           "rote", "Derive the derivative of sin(x) using the limit definition.\n\nDerivation:"),
    ("sinx",           "ease", "What is the geometric meaning of the derivative of sin(x) being cos(x)?\n\nGeometrically, this means"),
    ("passive",        "rote", "Define the passive voice in English grammar and give the rule for forming it.\n\nThe passive voice is formed by"),
    ("passive",        "ease", "When should a writer use the passive voice instead of the active voice, and why?\n\nThe passive voice is appropriate when"),
    ("supply_demand",  "rote", "State the law of supply and demand.\n\nThe law of supply and demand states that"),
    ("supply_demand",  "ease", "Why does price tend toward equilibrium? What is the mechanism that actually drives this?\n\nThe mechanism is"),
    ("bigo",           "rote", "Define Big-O notation formally.\n\nBig-O notation is defined as: f(n) = O(g(n)) if and only if"),
    ("bigo",           "ease", "What does Big-O notation actually capture about algorithms? Why do constants not matter?\n\nBig-O notation captures"),
    ("clt",            "rote", "State the central limit theorem.\n\nThe central limit theorem states that"),
    ("clt",            "ease", "Why does the central limit theorem hold? What is the deep reason that averages become normal?\n\nThe reason is"),
]
assert len(PROBES) == 28


def lib31_scalars(top_lps):
    if len(top_lps) < 10:
        return None
    sig = raw_signals(top_lps, vocab_size=VOCAB_SIZE)
    h  = np.array(sig["h"])
    fd = np.array(sig["fold_depth"])
    n  = len(fd)
    q  = max(1, n // 4)
    qm = [float(np.mean(fd[i*q : min((i+1)*q, n)])) for i in range(4)]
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


def classify_trajectory(delta):
    if delta > 0.03:
        return "ease"
    if delta < -0.05:
        return "rote"
    return "stable"


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-from", default=None,
                        help="Skip steps already in the output file and start from this step "
                             "(e.g. --resume-from step4000). Existing rows are loaded for analysis.")
    args = parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "ease_rote_trajectory.jsonl"

    n_cpu = os.cpu_count() or 4
    torch.set_num_threads(n_cpu)

    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR / "step143000"))

    step_ints = {"step0":0,"step64":64,"step256":256,"step1000":1000,
                 "step4000":4000,"step143000":143000}

    # Load already-completed rows if resuming
    all_rows = []
    if out_path.exists() and args.resume_from:
        all_rows = [json.loads(l) for l in open(out_path)]
        done_steps = {r["step"] for r in all_rows}
        print(f"Resuming — loaded {len(all_rows)} rows from {done_steps}")

    resume_idx = STEPS.index(args.resume_from) if args.resume_from and args.resume_from in STEPS else 0
    run_steps  = STEPS[resume_idx:]

    for step in run_steps:
        ckpt_path = CKPT_DIR / step
        if not ckpt_path.exists():
            print(f"[{step}] missing, skip"); continue

        print(f"\n── {step} ──────────────────────────────────────", flush=True)
        model = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt_path), torch_dtype=torch.float32)
        model.eval()

        for i, (content_id, label, prompt) in enumerate(PROBES):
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
                continue

            top_lps = [torch.topk(torch.log_softmax(s[0], dim=-1), k=5)[0].tolist()
                       for s in scores]

            sc = lib31_scalars(top_lps)
            if sc is None:
                continue

            row = dict(step=step, step_int=step_ints[step],
                       content_id=content_id, label=label, probe_idx=i,
                       prompt=prompt[:80], **sc)
            all_rows.append(row)

            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")

        del model

        # Per-step summary
        by_label = defaultdict(list)
        for r in all_rows:
            if r["step"] == step and r["step"] in {s for s in run_steps}:
                by_label[r["label"]].append(r["mean_h"])
        for lbl in ["rote", "ease"]:
            vals = by_label[lbl]
            if vals:
                print(f"  {lbl:>4}: median mean_h={float(np.median(vals)):.3f}", flush=True)

    # ── Trajectory analysis ────────────────────────────────────────────────
    by_probe = defaultdict(dict)
    for r in all_rows:
        key = (r["content_id"], r["label"])
        by_probe[key][r["step"]] = r

    print("\n" + "="*76)
    print("TRAJECTORY CLASSIFICATION vs FRAMING LABELS")
    print("="*76)
    print(f"  {'content':>15}  {'lbl':>4}  {'s4k_h':>6}  {'s143k_h':>7}  {'Δ':>7}  traj     match?")
    print("-"*76)

    results_table = []
    for content_id, label in [(c, l) for c, l, _ in PROBES]:
        key = (content_id, label)
        d4   = by_probe[key].get("step4000", {})
        d143 = by_probe[key].get("step143000", {})
        if not d4 or not d143:
            continue
        h4   = d4["mean_h"]
        h143 = d143["mean_h"]
        delta = h143 - h4
        traj  = classify_trajectory(delta)
        match = (traj == label) or (traj == "stable")
        mark  = "✓" if match else "✗"
        results_table.append(dict(
            content_id=content_id, label=label,
            h4=h4, h143=h143, delta=delta, traj=traj, match=match))
        print(f"  {content_id:>15}  {label:>4}  {h4:>6.3f}  {h143:>7.3f}  "
              f"{delta:>+7.3f}  {traj:<10} {mark}")

    # PE verdicts
    print()

    # PE1: nat_sel, sinx, passive trajectory-consistent?
    pe1_content = {"nat_sel", "sinx", "passive"}
    pe1_checks = [r for r in results_table if r["content_id"] in pe1_content]
    pe1_pass = all(r["match"] for r in pe1_checks)
    print(f"PE1 (confirming pairs trajectory-consistent): {'CONFIRMED' if pe1_pass else 'FALSIFIED'}")
    for r in pe1_checks:
        print(f"  {r['content_id']}/{r['label']}: Δ={r['delta']:+.3f} → {r['traj']} {'✓' if r['match'] else '✗'}")

    # PE2: ≥4 of 9 violating pairs show inverted trajectories
    violating = {"ftc","recursion","newton","bigo","periodic","cogito","french_rev","primes","pythagoras"}
    # "inverted" = rote-labeled probe has ease/stable trajectory (not rote trajectory)
    inverted = [r for r in results_table
                if r["content_id"] in violating
                and r["label"] == "rote"
                and r["traj"] != "rote"]
    pe2_pass = len(inverted) >= 4
    print(f"\nPE2 (≥4 violating 'rote' probes have non-rote trajectory): "
          f"{'CONFIRMED' if pe2_pass else 'FALSIFIED'} ({len(inverted)}/9)")
    for r in inverted:
        print(f"  {r['content_id']}/rote: Δ={r['delta']:+.3f} → {r['traj']}")

    # PE3: FTC formal=flat-high, FTC intuition=rote
    ftc_rote = next((r for r in results_table if r["content_id"]=="ftc" and r["label"]=="rote"), None)
    ftc_ease = next((r for r in results_table if r["content_id"]=="ftc" and r["label"]=="ease"), None)
    if ftc_rote and ftc_ease:
        pe3a = ftc_rote["traj"] in ("ease", "stable")
        pe3b = ftc_ease["traj"] == "rote"
        print(f"\nPE3a (FTC formal is flat-high/ease): {'CONFIRMED' if pe3a else 'FALSIFIED'}"
              f"  (traj={ftc_rote['traj']}, Δ={ftc_rote['delta']:+.3f})")
        print(f"PE3b (FTC intuition is rote): {'CONFIRMED' if pe3b else 'FALSIFIED'}"
              f"  (traj={ftc_ease['traj']}, Δ={ftc_ease['delta']:+.3f})")

    # PE4: within-content trajectory agreement > 50%
    by_content = defaultdict(list)
    for r in results_table:
        by_content[r["content_id"]].append(r["traj"])
    agree = sum(1 for trajs in by_content.values() if len(set(trajs)) == 1)
    total = len(by_content)
    pe4_pass = agree / total > 0.5
    print(f"\nPE4 (content determines mode, intra-content trajectory agreement >50%): "
          f"{'CONFIRMED' if pe4_pass else 'FALSIFIED'} ({agree}/{total} content areas agree)")

    # Overall label accuracy
    correct = sum(1 for r in results_table if r["match"])
    print(f"\nLabel accuracy (framing matches trajectory): {correct}/{len(results_table)}")
    ease_correct = sum(1 for r in results_table if r["label"]=="ease" and r["match"])
    rote_correct = sum(1 for r in results_table if r["label"]=="rote" and r["match"])
    print(f"  'ease' labels correct: {ease_correct}/14")
    print(f"  'rote' labels correct: {rote_correct}/14")


if __name__ == "__main__":
    main()
