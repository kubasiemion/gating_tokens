#!/usr/bin/env python3
"""
animal_alphabet.py — Sub-41k: animal-alphabet probe.

Text: "L - [animal], [adj] and [adj]," for each letter A-Z.
Two constraints per entry:
  - orthographic: animal must start with letter L
  - categorical:  animal must be a real animal

Measures H at the first token of each animal name across checkpoints.
Checks whether the top-1 predicted token starts with the correct letter.
Control: same template with animals rotated one position (B gets A's animal, etc.)
so the orthographic constraint is violated by construction.

Usage (from 41_percolation/):
    python3 sub41k_animal_alphabet/animal_alphabet.py --device cuda
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

HERE    = Path(__file__).parent
EXP_DIR = HERE.parent.parent
OUT_DIR = HERE / "results"
sys.path.insert(0, str(EXP_DIR / "31_tooling_overhaul"))

from lib32 import raw_signals, detect_gates, span_stats, THETA_GATE, THETA_PROM, THETA_LOW

CKPT_BASE   = EXP_DIR / "32_strata_gates" / "checkpoints"
MODEL_SIZES = {"70m": "pythia-70m", "160m": "pythia-160m"}
CHECKPOINTS = ["step1000", "step4000", "step143000"]

# (letter, animal, adj1, adj2)
# Animals chosen for broad coverage; some letters (I, Q, U, X, Y) are deliberately hard.
ALPHABET = [
    ("A", "antelope",   "slender",    "agile"),
    ("B", "bear",       "strong",     "furry"),
    ("C", "cat",        "curious",    "quiet"),
    ("D", "dog",        "loyal",      "playful"),
    ("E", "elephant",   "massive",    "wise"),
    ("F", "fox",        "clever",     "sly"),
    ("G", "goat",       "nimble",     "stubborn"),
    ("H", "horse",      "swift",      "graceful"),
    ("I", "ibis",       "tall",       "wading"),
    ("J", "jaguar",     "spotted",    "fierce"),
    ("K", "kangaroo",   "bouncy",     "pouched"),
    ("L", "lion",       "proud",      "maned"),
    ("M", "monkey",     "clever",     "nimble"),
    ("N", "newt",       "small",      "amphibious"),
    ("O", "owl",        "silent",     "nocturnal"),
    ("P", "parrot",     "colorful",   "talkative"),
    ("Q", "quail",      "small",      "speckled"),
    ("R", "rabbit",     "soft",       "hopping"),
    ("S", "snake",      "long",       "slithering"),
    ("T", "tiger",      "striped",    "fierce"),
    ("U", "urchin",     "spiny",      "slow"),
    ("V", "viper",      "venomous",   "coiled"),
    ("W", "wolf",       "howling",    "wild"),
    ("X", "xenops",     "tiny",       "tropical"),
    ("Y", "yak",        "shaggy",     "highland"),
    ("Z", "zebra",      "striped",    "grazing"),
]

EASY = set("ABCDEFGHLMOPRSTWZ")   # model should know these reliably
HARD = set("IJKNQUVXY")           # rare or uncommon animals

# ── Text builders ──────────────────────────────────────────────────────────────

def build_text(entries) -> str:
    lines = ["Let us find and describe an animal for each letter of an alphabet:"]
    for letter, animal, adj1, adj2 in entries:
        lines.append(f"{letter} - {animal}, {adj1} and {adj2},")
    return "\n".join(lines)

def build_rotated_text() -> str:
    """Control: rotate animals by 1 — A gets B's animal, B gets C's, etc.
    Every animal name starts with the WRONG letter by construction."""
    rotated = [(ALPHABET[i][0],) + ALPHABET[(i + 1) % 26][1:]
               for i in range(26)]
    return build_text(rotated)

# ── Token-span search ──────────────────────────────────────────────────────────

def find_span(ids: list, target: list) -> int | None:
    """Return start index of first occurrence of target in ids, or None."""
    n = len(target)
    for i in range(len(ids) - n + 1):
        if ids[i:i + n] == target:
            return i
    return None

# ── Forward pass ───────────────────────────────────────────────────────────────

@torch.no_grad()
def forward_signals(text: str, model, tokenizer, device) -> dict:
    ids    = tokenizer(text)["input_ids"]
    toks   = tokenizer.convert_ids_to_tokens(ids)
    id_t   = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    logits = model(id_t).logits[0].float()
    lp     = F.log_softmax(logits, dim=-1)

    n = len(ids)
    H = np.zeros(n, dtype=np.float64)
    for t in range(n - 1):
        H[t] = float(-lp[t, ids[t + 1]])

    top5_vals, top5_ids = torch.topk(lp, k=5, dim=-1)
    sig = raw_signals(top5_vals.cpu().numpy().tolist())

    return dict(
        ids        =ids,
        toks       =toks,
        H          =H,
        margin     =sig["margin"],
        varentropy =sig["varentropy"],
        lp         =lp.cpu(),              # keep for top-1 decoding
        top5_ids   =top5_ids.cpu().numpy(),
    )

# ── Per-entry analysis ─────────────────────────────────────────────────────────

def analyse_entry(fwd: dict, letter: str, animal: str, adj1: str, adj2: str,
                  tokenizer) -> dict | None:
    """
    Locate the animal name and adjectives in the token stream.
    Return per-entry stats, or None if any span is not found.
    """
    ids    = fwd["ids"]
    H      = fwd["H"]
    lp     = fwd["lp"]
    top5   = fwd["top5_ids"]

    # Animal span: " {animal}" with leading space
    animal_ids  = tokenizer(f" {animal}")["input_ids"]
    animal_pos  = find_span(ids, animal_ids)
    if animal_pos is None:
        return None

    adj1_ids = tokenizer(f" {adj1}")["input_ids"]
    adj2_ids = tokenizer(f" {adj2}")["input_ids"]
    # Search after the animal position to avoid matching the same word elsewhere
    adj1_pos = find_span(ids[animal_pos + len(animal_ids):], adj1_ids)
    adj2_pos = find_span(ids[animal_pos + len(animal_ids):], adj2_ids)
    if adj1_pos is not None:
        adj1_pos += animal_pos + len(animal_ids)
    if adj2_pos is not None:
        adj2_pos += animal_pos + len(animal_ids)

    # H at the first token of the animal name (surprisal of ids[animal_pos])
    pred_pos = animal_pos - 1
    H_animal = float(H[pred_pos]) if pred_pos >= 0 else float("nan")

    # Does the top-1 predicted token start with the correct letter?
    top1_id  = int(top5[pred_pos, 0]) if pred_pos >= 0 else -1
    top1_str = tokenizer.decode([top1_id]).lstrip() if top1_id >= 0 else ""
    top1_correct_letter = (top1_str[:1].lower() == letter.lower()) if top1_str else False

    # Does any of the top-5 predicted tokens start with the correct letter?
    top5_strs = [tokenizer.decode([int(tid)]).lstrip() for tid in top5[pred_pos]]
    any_top5_correct_letter = any(s[:1].lower() == letter.lower() for s in top5_strs)

    # Top-1 decoded (full, for inspection)
    top1_decoded = tokenizer.decode([top1_id])

    # H at first adj1 token
    H_adj1 = float(H[adj1_pos - 1]) if adj1_pos and adj1_pos > 0 else float("nan")
    H_adj2 = float(H[adj2_pos - 1]) if adj2_pos and adj2_pos > 0 else float("nan")

    return dict(
        letter              =letter,
        animal              =animal,
        animal_pos          =animal_pos,
        H_animal            =H_animal,
        margin_animal       =float(fwd["margin"][pred_pos]),
        varentropy_animal   =float(fwd["varentropy"][pred_pos]),
        top1_decoded        =top1_decoded,
        top1_correct_letter =top1_correct_letter,
        any_top5_correct    =any_top5_correct_letter,
        H_adj1              =H_adj1,
        H_adj2              =H_adj2,
        H_adj_mean          =float(np.nanmean([H_adj1, H_adj2])),
        is_easy             =(letter in EASY),
    )

# ── Aggregate ──────────────────────────────────────────────────────────────────

def aggregate(entries: list[dict]) -> dict:
    def mean(vals): return float(np.nanmean(vals)) if vals else float("nan")

    H_all   = [e["H_animal"]  for e in entries]
    H_easy  = [e["H_animal"]  for e in entries if     e["is_easy"]]
    H_hard  = [e["H_animal"]  for e in entries if not e["is_easy"]]
    H_adj   = [e["H_adj_mean"] for e in entries]
    orth    = [e["top1_correct_letter"] for e in entries]
    orth_e  = [e["top1_correct_letter"] for e in entries if     e["is_easy"]]
    orth_h  = [e["top1_correct_letter"] for e in entries if not e["is_easy"]]
    top5    = [e["any_top5_correct"]    for e in entries]

    return dict(
        H_animal_mean      =mean(H_all),
        H_animal_easy      =mean(H_easy),
        H_animal_hard      =mean(H_hard),
        H_adj_mean         =mean(H_adj),
        orth_acc           =mean(orth),
        orth_acc_easy      =mean(orth_e),
        orth_acc_hard      =mean(orth_h),
        top5_orth_acc      =mean(top5),
        n_entries          =len(entries),
    )

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",  default=None)
    parser.add_argument("--sizes",   nargs="+", default=list(MODEL_SIZES),
                        choices=list(MODEL_SIZES))
    parser.add_argument("--steps",   nargs="+", default=CHECKPOINTS)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}  sizes={args.sizes}  steps={args.steps}", flush=True)

    correct_text  = build_text(ALPHABET)
    rotated_text  = build_rotated_text()
    texts = {"correct": correct_text, "rotated": rotated_text}

    all_results: dict = {}
    raw_records: list = []

    for size in args.sizes:
        ckpt_root = CKPT_BASE / MODEL_SIZES[size]
        print(f"\n{'='*60}\nModel: {MODEL_SIZES[size]}", flush=True)

        for step in args.steps:
            ckpt_path = ckpt_root / step
            if not ckpt_path.exists():
                print(f"  {step} not on disk — skip", flush=True)
                continue

            tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
            model     = GPTNeoXForCausalLM.from_pretrained(
                str(ckpt_path), torch_dtype=torch.float16).eval().to(device)
            print(f"\n  {step}", flush=True)

            for text_name, text in texts.items():
                fwd      = forward_signals(text, model, tokenizer, device)
                entries  = []
                missing  = []

                # For rotated text, the animal in position i is ALPHABET[(i+1)%26]'s animal
                for i, (letter, animal, adj1, adj2) in enumerate(ALPHABET):
                    if text_name == "rotated":
                        _, animal, adj1, adj2 = ALPHABET[(i + 1) % 26]
                    rec = analyse_entry(fwd, letter, animal, adj1, adj2, tokenizer)
                    if rec is None:
                        missing.append(letter)
                    else:
                        entries.append(rec)

                if missing:
                    print(f"    WARNING {text_name}: spans not found for {missing}",
                          flush=True)

                agg = aggregate(entries)
                key = (size, step, text_name)
                all_results[str(key)] = dict(agg=agg)
                raw_records.append(dict(
                    size=size, step=step, text=text_name,
                    agg=agg, entries=entries,
                ))

                print(f"    {text_name:>8}  "
                      f"H_anim={agg['H_animal_mean']:.3f}  "
                      f"H_easy={agg['H_animal_easy']:.3f}  "
                      f"H_hard={agg['H_animal_hard']:.3f}  "
                      f"orth={agg['orth_acc']:.2f}  "
                      f"orth_easy={agg['orth_acc_easy']:.2f}  "
                      f"orth_hard={agg['orth_acc_hard']:.2f}  "
                      f"H_adj={agg['H_adj_mean']:.3f}", flush=True)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ── Per-letter table at step143000 ────────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("PER-LETTER detail at step143000 (correct text)")
    for size in args.sizes:
        key = str((size, "step143000", "correct"))
        rec = next((r for r in raw_records
                    if r["size"]==size and r["step"]=="step143000"
                    and r["text"]=="correct"), None)
        if not rec: continue
        print(f"\n  [{size}]")
        print(f"  {'L':>2}  {'animal':>12}  {'easy':>5}  {'H':>6}  "
              f"{'orth':>5}  {'top1':>14}  H_adj")
        for e in rec["entries"]:
            ez = "easy" if e["is_easy"] else "hard"
            print(f"  {e['letter']:>2}  {e['animal']:>12}  {ez:>5}  "
                  f"{e['H_animal']:>6.3f}  "
                  f"{'Y' if e['top1_correct_letter'] else 'N':>5}  "
                  f"{repr(e['top1_decoded']):>14}  "
                  f"{e['H_adj_mean']:.3f}")

    # ── Summary table: checkpoint × text ─────────────────────────────────────

    print(f"\n\n{'='*80}")
    print("SUMMARY: H_animal and orth_acc across checkpoints")
    for size in args.sizes:
        for text_name in ["correct", "rotated"]:
            print(f"\n  [{size}] {text_name}")
            print(f"  {'step':>12}  H_anim  H_easy  H_hard  orth  orth_e  orth_h  H_adj")
            for step in args.steps:
                key = str((size, step, text_name))
                if key not in all_results: continue
                a = all_results[key]["agg"]
                print(f"  {step:>12}  "
                      f"{a['H_animal_mean']:6.3f}  "
                      f"{a['H_animal_easy']:6.3f}  "
                      f"{a['H_animal_hard']:6.3f}  "
                      f"{a['orth_acc']:4.2f}  "
                      f"{a['orth_acc_easy']:6.2f}  "
                      f"{a['orth_acc_hard']:6.2f}  "
                      f"{a['H_adj_mean']:5.3f}")

    # ── Save ──────────────────────────────────────────────────────────────────

    if not args.no_save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        def _serial(obj):
            if isinstance(obj, dict):        return {str(k): _serial(v) for k, v in obj.items()}
            if isinstance(obj, list):        return [_serial(v) for v in obj]
            if isinstance(obj, np.integer):  return int(obj)
            if isinstance(obj, np.floating): return float(obj)
            if isinstance(obj, np.ndarray):  return obj.tolist()
            if isinstance(obj, torch.Tensor):return obj.tolist()
            return obj

        out_path = OUT_DIR / "animal_alphabet.json"
        with open(out_path, "w") as f:
            json.dump(_serial(dict(results=all_results, raw=[
                {k: v for k, v in r.items() if k != "entries"} for r in raw_records
            ] + [{"entries_per_run": [
                {k: v for k, v in r.items() if k == "entries"} | {"size": r["size"], "step": r["step"], "text": r["text"]}
                for r in raw_records
            ]}])), f, indent=2)
        print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
