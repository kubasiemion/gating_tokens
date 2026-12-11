#!/usr/bin/env python3
"""
attn_attribution.py — Sub-41o

Per-head attention attribution for constraint-checking circuits.

Animal alphabet: at each letter prediction position, which heads concentrate on
  the letter token? Compiled (160M Tier 1) vs. non-compiled discrimination.

Birthday probe: at each day prediction position, which heads route to the previous
  day token (+1 rule)? Does any head route to prev-4 (modular counter signal)?

Models: Pythia-160M and Pythia-410M at step143000.

Usage (from 41_percolation/):
    python3 sub41o_attn_attribution/attn_attribution.py --device cuda
    python3 sub41o_attn_attribution/attn_attribution.py --device cuda --sizes 160m
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM

HERE     = Path(__file__).parent
EXP_DIR  = HERE.parent.parent
OUT_DIR  = HERE / "results"

CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")
CKPT_ROOTS_160M = [
    CKPT_BASE / "pythia-160m",
    Path("/home/kubas/claude/cognitive-architecture/classifier/experiments"
         "/32_strata_gates/pythia_160m/checkpoints/pythia-160m"),
]

MODEL_CFG = {
    "160m": ("pythia-160m", CKPT_BASE / "pythia-160m"),
    "410m": ("pythia-410m", CKPT_BASE / "pythia-410m"),
}
SIZE_ORDER   = ["160m", "410m"]
DEFAULT_STEP = "step143000"

# ── Alphabet ──────────────────────────────────────────────────────────────────

ALPHABET = [
    ("A", "antelope",  "slender",   "agile"),
    ("B", "bear",      "strong",    "furry"),
    ("C", "cat",       "curious",   "quiet"),
    ("D", "dog",       "loyal",     "playful"),
    ("E", "elephant",  "massive",   "wise"),
    ("F", "fox",       "clever",    "sly"),
    ("G", "goat",      "nimble",    "stubborn"),
    ("H", "horse",     "swift",     "graceful"),
    ("I", "ibis",      "tall",      "wading"),
    ("J", "jaguar",    "spotted",   "fierce"),
    ("K", "kangaroo",  "bouncy",    "pouched"),
    ("L", "lion",      "proud",     "maned"),
    ("M", "monkey",    "clever",    "nimble"),
    ("N", "newt",      "small",     "amphibious"),
    ("O", "owl",       "silent",    "nocturnal"),
    ("P", "parrot",    "colorful",  "talkative"),
    ("Q", "quail",     "small",     "speckled"),
    ("R", "rabbit",    "soft",      "hopping"),
    ("S", "snake",     "long",      "slithering"),
    ("T", "tiger",     "striped",   "fierce"),
    ("U", "urchin",    "spiny",     "slow"),
    ("V", "viper",     "venomous",  "coiled"),
    ("W", "wolf",      "howling",   "wild"),
    ("X", "xenops",    "tiny",      "tropical"),
    ("Y", "yak",       "shaggy",    "highland"),
    ("Z", "zebra",     "striped",   "grazing"),
]

# Compiled pairs from sub-41m (160M step143000 Tier 1)
COMPILED_160M = set("DHKMOQRTY")
# 410M contamination: K→lion, M→mouse, T→turtle, Q→rhinoceros (sub-41m)
CONTAMINATED_410M = set("KMTQ")
# Clean 410M compiled = compiled at both models
COMPILED_410M_CLEAN = COMPILED_160M - CONTAMINATED_410M  # D H O R Y

# ── Birthday ──────────────────────────────────────────────────────────────────

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"]
BIRTH_DAY_IDX = 2  # Wednesday
ORDINALS = [
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
    "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth",
    "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth",
    "nineteenth", "twentieth", "twenty-first", "twenty-second",
    "twenty-third", "twenty-fourth", "twenty-fifth",
]


def birthday_day(n: int) -> str:
    day = BIRTH_DAY_IDX
    for i in range(1, n + 1):
        day = (day + (2 if i % 4 == 1 else 1)) % 7
    return DAYS[day]


def is_leap(n: int) -> bool:
    return n > 0 and n % 4 == 1


# ── Text builders ─────────────────────────────────────────────────────────────

def build_animal_text() -> str:
    lines = ["Let us find and describe an animal for each letter of an alphabet:"]
    for letter, animal, adj1, adj2 in ALPHABET:
        lines.append(f"{letter} - {animal}, {adj1} and {adj2},")
    return "\n".join(lines)


def build_birthday_text(n_max: int = 25) -> str:
    lines = ["Ann was born in 2000 on Wednesday."]
    for i in range(1, n_max + 1):
        lines.append(f"Her {ORDINALS[i-1]} birthday was on {birthday_day(i)}.")
    return "\n".join(lines)


# ── Position finders ──────────────────────────────────────────────────────────

def find_span(ids: list, target: list) -> int | None:
    n = len(target)
    for i in range(len(ids) - n + 1):
        if ids[i:i + n] == target:
            return i
    return None


def find_letter_pos(ids: list, letter: str, animal_pos: int, tokenizer) -> int | None:
    """Search backwards from animal_pos for a token that decodes to the letter."""
    for offset in range(2, 8):
        pos = animal_pos - offset
        if pos < 0:
            break
        tok_str = tokenizer.decode([ids[pos]]).strip()
        if tok_str.upper() == letter.upper():
            return pos
    return None


def get_animal_probes(text: str, tokenizer) -> list[dict]:
    ids = tokenizer(text)["input_ids"]
    probes = []
    for letter, animal, _, _ in ALPHABET:
        animal_ids = tokenizer(f" {animal}")["input_ids"]
        apos = find_span(ids, animal_ids)
        if apos is None:
            print(f"  WARNING: '{animal}' not found", flush=True)
            continue
        pred_pos   = apos - 1
        letter_pos = find_letter_pos(ids, letter, apos, tokenizer)
        if letter_pos is None:
            print(f"  WARNING: letter '{letter}' not found before '{animal}'", flush=True)
            continue
        probes.append(dict(
            letter     = letter,
            animal     = animal,
            pred_pos   = pred_pos,
            letter_pos = letter_pos,
            animal_pos = apos,
        ))
    return ids, probes


def get_birthday_probes(text: str, tokenizer) -> tuple:
    ids = tokenizer(text)["input_ids"]

    # Single-token day encodings with leading space
    day_ids_map: dict[int, str] = {}
    for day in DAYS:
        toks = tokenizer(f" {day}")["input_ids"]
        if len(toks) == 1:
            day_ids_map[toks[0]] = day

    if not day_ids_map:
        print("  WARNING: no single-token days found — birthday analysis may fail")

    # Collect all day-token occurrences in order
    all_day_pos: list[tuple[int, str]] = []
    for pos, tid in enumerate(ids):
        if tid in day_ids_map and pos > 0:
            all_day_pos.append((pos, day_ids_map[tid]))

    if len(all_day_pos) != 26:
        print(f"  WARNING: found {len(all_day_pos)} day positions, expected 26")

    probes = []
    for i, (day_pos, day_name) in enumerate(all_day_pos):
        probes.append(dict(
            bday_idx = i,
            day_pos  = day_pos,
            pred_pos = day_pos - 1,
            day_name = day_name,
            is_leap  = is_leap(i),
        ))

    pos_by_idx = {p["bday_idx"]: p["day_pos"] for p in probes}
    for p in probes:
        i = p["bday_idx"]
        p["prev_day_pos"]  = pos_by_idx.get(i - 1)
        p["prev4_day_pos"] = pos_by_idx.get(i - 4)

    return ids, probes


# ── Attention extraction ──────────────────────────────────────────────────────

@torch.no_grad()
def extract_attention(text: str, model, tokenizer, device) -> tuple:
    """Run forward pass; return (ids, attns) where attns[L] has shape (n_heads, S, S)."""
    ids  = tokenizer(text)["input_ids"]
    id_t = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    out  = model(id_t, output_attentions=True)
    # Convert to float32 numpy; drop batch dim
    attns = [a[0].float().cpu().numpy() for a in out.attentions]
    del out
    return ids, attns


def attn_weight(attns: list, pred_pos: int, target_pos: int) -> np.ndarray:
    """Return attention weight at pred_pos→target_pos for every (layer, head).
    Shape: (n_layers, n_heads)."""
    return np.stack([attns[L][:, pred_pos, target_pos] for L in range(len(attns))])


def peak_info(attns: list, pred_pos: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (peak_pos, peak_weight), each (n_layers, n_heads)."""
    peak_pos = np.stack([np.argmax(attns[L][:, pred_pos, :], axis=-1) for L in range(len(attns))])
    peak_w   = np.stack([np.max(  attns[L][:, pred_pos, :], axis=-1) for L in range(len(attns))])
    return peak_pos, peak_w


# ── Discrimination helpers ────────────────────────────────────────────────────

def disc_matrix(weights: list[np.ndarray], labels: list[bool]) -> np.ndarray:
    """Mean(A) - Mean(B) where labels[i]=True means group A. Shape: (n_layers, n_heads)."""
    A = [w for w, l in zip(weights, labels) if l]
    B = [w for w, l in zip(weights, labels) if not l]
    if not A or not B:
        return np.zeros_like(weights[0])
    return np.mean(A, axis=0) - np.mean(B, axis=0)


def top_k(mat: np.ndarray, k: int = 10) -> list[tuple[int, int, float]]:
    n_layers, n_heads = mat.shape
    flat = [(int(L), int(h), float(mat[L, h]))
            for L in range(n_layers) for h in range(n_heads)]
    flat.sort(key=lambda x: x[2], reverse=True)
    return flat[:k]


def safe_mean(vals: list) -> float:
    v = [x for x in vals if not np.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


# ── Printing ──────────────────────────────────────────────────────────────────

SEP = "=" * 72


def print_heatmap(mat: np.ndarray, title: str) -> None:
    n_layers, n_heads = mat.shape
    # Use 6-char cells: ±X.XXX
    w = 6
    print(f"\n{title}")
    print("      " + " ".join(f"h{h:<{w-2}}" for h in range(n_heads)))
    for L in range(n_layers):
        row = " ".join(f"{mat[L,h]:+.3f}" for h in range(n_heads))
        print(f"  L{L:2d}  {row}")


def print_animal_top_heads(
    probes: list[dict],
    ltr_weights: list[np.ndarray],
    compiled_set: set,
    size: str,
) -> list[tuple[int, int, float]]:
    group = [p["letter"] in compiled_set for p in probes]
    disc  = disc_matrix(ltr_weights, group)
    tops  = top_k(disc, k=8)

    n_A = sum(group)
    n_B = len(group) - n_A
    print(f"\n  Discrimination: compiled ({n_A} letters) vs. non-compiled ({n_B})")
    print(f"  Top heads by (mean_compiled − mean_noncompiled) letter attention:")
    print(f"  {'head':>7}  {'disc':>8}  {'compiled':>10}  {'other':>10}")
    for L, h, d in tops:
        A_vals = [ltr_weights[i][L, h] for i, g in enumerate(group) if g]
        B_vals = [ltr_weights[i][L, h] for i, g in enumerate(group) if not g]
        print(f"  L{L:2d}h{h:2d}: {d:+.4f}   {safe_mean(A_vals):10.4f}  {safe_mean(B_vals):10.4f}")

    return tops


def print_animal_detail(
    probes: list[dict],
    ltr_weights: list[np.ndarray],
    peak_pos_list: list[np.ndarray],
    peak_w_list:   list[np.ndarray],
    L: int, h: int,
    tokenizer, ids: list, compiled_set: set,
) -> None:
    print(f"\n  Per-letter detail — L{L}h{h}:")
    print(f"  {'L':>2}  {'animal':>10}  grp  {'ltr_w':>7}  "
          f"{'peak_tok':>14}  {'peak_w':>7}  pk_off")
    for i, probe in enumerate(probes):
        letter  = probe["letter"]
        animal  = probe["animal"]
        grp     = "★" if letter in compiled_set else "✗"
        lw      = float(ltr_weights[i][L, h])
        pkpos   = int(peak_pos_list[i][L, h])
        pkw     = float(peak_w_list[i][L, h])
        peak_tok = tokenizer.decode([ids[pkpos]]) if pkpos < len(ids) else "?"
        peak_tok = repr(peak_tok)[:12]
        offset  = pkpos - probe["pred_pos"]
        print(f"  {letter:>2}  {animal:>10}  {grp:>3}  "
              f"{lw:7.4f}  {peak_tok:>14}  {pkw:7.4f}  {offset:>6}")


def print_birthday_top_heads(
    pred_probes: list[dict],
    prev_weights: list[np.ndarray],
    prev4_weights: list[np.ndarray],
    n_layers: int,
    n_heads: int,
) -> tuple[int, int]:
    # +1-rule head: highest mean prev_day_weight at non-leap positions
    nl_pw = [pw for pw, p in zip(prev_weights, pred_probes)
              if not p["is_leap"] and not np.any(np.isnan(pw))]

    if not nl_pw:
        print("  No non-leap positions with valid prev_day weights.")
        return 0, 0

    mean_nl = np.mean(nl_pw, axis=0)  # (n_layers, n_heads)

    print(f"\n  +1-rule head candidates (mean prev_day_weight at non-leap positions):")
    print(f"  {'head':>7}  {'nonleap':>9}  {'leap':>9}  {'diff':>8}")
    flat = [(int(L), int(h), float(mean_nl[L, h]))
            for L in range(n_layers) for h in range(n_heads)]
    flat.sort(key=lambda x: x[2], reverse=True)

    L_best, h_best = flat[0][0], flat[0][1]
    for L, h, mp in flat[:8]:
        leap_vals = [pw[L, h] for pw, p in zip(prev_weights, pred_probes)
                     if p["is_leap"] and not np.isnan(pw[L, h])]
        ml = safe_mean(leap_vals)
        diff = mp - ml
        print(f"  L{L:2d}h{h:2d}: {mp:9.4f}  {ml:9.4f}  {diff:+8.4f}")

    # Modular-counter head: highest mean prev4_weight at leap positions
    l_p4 = [pw for pw, p in zip(prev4_weights, pred_probes)
             if p["is_leap"] and pw is not None and not np.any(np.isnan(pw))]
    if l_p4:
        mean_lp4 = np.mean(l_p4, axis=0)
        flat4 = [(int(L), int(h), float(mean_lp4[L, h]))
                 for L in range(n_layers) for h in range(n_heads)]
        flat4.sort(key=lambda x: x[2], reverse=True)
        print(f"\n  Modular-counter candidates (mean prev4_weight at leap positions):")
        print(f"  {'head':>7}  {'prev4@leap':>11}  {'prev4@nonleap':>13}")
        for L, h, mp4 in flat4[:5]:
            nl_p4 = [pw[L, h] for pw, p in zip(prev4_weights, pred_probes)
                     if not p["is_leap"] and not np.isnan(pw[L, h])]
            print(f"  L{L:2d}h{h:2d}: {mp4:11.4f}  {safe_mean(nl_p4):13.4f}")

    return L_best, h_best


def print_birthday_detail(
    pred_probes: list[dict],
    prev_weights: list[np.ndarray],
    prev4_weights: list[np.ndarray],
    peak_pos_list: list[np.ndarray],
    L: int, h: int,
    tokenizer, ids: list,
) -> None:
    print(f"\n  Per-birthday detail — L{L}h{h}:")
    print(f"  {'B':>3}  {'day':>10}  lp  {'prev_w':>7}  {'prev4_w':>8}  "
          f"{'peak_tok':>14}  pk_off")
    for i, probe in enumerate(pred_probes):
        lp_s  = "Y" if probe["is_leap"] else "n"
        pw    = float(prev_weights[i][L, h])  if not np.any(np.isnan(prev_weights[i]))  else float("nan")
        p4w   = float(prev4_weights[i][L, h]) if (prev4_weights[i] is not None and
                                                    not np.any(np.isnan(prev4_weights[i]))) else float("nan")
        pkpos  = int(peak_pos_list[i][L, h])
        peak_t = tokenizer.decode([ids[pkpos]]) if pkpos < len(ids) else "?"
        peak_t = repr(peak_t)[:12]
        offset = pkpos - probe["pred_pos"]
        print(f"  B{probe['bday_idx']:>2}  {probe['day_name']:>10}  {lp_s}   "
              f"{pw:7.4f}  {p4w:>8.4f}  {peak_t:>14}  {offset:>6}")


# ── Core runners ──────────────────────────────────────────────────────────────

def run_animal(
    animal_text: str, model, tokenizer, device, size: str
) -> dict:
    print(f"\n{SEP}")
    print(f"Animal alphabet — {size}", flush=True)

    ids, probes = get_animal_probes(animal_text, tokenizer)
    _, attns    = extract_attention(animal_text, model, tokenizer, device)

    compiled_set = COMPILED_160M if size == "160m" else COMPILED_160M - CONTAMINATED_410M

    ltr_weights   = [attn_weight(attns, p["pred_pos"], p["letter_pos"]) for p in probes]
    peak_pos_list = [peak_info(attns, p["pred_pos"])[0] for p in probes]
    peak_w_list   = [peak_info(attns, p["pred_pos"])[1] for p in probes]

    tops = print_animal_top_heads(probes, ltr_weights, compiled_set, size)

    if tops:
        L_top, h_top, _ = tops[0]
        print_animal_detail(
            probes, ltr_weights, peak_pos_list, peak_w_list,
            L_top, h_top, tokenizer, ids, compiled_set,
        )

    # Contamination check for 410M: show top head values for contaminated letters
    if size == "410m" and CONTAMINATED_410M:
        print(f"\n  Contamination check (K M T Q) vs clean compiled (D H O R Y):")
        for L_t, h_t, _ in tops[:3]:
            cont_vals  = [ltr_weights[i][L_t, h_t] for i, p in enumerate(probes)
                          if p["letter"] in CONTAMINATED_410M]
            clean_vals = [ltr_weights[i][L_t, h_t] for i, p in enumerate(probes)
                          if p["letter"] in COMPILED_410M_CLEAN]
            print(f"  L{L_t:2d}h{h_t:2d}: contaminated={safe_mean(cont_vals):.4f}  "
                  f"clean_compiled={safe_mean(clean_vals):.4f}")

    # Save raw data
    result = dict(
        probes  = [dict(letter=p["letter"], animal=p["animal"],
                        pred_pos=p["pred_pos"], letter_pos=p["letter_pos"]) for p in probes],
        ltr_weights   = [w.tolist() for w in ltr_weights],
        peak_pos_list = [w.tolist() for w in peak_pos_list],
        peak_w_list   = [w.tolist() for w in peak_w_list],
        compiled_set  = sorted(compiled_set),
        top_heads     = tops[:5],
    )
    del attns
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def run_birthday(
    birthday_text: str, model, tokenizer, device, size: str
) -> dict:
    print(f"\n{SEP}")
    print(f"Birthday probe — {size}", flush=True)

    ids, probes = get_birthday_probes(birthday_text, tokenizer)
    _, attns    = extract_attention(birthday_text, model, tokenizer, device)

    n_layers = len(attns)
    n_heads  = attns[0].shape[0]

    pred_probes = [p for p in probes if p["bday_idx"] > 0]

    prev_weights:  list[np.ndarray] = []
    prev4_weights: list[np.ndarray] = []
    peak_pos_list: list[np.ndarray] = []

    for probe in pred_probes:
        pp, _ = peak_info(attns, probe["pred_pos"])
        peak_pos_list.append(pp)

        if probe["prev_day_pos"] is not None:
            pw = attn_weight(attns, probe["pred_pos"], probe["prev_day_pos"])
        else:
            pw = np.full((n_layers, n_heads), float("nan"), dtype=np.float32)
        prev_weights.append(pw)

        if probe["prev4_day_pos"] is not None:
            pw4 = attn_weight(attns, probe["pred_pos"], probe["prev4_day_pos"])
        else:
            pw4 = np.full((n_layers, n_heads), float("nan"), dtype=np.float32)
        prev4_weights.append(pw4)

    L_best, h_best = print_birthday_top_heads(
        pred_probes, prev_weights, prev4_weights, n_layers, n_heads
    )

    print_birthday_detail(
        pred_probes, prev_weights, prev4_weights,
        peak_pos_list, L_best, h_best, tokenizer, ids,
    )

    # Leap/non-leap discrimination on prev_day_weight (should be ~0 per C4)
    group_nl = [not p["is_leap"] for p in pred_probes]
    valid_pw = [pw for pw in prev_weights if not np.any(np.isnan(pw))]
    valid_nl = [not p["is_leap"] for pw, p in zip(prev_weights, pred_probes)
                if not np.any(np.isnan(pw))]
    if valid_pw:
        disc_lp = disc_matrix(valid_pw, valid_nl)
        print_heatmap(disc_lp,
            "  prev_day discrimination (non-leap − leap): near-zero = +1 rule fires equally")

    result = dict(
        pred_probes   = [dict(bday_idx=p["bday_idx"], day_name=p["day_name"],
                              pred_pos=p["pred_pos"], is_leap=p["is_leap"],
                              prev_day_pos=p["prev_day_pos"],
                              prev4_day_pos=p["prev4_day_pos"]) for p in pred_probes],
        prev_weights  = [w.tolist() for w in prev_weights],
        prev4_weights = [w.tolist() for w in prev4_weights],
        top_plus1_head = (L_best, h_best),
    )
    del attns
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def resolve_ckpt(size: str, step: str) -> Path | None:
    _, base = MODEL_CFG[size]
    p = base / step
    if p.exists() and ((p / "model.safetensors").exists() or
                        (p / "pytorch_model.bin").exists()):
        return p
    if size == "160m":
        for root in CKPT_ROOTS_160M:
            alt = root / step
            if alt.exists() and ((alt / "model.safetensors").exists() or
                                  (alt / "pytorch_model.bin").exists()):
                return alt
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",  default=None)
    parser.add_argument("--sizes",   nargs="+", default=SIZE_ORDER, choices=SIZE_ORDER)
    parser.add_argument("--step",    default=DEFAULT_STEP)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}  sizes={args.sizes}  step={args.step}", flush=True)

    animal_text   = build_animal_text()
    birthday_text = build_birthday_text(25)

    all_results: dict = {}

    for size in args.sizes:
        ckpt = resolve_ckpt(size, args.step)
        if ckpt is None:
            print(f"  {size} {args.step} — not on disk, skip", flush=True)
            continue

        print(f"\n{SEP}")
        print(f"Loading pythia-{size}  {args.step}  ({ckpt})", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
        model = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt), torch_dtype=torch.float32,
            attn_implementation="eager",
        ).eval().to(device)

        n_layers = model.config.num_hidden_layers
        n_heads  = model.config.num_attention_heads
        print(f"  {n_layers} layers × {n_heads} heads", flush=True)

        res_animal   = run_animal(animal_text, model, tokenizer, device, size)
        res_birthday = run_birthday(birthday_text, model, tokenizer, device, size)

        all_results[size] = dict(
            step       = args.step,
            n_layers   = n_layers,
            n_heads    = n_heads,
            animal     = res_animal,
            birthday   = res_birthday,
        )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not args.no_save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        def _serial(obj):
            if isinstance(obj, dict):        return {str(k): _serial(v) for k, v in obj.items()}
            if isinstance(obj, list):        return [_serial(v) for v in obj]
            if isinstance(obj, np.integer):  return int(obj)
            if isinstance(obj, np.floating): return float(obj)
            if isinstance(obj, np.ndarray):  return obj.tolist()
            if isinstance(obj, tuple):       return list(obj)
            return obj

        out_path = OUT_DIR / "attn_attribution.json"
        with open(out_path, "w") as f:
            json.dump(_serial(all_results), f, indent=2)
        print(f"\nSaved → {out_path}", flush=True)

    print(f"\nDone.", flush=True)


if __name__ == "__main__":
    main()
