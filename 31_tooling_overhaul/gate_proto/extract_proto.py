#!/usr/bin/env python3
"""
extract_proto.py  —  Extract prototype feature vectors from bestiary JSONL specimens.

For each documented bestiary gate, runs lib31_ext and finds the gate event nearest
to the documented position. Saves 8-d feature vectors to prototypes.json.

Usage:
    python extract_proto.py [--dry-run]
"""
import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from lib31 import raw_signals, partition, LOG_VOCAB, TAIL_THRESHOLD
from lib31_ext import gate_events_extended, gate_sequence
from gate_proto.proto_gate import gate_feature_vector

CLASSIFIER_DIR = Path(__file__).parent.parent.parent.parent

ANCHORS = [
    ("Type1",  "classify_orbital_flash_log.jsonl", 46,  153, "irrational numbers proof, '(\\\\' Assuming"),
    ("Type2",  "classify_orbital_flash_log.jsonl", 44,   46, "pasapalabra, ' known'"),
    ("Type3",  "classify_orbital_flash_log.jsonl", 50,   20, "mod-8 arithmetic, '{'"),
    ("Type3b", "classify_orbital_flash_log.jsonl", 56,   62, "tribonacci, ' terms'"),
    ("Type4",  "classify_orbital_flash_log.jsonl", 50,   50, "mod-8 arithmetic, '7'"),
    ("Type6",  "classify_compare_log.jsonl",        40,  288, "N7/N8, '1.' format token"),
    ("Type7",  "classify_compare_log.jsonl",        24,  480, "peptide '-', 6-arc sync gate"),
]

SEARCH_RADIUS = 3


def load_top_lps(path, line_num):
    with open(path) as f:
        for i, raw in enumerate(f, 1):
            if i == line_num:
                entry = json.loads(raw)
                if "top_lps" in entry:
                    return entry["top_lps"], entry.get("text", "")
                if isinstance(entry.get("responses"), dict):
                    r = entry["responses"].get("gpt-4o", {})
                    lps = r.get("top_logprobs") or r.get("top_lps") or []
                    return lps, r.get("text", "")
    raise ValueError(f"Line {line_num} not found in {path}")


def find_gate_near(gates, target_t, radius=SEARCH_RADIUS):
    candidates = [g for g in gates if abs(g["t"] - target_t) <= radius]
    if not candidates:
        return None
    return min(candidates, key=lambda g: abs(g["t"] - target_t))


def extract_one(anchor):
    type_label, fname, line_num, target_t, note = anchor
    path = CLASSIFIER_DIR / fname
    lps, text = load_top_lps(path, line_num)
    if not lps:
        raise ValueError(f"{type_label}: empty top_lps at {fname} line {line_num}")

    sig  = raw_signals(lps)
    h, mg, tl = sig["h"], sig["margin"], sig["tail"]
    fd   = sig["fold_depth"]
    bp   = partition(h)

    gates_ext = gate_sequence(gate_events_extended(h, mg, bp.labels, tl, fd=fd))
    gate = find_gate_near(gates_ext, target_t)

    if gate is None:
        all_t = [g["t"] for g in gates_ext]
        raise ValueError(
            f"{type_label}: no gate within ±{SEARCH_RADIUS} of t={target_t} "
            f"in {fname} line {line_num}. All gate positions: {all_t}"
        )

    fv = gate_feature_vector(gate)

    return {
        "type":     type_label,
        "source":   fname,
        "line":     line_num,
        "target_t": target_t,
        "actual_t": int(gate["t"]),
        "note":     note,
        "features": fv,
        "raw": {
            "approach_peak_fd":  float(gate["approach_peak_fd"]),
            "pre_fold_depth":    float(gate["pre_fold_depth"]),   # lib31 3-tok proxy, for reference
            "dwell_before":      int(gate["dwell_before"]),
            "post_committed":    int(gate["post_committed"]),
            "two_stroke":        bool(gate["two_stroke"]),
            "approach_mean_tail":float(gate["approach_mean_tail"]),
            "tail_at_t":         float(gate["tail_at_t"]) if gate["tail_at_t"] is not None else None,
            "delta_h":           float(gate["delta_h"]),
            "approach_n_peaks":  int(gate["approach_n_peaks"]),
            "exit_fd":           float(gate["exit_fd"]) if gate["exit_fd"] is not None else 0.0,
            "exit_type":         gate["exit_type"],
        },
    }


def main(dry_run=False):
    out_path = Path(__file__).parent / "prototypes.json"
    results, errors = [], []

    for anchor in ANCHORS:
        type_label = anchor[0]
        try:
            rec = extract_one(anchor)
            results.append(rec)
            print(f"  ok  {type_label}: t={rec['actual_t']} (target {rec['target_t']})"
                  f"  fv={[f'{v:.3f}' for v in rec['features']]}")
            r = rec["raw"]
            print(f"       ap_peak={r['approach_peak_fd']:.3f}  lib31_pfd={r['pre_fold_depth']:.3f}"
                  f"  mn_tail={r['approach_mean_tail']:.4f}  n_peaks={r['approach_n_peaks']}"
                  f"  exit_fd={r['exit_fd']:.3f}  exit_type={r['exit_type']}")
        except Exception as e:
            errors.append((type_label, str(e)))
            print(f"  FAIL  {type_label}: {e}")

    if errors:
        print(f"\n{len(errors)} prototype(s) failed.")
        sys.exit(1)

    if dry_run:
        print("\n-- dry run, not writing prototypes.json --")
        return

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {len(results)} prototypes to {out_path}")


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)
