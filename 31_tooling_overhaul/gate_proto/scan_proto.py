#!/usr/bin/env python3
"""
scan_proto.py  —  Prototype-based gate scanner. Drop-in for scan_gates.py.

Replaces the hand-tuned rule cascade with PrototypeClassifier distance.
Requires prototypes.json (run extract_proto.py first).

Usage:
    python scan_proto.py [N]     (default N=5)

Output format identical to scan_gates.py, with two extra fields:
  d_min   : distance to nearest prototype
  nearest : closest type label
"""
import sys, json
from pathlib import Path
import numpy as np
import tiktoken

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from lib31 import raw_signals, partition, TAIL_THRESHOLD
from lib31_ext import gate_events_extended, gate_sequence
from proto_gate import PrototypeClassifier, gate_feature_vector

STOP_AFTER     = int(sys.argv[1]) if len(sys.argv) > 1 else 5
CLASSIFIER_DIR = Path(__file__).parent.parent.parent.parent

_enc = tiktoken.encoding_for_model("gpt-4o")

def tokenize(text):
    ids = _enc.encode(text)
    return [_enc.decode([i]) for i in ids]


# ── Loaders (same as scan_gates.py) ───────────────────────────────────────────

def load_4o_from_file(path):
    with open(path) as f:
        for i, raw in enumerate(f, 1):
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if entry.get("model") == "gpt-4o":
                lps = entry.get("top_lps") or []
                if lps:
                    yield i, entry.get("prompt", ""), lps, entry.get("text", "")
            elif isinstance(entry.get("responses"), dict):
                r = entry["responses"].get("gpt-4o", {})
                lps = r.get("top_logprobs") or r.get("top_lps") or []
                if lps:
                    yield i, entry.get("prompt", ""), lps, r.get("text", "")

def iter_all_4o():
    for path in sorted(CLASSIFIER_DIR.glob("*.jsonl")):
        for record in load_4o_from_file(path):
            yield path, *record


# ── Display ────────────────────────────────────────────────────────────────────

def show(path, line_num, prompt, gate, sig, labels, tokens, result):
    t  = gate["t"]
    h  = sig["h"]
    tl = sig["tail"]
    fd = sig["fold_depth"]
    n  = len(h)

    tok_str = repr(tokens[t]) if tokens and t < len(tokens) else f"@{t}"
    near_label, d_near = result["nearest"]
    sec_label,  d_sec  = result["second"]

    print(f"\n{'='*70}")
    print(f"  {Path(path).name}  line {line_num}")
    print(f"  prompt  : {prompt[:66]!r}")
    print(f"  gate    : t={t}  token={tok_str}")
    print(f"  two_stroke={gate['two_stroke']}  dwell_before={gate['dwell_before']}"
          f"  ap_peak={gate['approach_peak_fd']:.3f}  ap_mean={gate['approach_mean_fd']:.3f}"
          f"  ap_peaks={gate['approach_n_peaks']}  ap_mn_tl={gate['approach_mean_tail']:.4f}"
          f"  post={gate['post_committed']}  exit_fd={gate.get('exit_fd') or 0.0:.3f}"
          f"  exit={gate.get('exit_type','?')}")
    print(f"  label   : {result['label']}"
          f"  d_min={result['d_min']:.3f}"
          f"  nearest={near_label}({d_near:.3f})"
          f"  second={sec_label}({d_sec:.3f})")

    lo, hi = max(0, t - 5), min(n, t + 6)
    print(f"\n  {'t':>4}  {'token':18}  {'H':>6}  {'tail':>6}  {'fd':>6}  b")
    print(f"  {'─'*4}  {'─'*18}  {'─'*6}  {'─'*6}  {'─'*6}  ─")
    for i in range(lo, hi):
        tok_disp = repr(tokens[i])[:18] if tokens and i < len(tokens) else ""
        mark = "  ←" if i == t else ""
        print(f"  {i:>4}  {tok_disp:18}  {h[i]:6.3f}  {tl[i]:6.4f}  {fd[i]:6.3f}  {labels[i]}{mark}")
    print()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    clf = PrototypeClassifier()
    print(f"Loaded {len(clf.labels)} prototypes: {clf.labels}")
    print(f"THRESHOLD={clf.__class__.__module__}.THRESHOLD  AMBIGUITY_RATIO=...")

    import proto_gate as pg
    print(f"THRESHOLD={pg.THRESHOLD}  AMBIGUITY_RATIO={pg.AMBIGUITY_RATIO}\n")

    found = 0
    total_responses = 0
    total_gates = 0

    for path, line_num, prompt, top_lps, text in iter_all_4o():
        if len(top_lps) < 10:
            continue
        total_responses += 1

        sig = raw_signals(top_lps)
        h, mg, tl = sig["h"], sig["margin"], sig["tail"]
        bp  = partition(h)
        if bp.n_bands < 2:
            continue

        gates = gate_sequence(gate_events_extended(h, mg, bp.labels, tl, fd=sig["fold_depth"]))
        total_gates += len(gates)
        if not gates:
            continue

        tokens = None
        if text:
            raw_toks = tokenize(text)
            if raw_toks and abs(len(raw_toks) - len(top_lps)) <= 2:
                tokens = raw_toks

        flagged = False
        for gate in gates:
            if flagged:
                break
            if gate["pre_fold_depth"] < 2.0 or gate["dwell_before"] < 3:
                continue
            if tokens and gate["t"] < len(tokens):
                tok = tokens[gate["t"]]
                if tok and tok[0].islower():
                    continue
                if gate["t"] > 0 and tokens[gate["t"] - 1].endswith("\\"):
                    continue

            result = clf.classify(gate)

            if clf.is_unclear(result):
                show(path, line_num, prompt, gate, sig, bp.labels, tokens, result)
                flagged = True
                found  += 1
                if found >= STOP_AFTER:
                    print(f"── stopped after {STOP_AFTER} unclear gates"
                          f"  ({total_responses} responses, {total_gates} gates scanned) ──\n")
                    return

    print(f"── scan complete: {found} unclear gate(s)"
          f"  ({total_responses} responses, {total_gates} gates total) ──\n")


if __name__ == "__main__":
    main()
