#!/usr/bin/env python3
"""
scan_gates.py  —  Exp 31 gate scanner.

Walks all gpt-4o responses in classifier/*.jsonl, runs lib31 gate detection,
applies bestiary type heuristics, and prints the first N gates that do not
clearly match any single type (inclusive bar: flag unless exactly one strong hit).

Usage:
    python scan_gates.py [N]     (default N=3)
"""
import sys, json
from pathlib import Path
import numpy as np
import tiktoken

sys.path.insert(0, str(Path(__file__).parent))
from lib31 import raw_signals, partition, gate_events, TAIL_THRESHOLD

STOP_AFTER    = int(sys.argv[1]) if len(sys.argv) > 1 else 5
CLASSIFIER_DIR = Path(__file__).parent.parent.parent   # .../classifier/

_enc = tiktoken.encoding_for_model("gpt-4o")

def tokenize(text):
    ids = _enc.encode(text)
    return [_enc.decode([i]) for i in ids]


# ── JSONL loaders — two schemas ────────────────────────────────────────────────

def load_4o_from_file(path):
    """
    Yield (line_num, prompt, top_lps, text) for every gpt-4o entry.

    Schema A (flat): entry has model=="gpt-4o" and top_lps at top level.
      classify_orbital_*_log.jsonl, classify_log.jsonl, etc.

    Schema B (nested): entry has responses["gpt-4o"]["top_logprobs"].
      classify_compare_log.jsonl, classify_compare_flash_log.jsonl, etc.
    """
    with open(path) as f:
        for i, raw in enumerate(f, 1):
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue

            # Schema A
            if entry.get("model") == "gpt-4o":
                lps = entry.get("top_lps") or []
                if lps:
                    yield i, entry.get("prompt", ""), lps, entry.get("text", "")

            # Schema B
            elif isinstance(entry.get("responses"), dict):
                r = entry["responses"].get("gpt-4o", {})
                lps = r.get("top_logprobs") or r.get("top_lps") or []
                if lps:
                    yield i, entry.get("prompt", ""), lps, r.get("text", "")


def iter_all_4o():
    for path in sorted(CLASSIFIER_DIR.glob("*.jsonl")):
        for record in load_4o_from_file(path):
            yield path, *record


# ── Post-gate committed run ────────────────────────────────────────────────────

def post_committed_run(labels, t):
    """Consecutive tokens in band 0 immediately after gate at t."""
    count = 0
    for i in range(t + 1, len(labels)):
        if labels[i] == 0:
            count += 1
        else:
            break
    return count


# ── Prospective cleansing ──────────────────────────────────────────────────────

def has_cleansing(tail, t, window=3):
    """True if tail drops sharply and reaches near-zero in the tokens before t."""
    pre = tail[max(0, t - window):t]
    return (len(pre) >= 2
            and float(pre[-1]) < TAIL_THRESHOLD
            and float(pre[-1]) < float(pre[0]) * 0.5)


# ── Bestiary type heuristics ───────────────────────────────────────────────────
#
# Returns list of (type_label, confidence) where confidence 3=strong, 2=partial.
# Unclear = not exactly one strong (3) match.
#
# Rules are grounded in bestiary specimens; values are approximate:
#   Type 1 — Structural Boundary  : two_stroke, cleansing, long post-gate
#   Type 2 — Constraint Collision : no ts, no cleansing, short post, moderate pre_fd
#   Type 3 — Mechanical Lock      : very long post-gate, low pre_fd
#   Type 4 — Answer Commit        : deep saddle, long approach, moderate post
#   Type 6 — Frame Resolution     : deep saddle, long approach, immediate relapse

def classify_gate(gate, post_committed, tail):
    t      = gate["t"]
    ts     = gate["two_stroke"]
    db     = gate["dwell_before"]
    pre_fd = gate["pre_fold_depth"]
    clean  = has_cleansing(tail, t)
    hits   = []

    # Type 1: two_stroke is primary; additional evidence raises confidence
    if ts:
        score = sum([db >= 3, post_committed >= 8, clean])
        hits.append(("Type1", 3 if score >= 2 else 2))

    # Type 3/3b: long post-gate groove, shallow saddle (mechanical/computation lock)
    if post_committed >= 15 and pre_fd < 4.0:
        hits.append(("Type3", 3))

    # Type 4: deep saddle, long contested approach, moderate committed run after
    if not ts and db >= 4 and pre_fd >= 4.0 and post_committed > 4:
        hits.append(("Type4", 3 if pre_fd >= 5.0 else 2))

    # Type 6: deep saddle, long approach, immediate relapse (threshold 4.0 not 5.0)
    if not ts and db >= 4 and pre_fd >= 4.0 and post_committed <= 3:
        hits.append(("Type6", 3))

    # Type 2: no two_stroke, no cleansing, short post
    # depth captured in pre_fd output; all instances classify as strong
    if not ts and not clean and db >= 3 and post_committed <= 4:
        hits.append(("Type2", 3))

    return hits


def is_unclear(hits):
    """Inclusive bar: unclear unless exactly one strong (confidence=3) candidate."""
    return sum(1 for _, c in hits if c >= 3) != 1


# ── Display ────────────────────────────────────────────────────────────────────

def show(path, line_num, prompt, gate, post_committed, sig, labels, tokens, hits):
    t  = gate["t"]
    h  = sig["h"]
    tl = sig["tail"]
    fd = sig["fold_depth"]
    n  = len(h)

    tok_str = repr(tokens[t]) if tokens and t < len(tokens) else f"@{t}"

    print(f"\n{'='*70}")
    print(f"  {Path(path).name}  line {line_num}")
    print(f"  prompt  : {prompt[:66]!r}")
    print(f"  gate    : t={t}  token={tok_str}")
    print(f"  two_stroke={gate['two_stroke']}  dwell_before={gate['dwell_before']}"
          f"  pre_fd={gate['pre_fold_depth']:.3f}  delta_h={gate['delta_h']:.3f}"
          f"  post_committed={post_committed}")
    print(f"  hits    : {hits if hits else 'NONE  ← no type matched'}")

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
    found = 0
    total_responses = 0
    total_gates = 0

    for path, line_num, prompt, top_lps, text in iter_all_4o():
        if len(top_lps) < 10:
            continue
        total_responses += 1

        sig    = raw_signals(top_lps)
        h, mg, tl = sig["h"], sig["margin"], sig["tail"]
        bp     = partition(h)
        if bp.n_bands < 2:
            continue   # vacuum (no committed band): no meaningful gates

        gates = gate_events(h, mg, bp.labels, tail=tl)
        total_gates += len(gates)
        if not gates:
            continue

        tokens = None
        if text:
            raw_toks = tokenize(text)
            # accept if lengths align within ±2 (API may strip a trailing newline)
            if raw_toks and abs(len(raw_toks) - len(top_lps)) <= 2:
                tokens = raw_toks

        flagged_this_response = False
        for gate in gates:
            if flagged_this_response:
                break
            post = post_committed_run(bp.labels, gate["t"])
            # skip micro-gates: too small to classify, not bestiary-relevant
            if gate["pre_fold_depth"] < 2.0 or gate["dwell_before"] < 3:
                continue
            # skip subword completions:
            #   (a) token starts lowercase, no leading space = BPE mid-word continuation
            #   (b) previous token ends with \ = LaTeX multi-token unit continuation
            if tokens and gate["t"] < len(tokens):
                tok = tokens[gate["t"]]
                if tok and tok[0].islower():
                    continue
                t_idx = gate["t"]
                if t_idx > 0 and tokens[t_idx - 1].endswith("\\"):
                    continue
            hits = classify_gate(gate, post, tl)
            if is_unclear(hits):
                show(path, line_num, prompt, gate, post, sig, bp.labels, tokens, hits)
                flagged_this_response = True
                found += 1
                if found >= STOP_AFTER:
                    print(f"── stopped after {STOP_AFTER} unclear gates"
                          f"  ({total_responses} responses, {total_gates} gates scanned) ──\n")
                    return

    print(f"── scan complete: {found} unclear gate(s)"
          f"  ({total_responses} responses, {total_gates} gates total) ──\n")


if __name__ == "__main__":
    main()
