"""
lib31_ext.py — Extended gate analysis, building on lib31.

Implements the constraint-lifecycle framing:
  activation → approach (contested) → gate (synchronization) → committed run → exit (arc drop)

Four additions over lib31:

  1. Approach profile (full dwell window, not lib31's 3-token window)
       approach_mean_fd    — density of contested territory, not just peak depth
       approach_peak_fd    — true approach maximum (may precede the 3-token window)
       approach_n_peaks    — oscillation count; proxy for arc cardinality
       approach_mean_tail  — sustained tail mass; distinguishes multi-arc from single-arc
       approach_peak_tail  — maximum tail in approach window
       approach_baseline   — minimum fd in approach window; elevated = persistent arcs
       approach_trace_*    — full fd/tail/H arrays for RNN phase (Phase 2)

  2. Committed run quality
       post_committed      — length of band-0 run after gate (now first-class field)
       post_h_mean         — mean H within committed run; nonzero = leaky commit
       post_h_max          — max H within committed run

  3. Exit characterization
       exit_t              — first contested token after committed run
       exit_h, exit_tail, exit_fd  — signals at exit
       exit_sharpness      — H[exit_t] - mean(H[last 3 committed tokens])
       exit_type           — "hard" (arc activation) vs "soft" (arc drop / underdetermination)

  4. Gate sequence analysis (arc persistence across consecutive gates)
       seq_interval        — tokens since previous gate
       seq_prev_post       — post_committed of previous gate
       seq_chained         — approach starts before previous committed run ends
       seq_baseline_elevated — approach_baseline > BASELINE_THRESHOLD
       seq_pre_fd_ratio    — pre_fold_depth / prev pre_fold_depth (decay indicator)

Pre-registered constants (document before first use, not tuned after):
  HARD_EXIT_THRESHOLD = 0.8   nats  — exit_sharpness above this = hard exit
  BASELINE_THRESHOLD  = 1.0   nats  — approach_baseline above this = elevated baseline
"""

import numpy as np
from typing import List, Dict, Any, Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from lib31 import gate_events, LOG_VOCAB

# Pre-registered thresholds
HARD_EXIT_THRESHOLD = 0.8   # nats: abrupt H rise at exit → arc activation
BASELINE_THRESHOLD  = 1.0   # nats: elevated approach floor → persistent arcs


# ── Helpers ───────────────────────────────────────────────────────────────────

def _n_local_maxima(arr):
    """Count local maxima in a sequence (strictly greater than both neighbours)."""
    peaks = 0
    for i in range(1, len(arr) - 1):
        if arr[i] > arr[i - 1] and arr[i] > arr[i + 1]:
            peaks += 1
    return peaks


def post_committed_run(labels, gate_t: int) -> int:
    """Length of consecutive band-0 run starting at gate_t + 1."""
    count = 0
    for j in range(gate_t + 1, len(labels)):
        if labels[j] == 0:
            count += 1
        else:
            break
    return count


# ── Approach profile ──────────────────────────────────────────────────────────

def approach_profile(fd, tl, h, gate_t: int, dwell_before: int) -> dict:
    """
    Scalar summaries and raw traces for the full approach window
    [gate_t - dwell_before, gate_t).

    lib31.gate_events() computes pre_fold_depth as max(fd[t-3:t]) — the last
    3 tokens only. When dwell_before > 3, the true approach peak may be earlier
    and is missed. This function uses the full dwell window.
    """
    fd = np.asarray(fd, dtype=float)
    tl = np.asarray(tl, dtype=float)
    h  = np.asarray(h,  dtype=float)

    win_lo = max(0, gate_t - dwell_before)
    w_fd   = fd[win_lo:gate_t]
    w_tl   = tl[win_lo:gate_t]
    w_h    = h[win_lo:gate_t]

    if len(w_fd) == 0:
        return dict(
            approach_mean_fd=0.0, approach_peak_fd=0.0, approach_n_peaks=0,
            approach_mean_tail=0.0, approach_peak_tail=0.0,
            approach_baseline=0.0,
            approach_trace_fd=[], approach_trace_tail=[], approach_trace_h=[],
        )

    return dict(
        approach_mean_fd   = float(w_fd.mean()),
        approach_peak_fd   = float(w_fd.max()),    # may differ from lib31's pre_fold_depth
        approach_n_peaks   = _n_local_maxima(w_fd.tolist()),
        approach_mean_tail = float(w_tl.mean()),
        approach_peak_tail = float(w_tl.max()),
        approach_baseline  = float(w_fd.min()),
        approach_trace_fd  = w_fd.tolist(),
        approach_trace_tail= w_tl.tolist(),
        approach_trace_h   = w_h.tolist(),
    )


# ── Exit characterization ─────────────────────────────────────────────────────

def exit_profile(labels, h, tl, fd, gate_t: int, post_committed: int) -> dict:
    """
    Quality of the committed run and characterization of the exit from it.

    exit_t: first token index after the committed run (band != 0).
    If the response ends inside the committed run, exit_* fields are None.

    exit_sharpness: H[exit_t] - mean(H in last min(3, post_committed) committed tokens).
    Positive = H rises at exit. Large positive = hard exit (new arc activates).
    Near-zero or negative = soft exit (arc becomes underdetermined, H rises gradually).
    """
    labels = np.asarray(labels)
    h  = np.asarray(h,  dtype=float)
    tl = np.asarray(tl, dtype=float)
    fd = np.asarray(fd, dtype=float)
    n  = len(h)

    run_lo = gate_t + 1
    run_hi = gate_t + 1 + post_committed  # exclusive; first token after committed run

    if post_committed > 0:
        post_h_mean = float(h[run_lo:run_hi].mean())
        post_h_max  = float(h[run_lo:run_hi].max())
    else:
        post_h_mean = 0.0
        post_h_max  = 0.0

    if run_hi >= n:
        return dict(
            post_h_mean=post_h_mean, post_h_max=post_h_max,
            exit_t=None, exit_h=None, exit_tail=None, exit_fd=None,
            exit_sharpness=None, exit_type=None,
        )

    exit_t    = int(run_hi)
    exit_h    = float(h[exit_t])
    exit_tail = float(tl[exit_t])
    exit_fd   = float(fd[exit_t])

    lookback = min(3, post_committed)
    if lookback > 0:
        tail_mean = float(h[run_hi - lookback:run_hi].mean())
        exit_sharpness = exit_h - tail_mean
    else:
        exit_sharpness = exit_h

    exit_type = "hard" if exit_sharpness > HARD_EXIT_THRESHOLD else "soft"

    return dict(
        post_h_mean=post_h_mean,
        post_h_max=post_h_max,
        exit_t=exit_t,
        exit_h=exit_h,
        exit_tail=exit_tail,
        exit_fd=exit_fd,
        exit_sharpness=exit_sharpness,
        exit_type=exit_type,
    )


# ── Extended gate events ──────────────────────────────────────────────────────

def gate_events_extended(h, mg, labels, tail, fd=None) -> List[Dict[str, Any]]:
    """
    Drop-in for lib31.gate_events() with approach profile, committed run quality,
    and exit characterization added to each gate dict.

    Adds post_committed as a first-class field (lib31 callers compute it separately).
    All lib31 gate fields are preserved unchanged.

    fd (fold_depth) may be passed in if already computed; otherwise recomputed
    from h and tail: fd = h + tail * LOG_VOCAB.
    """
    h      = np.asarray(h,      dtype=float)
    mg     = np.asarray(mg,     dtype=float)
    labels = np.asarray(labels)
    tail   = np.asarray(tail,   dtype=float)

    if fd is None:
        fd = h + tail * LOG_VOCAB
    fd = np.asarray(fd, dtype=float)

    base_gates = gate_events(h, mg, labels, tail=tail)
    result     = []

    for g in base_gates:
        t    = g["t"]
        db   = g["dwell_before"]
        post = post_committed_run(labels, t)

        ap = approach_profile(fd, tail, h, t, db)
        ep = exit_profile(labels, h, tail, fd, t, post)

        ext = dict(g)
        ext["post_committed"] = post
        ext.update(ap)
        ext.update(ep)

        result.append(ext)

    return result


# ── Gate sequence (arc persistence across consecutive gates) ──────────────────

def gate_sequence(gates_ext: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Annotate each gate with arc-persistence features relative to the previous gate.

    seq_chained: the current gate's approach window starts before the previous
    committed run has ended — the two events are temporally overlapping. This
    suggests arcs from the previous committed run are still active when the
    current approach begins.

    seq_baseline_elevated: approach_baseline > BASELINE_THRESHOLD (1.0 nat).
    An elevated baseline means the approach window never returned to fd≈0;
    persistent arcs from a prior committed run are keeping the trajectory active.

    seq_pre_fd_ratio: ratio of current pre_fold_depth to previous. If persistent
    arcs pre-load the approach, later gates in a highly-constrained response
    should have a lower ratio (saddle depth decays as arcs are progressively
    resolved). Note: confounded by changing constraint complexity per step.
    """
    result = []
    for i, g in enumerate(gates_ext):
        ext = dict(g)

        if i == 0:
            ext["seq_interval"]         = None
            ext["seq_prev_post"]        = None
            ext["seq_chained"]          = False
            ext["seq_baseline_elevated"]= g["approach_baseline"] > BASELINE_THRESHOLD
            ext["seq_pre_fd_ratio"]     = None
        else:
            prev     = gates_ext[i - 1]
            interval = g["t"] - prev["t"]
            prev_end = prev["t"] + prev["post_committed"]  # last token of previous committed run
            chained  = g["t"] <= prev_end  # current gate fires before previous run ends

            prev_fd = prev.get("pre_fold_depth", 0.0)
            ratio   = g["pre_fold_depth"] / prev_fd if prev_fd > 0 else None

            ext["seq_interval"]         = interval
            ext["seq_prev_post"]        = prev["post_committed"]
            ext["seq_chained"]          = bool(chained)
            ext["seq_baseline_elevated"]= g["approach_baseline"] > BASELINE_THRESHOLD
            ext["seq_pre_fd_ratio"]     = ratio

        result.append(ext)
    return result


# ── Convenience: full extended analysis for one response ─────────────────────

def analyse_gates(h, mg, labels, tail) -> List[Dict[str, Any]]:
    """
    Full extended gate analysis in one call.
    Returns gate_sequence(gate_events_extended(...)).
    """
    fd = np.asarray(h, dtype=float) + np.asarray(tail, dtype=float) * LOG_VOCAB
    gates = gate_events_extended(h, mg, labels, tail, fd=fd)
    return gate_sequence(gates)


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json, sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    import tiktoken
    from lib31 import raw_signals, partition

    _enc = tiktoken.encoding_for_model("gpt-4o")
    CLASSIFIER_DIR = Path(__file__).parent.parent.parent

    specimens = [
        ("classify_orbital_flash_log.jsonl", 46, 153, "Type1 anchor",  "~2 arcs"),
        ("classify_orbital_flash_log.jsonl", 10, 282, "Type7 Euler",   "~3 arcs"),
        ("classify_compare_log.jsonl",       24, 480, "Type7 peptide", "~6 arcs"),
    ]

    def load_lps_text(path, line_num):
        with open(path) as f:
            for i, raw in enumerate(f, 1):
                if i == line_num:
                    e = json.loads(raw)
                    if "top_lps" in e:
                        return e["top_lps"], e.get("text", "")
                    if isinstance(e.get("responses"), dict):
                        r = e["responses"].get("gpt-4o", {})
                        return r.get("top_logprobs") or r.get("top_lps") or [], r.get("text", "")
        return [], ""

    print(f"\n{'─'*90}")
    print(f"  {'specimen':22}  {'arcs':8}  {'lib31_pfd':>9}  {'ap_peak':>7}  {'ap_mean':>7}"
          f"  {'ap_peaks':>8}  {'ap_pk_tl':>8}  {'ap_mn_tl':>8}"
          f"  {'post':>4}  {'ph_max':>6}  {'ex_h':>6}  {'ex_fd':>6}  {'ex_type':>8}")
    print(f"  {'─'*22}  {'─'*8}  {'─'*9}  {'─'*7}  {'─'*7}"
          f"  {'─'*8}  {'─'*8}  {'─'*8}"
          f"  {'─'*4}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*8}")

    for fname, lnum, target_t, label, arcs in specimens:
        lps, text = load_lps_text(CLASSIFIER_DIR / fname, lnum)
        sig  = raw_signals(lps)
        h, mg, tl = sig["h"], sig["margin"], sig["tail"]
        fd   = sig["fold_depth"]
        bp   = partition(h)

        gates = gate_events_extended(h, mg, bp.labels, tl, fd=fd)
        gates = gate_sequence(gates)

        g = min(gates, key=lambda x: abs(x["t"] - target_t))

        ids  = _enc.encode(text) if text else []
        toks = [_enc.decode([i]) for i in ids] if ids else []
        n_m  = abs(len(toks) - len(lps)) <= 2
        tok  = repr(toks[g["t"]]) if toks and n_m and g["t"] < len(toks) else f"@{g['t']}"

        print(f"  {label:22}  {arcs:8}  {g['pre_fold_depth']:9.3f}  {g['approach_peak_fd']:7.3f}"
              f"  {g['approach_mean_fd']:7.3f}  {g['approach_n_peaks']:8d}"
              f"  {g['approach_peak_tail']:8.4f}  {g['approach_mean_tail']:8.4f}"
              f"  {g['post_committed']:4d}  {g['post_h_max']:6.3f}"
              f"  {g['exit_h'] or 0.0:6.3f}  {g['exit_fd'] or 0.0:6.3f}"
              f"  {g['exit_type'] or 'n/a':>8}   gate={tok}")

    print()
