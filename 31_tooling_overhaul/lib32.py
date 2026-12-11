"""
lib32 — Theory-native analysis library, revision 3.

Builds on lib31 (revision 2). All lib31 functions are preserved unchanged;
lib32 adds or upgrades the instruments marked NEW or UPGRADED below.

Design additions over lib31:

  D7. top2_margin is promoted from secondary to PRIMARY gate instrument.
      Exp 37 finding: median top2_margin at gates = 0.000 (dead tie at top),
      at non-gates = 2.0. This is the cleanest single discriminator between
      genuine multi-automaton deadlock and single-automaton uncertainty.
      A gate detected by H alone but with large top2_margin is likely
      token-level noise, not a fibre crossing.

  D8. varentropy = Var(surprise) is added to raw_signals.
      Exp 37: gate positions show LOWER varentropy at the same H level —
      symmetric multi-automaton competition (equal deadlock), not asymmetric.
      Varentropy from top-5 is a partial measure (top-5 only) but tracks the
      same distinction: equal competition → low varentropy; unequal → high.

  D9. detect_gates() is a new standalone gate detector operating directly on
      the H trace (find_peaks on H, no band partitioning required). This
      standardises the gate detection used ad-hoc across Exps 32-37 scripts.
      Optional margin_filter keeps only deadlocked gates (D7).

  D10. span_stats() computes the inter-gate interval (span) distribution.
       The span framing (2026-06-12): the span between gate events is the
       primary unit of analysis; gates are span BOUNDARIES. The span-length
       distribution characterises response structure more precisely than
       gate count alone.

  D11. Gate quality classification added to detect_gates() output:
       'deadlocked'  — margin < THETA_MARGIN_DEADLOCK (0.5 nats): top-2 nearly tied,
                       genuine multi-automaton equal competition (Exp 37 median gate)
       'contested'   — margin 0.5–2.0 nats: some competition, not clearly committed
       'decided'     — margin > 2.0 nats: one clear winner despite high H;
                       likely single-automaton uncertainty, not fibre crossing

  D12. detect_bursts() / BurstEvent: gate doubling and burst detection.
       A burst is ≥2 consecutive GateEvents within BURST_WINDOW tokens where
       each inter-gate interval contains a genuine trough (H < THETA_LOW).
       Fable kill-test: trough_valid[i] is True only when the H trace returns
       below THETA_LOW between the two sub-gates — confirming two distinct events,
       not one ragged event. Burst order, inter-gate gaps, and clock-spacing are
       reported. burst_summary() aggregates across a burst list.

All other lib31 functions (partition, four_states, event_matrix, agenda, etc.)
are reproduced verbatim from lib31. Check lib31.py for the D1-D6 design decisions.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import kstest, expon

# ── Constants (lib31 preserved + lib32 additions) ─────────────────────────────

MIN_DWELL_EVENTS = 20

VOCAB_SIZE   = 100_000
LOG_VOCAB    = np.log(VOCAB_SIZE)
TAIL_THRESHOLD = 0.01

STATE_TRUE_COMMIT    = 0
STATE_FALSE_COMMIT   = 1
STATE_NARROW_CONTEST = 2
STATE_BROAD_CONTEST  = 3
STATE_NAMES = {0: "true_commit", 1: "false_commit",
               2: "narrow_contest", 3: "broad_contest"}

# NEW (D9, D7): gate detection thresholds, consolidated here for the first time.
# Previously scattered across individual experiment scripts.
THETA_GATE           = 0.5    # H threshold for gate peak detection
THETA_PROM           = 0.3    # minimum peak prominence
THETA_LOW            = 0.15   # H below this = committed (post-gate)
THETA_HIGH           = 0.40   # H above this = still contested (post-gate)

# NEW (D11): margin classification thresholds, derived from Exp 37 distribution.
# gate median margin = 0.000, nongate median = 2.0 nats.
THETA_MARGIN_DEADLOCK  = 0.5   # top2_margin < this → 'deadlocked' gate
THETA_MARGIN_DECIDED   = 2.0   # top2_margin > this → 'decided' (single-automaton noise)

# NEW (D12): burst detection thresholds.
# BURST_WINDOW: max gap (tokens) between consecutive gate peaks to be burst candidates.
# CLOCK_WINDOW: gap ≤ this is "clock-spaced" (Exp 36: committed_run=3 for solved carries).
BURST_WINDOW = 10   # gates ≤ 10 tokens apart are candidates for the same burst
CLOCK_WINDOW = 6    # gaps ≤ 6 tokens match the token-clock floor (3 ± tolerance)


# ── Raw signals ────────────────────────────────────────────────────────────────

def raw_signals(logprobs_seq, top_tokens=None, vocab_size=VOCAB_SIZE):
    """
    Per-token signal spine from top-5 log-probs.

    UPGRADED (D7, D8): margin is now documented as PRIMARY gate instrument.
    varentropy is NEW (Exp 37).

    Returns dict:
      h          : Shannon entropy (nats) of top-5 slice, unsmoothed
      margin     : [PRIMARY — D7] top-1 minus top-2 logprob gap.
                   Small margin (≈0) = near-equal competition = genuine gate.
                   Large margin (>2) = clear winner = likely not a fibre crossing.
                   Exp 37: median margin at gates = 0.000, at non-gates = 2.0.
      varentropy : [NEW — D8] Var(surprise) from top-5 distribution.
                   = E[(log p)²] - H²
                   Exp 37: gate varentropy < nongate at same H level —
                   gates show SYMMETRIC equal competition (uniform competitors),
                   not asymmetric (one strong winner). Low varentropy at high H
                   = multiple automata pushing with equal weight.
      rank_decay : slope of logprob vs rank (negative = focused, near-0 = flat)
      tail       : probability mass outside top-5 = 1 - sum(exp(lps)), clipped
      fold_depth : H + tail * log(vocab_size) — linear upper-bound on true entropy
      top_ids    : top-1 token identities if provided, else None
    """
    n = len(logprobs_seq)
    h = np.zeros(n)
    margin   = np.zeros(n)
    varent   = np.zeros(n)    # NEW (D8)
    rdecay   = np.zeros(n)
    tail     = np.zeros(n)

    for i, lps in enumerate(logprobs_seq):
        lp_raw = np.array(lps, dtype=np.float64)
        tail[i] = float(np.clip(1.0 - np.sum(np.exp(lp_raw)), 0.0, 1.0))
        lp = lp_raw - lp_raw.max()
        p = np.exp(lp); p /= p.sum()
        h[i]      = float(-np.sum(p * np.log(p + 1e-12)))
        margin[i] = float(lp_raw[0] - lp_raw[1]) if len(lp_raw) > 1 else 0.0
        k = len(lp_raw)
        rdecay[i] = float(np.polyfit(np.arange(k, dtype=float), lp_raw, 1)[0])

        # NEW (D8): varentropy = E[(log p)^2] - H^2 = Var(surprise) over top-5
        log_p = np.log(p + 1e-12)
        e_log2p = float(np.sum(p * log_p * log_p))    # E[(log p)^2], negative
        varent[i] = max(0.0, e_log2p - h[i] * h[i])  # Var(-log p) >= 0

    fold_depth = h + tail * np.log(vocab_size)

    return dict(h=h, margin=margin, varentropy=varent,    # varentropy NEW
                rank_decay=rdecay, tail=tail,
                fold_depth=fold_depth,
                top_ids=list(top_tokens) if top_tokens is not None else None)


# ── NEW: Standalone gate detector (D9) ────────────────────────────────────────

@dataclass
class GateEvent:
    """
    A single gate event detected in the H trace.

    NEW (D9, D11): replaces scattered find_peaks calls across Exps 32-37.
    """
    t:            int           # token position of H peak
    H_peak:       float         # H value at peak
    prominence:   float         # peak prominence
    margin:       float         # top2_margin at peak (D7)
    margin_class: str           # 'deadlocked' | 'contested' | 'decided' (D11)
    varentropy:   float         # varentropy at peak (D8)
    gate_type:    str           # 'T1' | 'T2' | 'unclassified'
    approach_width: int         # tokens before peak with H > THETA_GATE
    committed_run:  int         # consecutive tokens after peak with H < THETA_LOW


def _classify_margin(margin_val: float) -> str:
    """
    NEW (D11): classify a gate by its top2_margin.

    deadlocked : margin < 0.5  — near-equal top-2, genuine multi-automaton competition
    contested  : 0.5 ≤ margin < 2.0  — some asymmetry but still a competition
    decided    : margin ≥ 2.0  — one clear winner, likely single-automaton noise

    Thresholds from Exp 37: gate median=0.000, nongate median=2.0 nats.
    """
    if margin_val < THETA_MARGIN_DEADLOCK:
        return 'deadlocked'
    if margin_val < THETA_MARGIN_DECIDED:
        return 'contested'
    return 'decided'


def detect_gates(h: np.ndarray,
                 margin: Optional[np.ndarray] = None,
                 varentropy: Optional[np.ndarray] = None,
                 theta_gate: float  = THETA_GATE,
                 theta_prom: float  = THETA_PROM,
                 theta_low:  float  = THETA_LOW,
                 theta_high: float  = THETA_HIGH,
                 post_win:   tuple  = (5, 15),
                 approach_win: int  = 10,
                 margin_filter: Optional[float] = None) -> List[GateEvent]:
    """
    NEW (D9): standalone gate detector operating directly on the H trace.

    Standardises the gate detection previously scattered across Exp 32-37 scripts
    (find_peaks + T1/T2 classification). All gate analyses should use this function.

    Parameters
    ----------
    h             : H trace (unsmoothed or minimally smoothed)
    margin        : top2_margin per token (from raw_signals). If None, margin
                    fields are set to NaN and margin_class = 'unknown'.
    varentropy    : varentropy per token (from raw_signals). If None, set to NaN.
    theta_gate    : minimum H to be a gate candidate (default 0.5 nats)
    theta_prom    : minimum peak prominence (default 0.3 nats)
    theta_low     : H below this → committed token (used for T2 and committed_run)
    theta_high    : H above this → still contested (used for T1 classification)
    post_win      : (lo, hi) offset window for T1/T2 post-gate mean H
    approach_win  : tokens before peak to measure approach_width
    margin_filter : if provided, only return gates with margin < margin_filter.
                    Use THETA_MARGIN_DEADLOCK (0.5) to keep only deadlocked gates.
                    NEW (D7): this is the precision filter that removes decided gates.

    Gate type classification (T1/T2):
      T1 : post_gate mean H[lo:hi] > theta_high  — approach without crossing
           (model still contested after the peak; multiple automata unresolved)
      T2 : post_gate mean H[lo:hi] < theta_low   — committed crossing
           (model snaps to a low-H attractor; one automaton wins)
      unclassified : between theta_low and theta_high, or window too short
    """
    peaks, props = find_peaks(h, height=theta_gate, prominence=theta_prom)
    lo, hi = post_win

    events: List[GateEvent] = []
    n = len(h)

    for idx, pos in enumerate(peaks):
        # T1/T2 classification
        window_start = pos + lo
        window_end   = pos + hi
        if window_end <= n and (window_end - window_start) >= 5:
            post_mean = float(np.mean(h[window_start:window_end]))
            if post_mean < theta_low:
                gtype = 'T2'
            elif post_mean > theta_high:
                gtype = 'T1'
            else:
                gtype = 'unclassified'
        else:
            gtype = 'unclassified'

        # Approach width: tokens in [pos-approach_win, pos) with H > theta_gate
        app_start = max(0, pos - approach_win)
        app_w = int(np.sum(h[app_start:pos] > theta_gate))

        # Committed run: consecutive tokens in [pos+1, pos+31) with H < theta_low
        committed = 0
        for t in range(pos + 1, min(n, pos + 31)):
            if h[t] < theta_low:
                committed += 1
            else:
                break

        # Margin / margin_class (D7)
        m_val = float(margin[pos]) if margin is not None else float('nan')
        m_cls = _classify_margin(m_val) if margin is not None else 'unknown'

        # Varentropy (D8)
        v_val = float(varentropy[pos]) if varentropy is not None else float('nan')

        # NEW (D7): margin filter — skip decided gates if filter active
        if margin_filter is not None and margin is not None:
            if m_val >= margin_filter:
                continue

        prom = float(props['prominences'][idx])

        events.append(GateEvent(
            t=int(pos), H_peak=float(h[pos]), prominence=prom,
            margin=m_val, margin_class=m_cls,
            varentropy=v_val,
            gate_type=gtype,
            approach_width=app_w,
            committed_run=committed,
        ))

    return events


# ── NEW: Burst detection (D12) ────────────────────────────────────────────────

@dataclass
class BurstEvent:
    """
    A gate doubling or burst: ≥2 consecutive GateEvents close in time, each
    separated by a genuine trough.

    NEW (D12). Fable kill-test: trough_valid[i] is True only when H drops below
    THETA_LOW between sub_gates[i] and sub_gates[i+1]. If the trough doesn't
    return near baseline, the two peaks are one ragged event, not a doubling.
    Only count bursts where all trough_valid entries are True.
    """
    sub_gates:      List[GateEvent]  # constituent gate events, in temporal order
    order:          int              # number of sub-gates (2=doubling, 3=tripling…)
    gaps:           List[int]        # inter-sub-gate spacings in tokens
    trough_H:       List[float]      # min H in each inter-gate interval
    trough_valid:   List[bool]       # each trough returns to < trough_max (kill-test)
    is_valid:       bool             # True if ALL troughs are valid (genuine burst)
    is_clock_spaced: bool            # True if majority of gaps ≤ CLOCK_WINDOW


def detect_bursts(gates: List[GateEvent],
                  h: np.ndarray,
                  burst_window: int   = BURST_WINDOW,
                  trough_max:   float = THETA_LOW,
                  clock_window: int   = CLOCK_WINDOW) -> List[BurstEvent]:
    """
    NEW (D12): detect gate doubling and burst events.

    A burst is a maximal run of consecutive GateEvents where each adjacent pair
    is within burst_window tokens. Each pair is then tested against the
    Fable kill-test: the H trace must return below trough_max in the interval
    between the two peak positions.

    Parameters
    ----------
    gates        : list of GateEvent from detect_gates(), must be time-ordered
    h            : H trace (same sequence; must cover all gate positions)
    burst_window : max inter-peak gap (tokens) to be burst candidates
    trough_max   : H must drop below this between two sub-peaks (kill-test)
    clock_window : gaps ≤ this are flagged as clock-spaced (Exp 36: floor=3 tokens)

    Returns
    -------
    List of BurstEvent, one per candidate burst of order ≥ 2.
    Singletons (non-bursting gates) are NOT returned.
    BurstEvents with is_valid=False had at least one trough that did not return
    to baseline — these are ragged single events and should be excluded from
    analyses of true doubling.
    """
    if len(gates) < 2:
        return []

    # Group gates into runs: adjacent gates within burst_window tokens
    runs: List[List[GateEvent]] = []
    current_run = [gates[0]]
    for g in gates[1:]:
        if g.t - current_run[-1].t <= burst_window:
            current_run.append(g)
        else:
            if len(current_run) >= 2:
                runs.append(current_run)
            current_run = [g]
    if len(current_run) >= 2:
        runs.append(current_run)

    bursts: List[BurstEvent] = []
    for run in runs:
        gaps: List[int] = []
        trough_H: List[float] = []
        trough_valid: List[bool] = []

        for i in range(len(run) - 1):
            t1, t2 = run[i].t, run[i + 1].t
            gap = t2 - t1
            gaps.append(gap)
            # trough: min H in the exclusive interval between the two peaks
            if t2 > t1 + 1:
                trough = float(np.min(h[t1 + 1: t2]))
            else:
                trough = float(h[t1])  # adjacent tokens; use peak H as worst case
            trough_H.append(trough)
            trough_valid.append(trough < trough_max)

        is_valid = all(trough_valid)
        clock_count = sum(1 for g in gaps if g <= clock_window)
        is_clock = clock_count >= len(gaps) / 2   # majority clock-spaced

        bursts.append(BurstEvent(
            sub_gates=run,
            order=len(run),
            gaps=gaps,
            trough_H=trough_H,
            trough_valid=trough_valid,
            is_valid=is_valid,
            is_clock_spaced=is_clock,
        ))

    return bursts


def burst_summary(bursts: List[BurstEvent], n_gates: int) -> Dict[str, Any]:
    """
    NEW (D12): aggregate statistics over a list of BurstEvents.

    Returns burst fraction (fraction of gates that are part of a valid burst),
    order distribution, mean intra-burst gap, and clock-spacing fraction.
    """
    valid = [b for b in bursts if b.is_valid]
    n_burst_gates = sum(b.order for b in valid)
    all_gaps = [g for b in valid for g in b.gaps]
    orders = [b.order for b in valid]

    return dict(
        n_bursts_total=len(bursts),
        n_bursts_valid=len(valid),
        n_burst_gates=n_burst_gates,
        burst_gate_frac=n_burst_gates / max(1, n_gates),
        order_dist={k: orders.count(k) for k in sorted(set(orders))} if orders else {},
        mean_intra_gap=float(np.mean(all_gaps)) if all_gaps else float('nan'),
        median_intra_gap=float(np.median(all_gaps)) if all_gaps else float('nan'),
        clock_spaced_frac=float(sum(1 for g in all_gaps if g <= CLOCK_WINDOW)
                                / max(1, len(all_gaps))),
        n_invalid_bursts=len(bursts) - len(valid),
    )


# ── NEW: Span statistics (D10) ────────────────────────────────────────────────

def span_stats(gates: List[GateEvent], n_tokens: int) -> Dict[str, Any]:
    """
    NEW (D10): compute the inter-gate interval (span-length) distribution.

    The span framing (2026-06-12): the span between consecutive gate events
    is the primary unit of analysis. Gates are span BOUNDARIES, not objects.

    The span-length distribution characterises response structure:
      - Long spans, few gates  → tight derivation / committed reasoning
      - Short spans, many gates → fragmented / uncommitted generation

    The mode at ~3 tokens (observed 2026-06-12) reflects the token-clock floor:
    the minimum span set by the structural template tokens following a gate.

    Returns:
      n_spans        : number of inter-gate intervals
      spans          : raw list of span lengths (tokens)
      mean, median   : central tendency
      p25, p75, p95  : percentiles
      token_clock_frac: fraction of spans ≤ 5 tokens (below the token clock floor)
      long_span_frac  : fraction of spans ≥ 20 tokens (genuine coherence regions)
      gate_density    : gates per 100 tokens
    """
    positions = [g.t for g in gates]
    if len(positions) < 2:
        return dict(n_spans=0, spans=[], mean=float('nan'), median=float('nan'),
                    p25=float('nan'), p75=float('nan'), p95=float('nan'),
                    token_clock_frac=float('nan'), long_span_frac=float('nan'),
                    gate_density=float(len(positions)) / max(1, n_tokens) * 100)

    spans = [positions[i+1] - positions[i] for i in range(len(positions)-1)]
    arr = np.array(spans, dtype=float)

    return dict(
        n_spans=len(spans),
        spans=spans,
        mean=float(arr.mean()),
        median=float(np.median(arr)),
        p25=float(np.percentile(arr, 25)),
        p75=float(np.percentile(arr, 75)),
        p95=float(np.percentile(arr, 95)),
        # NEW: token_clock_frac — spans at or below the clock floor
        # Exp 37 analysis: mode at gap=3, minimum set by template structure
        token_clock_frac=float((arr <= 5).mean()),
        # long_span_frac: spans long enough to constitute coherent regions
        long_span_frac=float((arr >= 20).mean()),
        gate_density=float(len(positions)) / max(1, n_tokens) * 100,
    )


# ── NEW: Gate summary statistics (D7, D8, D11) ────────────────────────────────

def gate_summary(gates: List[GateEvent], n_tokens: int) -> Dict[str, Any]:
    """
    NEW: aggregate statistics over a list of GateEvents.

    Extends the lib31 meta scalars with margin and varentropy statistics
    from Exp 37, and span statistics from D10.
    """
    if not gates:
        return dict(n_gates=0, gate_density=0.0,
                    type_w_frac=float('nan'),
                    deadlock_frac=float('nan'),
                    decided_frac=float('nan'),
                    mean_margin=float('nan'),
                    median_margin=float('nan'),
                    mean_varentropy_at_gates=float('nan'),
                    mean_approach_width=float('nan'),
                    mean_committed_run=float('nan'))

    n = len(gates)
    t1 = sum(1 for g in gates if g.gate_type == 'T1')
    # type_w_frac: fraction of T1 (approach without crossing).
    # lib31 called this 'type_w_frac'; preserved for backward compatibility.
    type_w_frac = t1 / n

    margins   = [g.margin    for g in gates if np.isfinite(g.margin)]
    varents   = [g.varentropy for g in gates if np.isfinite(g.varentropy)]

    # NEW (D11): deadlock_frac and decided_frac
    deadlock_frac = sum(1 for g in gates if g.margin_class == 'deadlocked') / n
    decided_frac  = sum(1 for g in gates if g.margin_class == 'decided')    / n

    sp = span_stats(gates, n_tokens)

    return dict(
        n_gates=n,
        gate_density=float(n) / max(1, n_tokens) * 100,
        type_w_frac=type_w_frac,
        # NEW (D11): margin-based classification
        deadlock_frac=deadlock_frac,    # fraction of gates with near-equal top-2
        decided_frac=decided_frac,      # fraction with decided winner (noise candidates)
        mean_margin=float(np.mean(margins)) if margins else float('nan'),
        median_margin=float(np.median(margins)) if margins else float('nan'),
        # NEW (D8): varentropy at gate positions
        mean_varentropy_at_gates=float(np.mean(varents)) if varents else float('nan'),
        # approach and committed_run
        mean_approach_width=float(np.mean([g.approach_width for g in gates])),
        mean_committed_run =float(np.mean([g.committed_run  for g in gates])),
        # NEW (D10): span statistics
        **{f'span_{k}': v for k, v in sp.items() if k not in ('spans',)},
    )


# ── Everything below is verbatim from lib31 ───────────────────────────────────
# (reproduced here so lib32 is self-contained; no functional changes)

@dataclass
class BandPartition:
    edges:   np.ndarray
    labels:  np.ndarray
    n_bands: int
    centers: np.ndarray
    names:   list
    method:  str = "unknown"

    def band_name(self, idx):
        return self.names[idx] if idx < len(self.names) else f"band{idx}"


def find_elbow(h, n_bins=60, smooth_sigma=1.5, drop_factor=5.0, min_spike_frac=0.25):
    if len(h) < 20: return None
    counts, bin_edges = np.histogram(h, bins=n_bins)
    smooth = gaussian_filter1d(counts.astype(float), sigma=smooth_sigma)
    peak_val = smooth.max()
    if peak_val == 0: return None
    peak_idx = int(np.argmax(smooth))
    spike_mass = smooth[:peak_idx + 2].sum()
    if spike_mass / smooth.sum() < min_spike_frac: return None
    threshold = peak_val / drop_factor
    for i in range(peak_idx + 1, len(smooth) - 1):
        if smooth[i] < threshold:
            if smooth[i + 1] < threshold * 2.0:
                return float(bin_edges[i])
    return None


def find_band_edges(h, n_bins=60, smooth_sigma=1.5, min_gap_rel=0.12,
                    elbow_drop_factor=5.0):
    if len(h) < 20: return np.array([]), "none"
    counts, bin_edges = np.histogram(h, bins=n_bins)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    smooth  = gaussian_filter1d(counts.astype(float), sigma=smooth_sigma)
    peak_val = smooth.max()
    if peak_val == 0: return np.array([]), "none"
    valleys, _ = find_peaks(-smooth, prominence=min_gap_rel * peak_val)
    if len(valleys) > 0:
        return centers[valleys], "gap"
    elbow = find_elbow(h, n_bins, smooth_sigma, elbow_drop_factor)
    if elbow is not None:
        return np.array([elbow]), "elbow"
    return np.array([]), "none"


def partition(h, edges=None, n_bins=60, smooth_sigma=1.5, min_gap_rel=0.12):
    method = "frozen"
    if edges is None:
        edges, method = find_band_edges(h, n_bins, smooth_sigma, min_gap_rel)
    edges = np.sort(edges)
    n_bands = len(edges) + 1
    labels = np.zeros(len(h), dtype=int)
    for i, e in enumerate(edges):
        labels[h > e] = i + 1
    centers = np.array([
        float(h[labels == b].mean()) if (labels == b).any() else float("nan")
        for b in range(n_bands)
    ])
    if n_bands == 1:
        names = ["high" if (np.isnan(centers[0]) or centers[0] > 0.5) else "low"]
    elif n_bands == 2:
        names = ["low", "high"]
    else:
        names = ["low"] + [f"mid" if i == 1 else f"mid{i}"
                           for i in range(1, n_bands - 1)] + ["high"]
    bp = BandPartition(edges=edges, labels=labels, n_bands=n_bands,
                       centers=centers, names=names)
    bp.method = method
    return bp


def four_states(h, tail, theta_H, theta_tail=TAIL_THRESHOLD):
    h_high  = h    >= theta_H
    t_high  = tail >= theta_tail
    states  = np.zeros(len(h), dtype=int)
    states[~h_high & ~t_high] = STATE_TRUE_COMMIT
    states[~h_high &  t_high] = STATE_FALSE_COMMIT
    states[ h_high & ~t_high] = STATE_NARROW_CONTEST
    states[ h_high &  t_high] = STATE_BROAD_CONTEST
    return states


def four_state_summary(states):
    n = len(states)
    return {STATE_NAMES[s]: float((states == s).sum()) / n for s in range(4)}


def event_matrix(labels, n_bands):
    C = np.zeros((n_bands, n_bands), dtype=int)
    for t in range(len(labels) - 1):
        a, b = int(labels[t]), int(labels[t + 1])
        if a != b:
            C[a, b] += 1
    row_sums = C.sum(axis=1, keepdims=True)
    safe = np.where(row_sums > 0, row_sums, 1)
    P = np.where(row_sums > 0, C / safe, 0.0)
    return C, P


def pool_event_matrices(matrices, n_bands):
    C_pool = np.zeros((n_bands, n_bands), dtype=int)
    for C in matrices:
        C_pool += C
    row_sums = C_pool.sum(axis=1, keepdims=True)
    safe = np.where(row_sums > 0, row_sums, 1)
    P_pool = np.where(row_sums > 0, C_pool / safe, 0.0)
    return C_pool, P_pool


def dwell_times(labels, n_bands):
    dwells = {b: [] for b in range(n_bands)}
    if len(labels) == 0: return dwells
    current, count = int(labels[0]), 1
    for b in labels[1:]:
        b = int(b)
        if b == current:
            count += 1
        else:
            dwells[current].append(count)
            current, count = b, 1
    dwells[current].append(count)
    return dwells


def tail_test(dwell_list):
    n = len(dwell_list)
    if n < MIN_DWELL_EVENTS:
        return dict(n=n, inconclusive=True,
                    reason=f"only {n} events, need {MIN_DWELL_EVENTS}")
    x = np.array(sorted(dwell_list), dtype=float)
    thresholds = x[:int(n * 0.8)]
    mef_vals = [(float(t), float(x[x > t].mean() - t))
                for t in thresholds if (x > t).sum() > 2]
    mef_slope = float("nan")
    if len(mef_vals) >= 5:
        ts, ms = zip(*mef_vals)
        mef_slope = float(np.polyfit(ts, ms, 1)[0])
    lam = 1.0 / x.mean()
    ks_stat, _ = kstest(x, expon(scale=1.0 / lam).cdf)
    return dict(
        n=n, inconclusive=False,
        mean=float(x.mean()), median=float(np.median(x)),
        p95=float(np.percentile(x, 95)), p99=float(np.percentile(x, 99)),
        mef_slope=mef_slope,
        is_heavy=mef_slope > 0.05 if not np.isnan(mef_slope) else False,
        exponential_ks=float(ks_stat),
    )


def _jsd(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    p = p / (p.sum() + 1e-12); q = q / (q.sum() + 1e-12)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / (b[mask] + 1e-12))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def agenda(obs_events, int_events, n_bands):
    obs_sums = obs_events.sum(axis=1, keepdims=True)
    int_sums = int_events.sum(axis=1, keepdims=True)
    safe_obs = np.where(obs_sums > 0, obs_sums, 1)
    safe_int = np.where(int_sums > 0, int_sums, 1)
    P_obs = np.where(obs_sums > 0, obs_events / safe_obs, 0.0)
    P_int = np.where(int_sums > 0, int_events / safe_int, 0.0)
    total_exits = obs_sums.sum()
    jsd_total = 0.0
    if total_exits > 0:
        for i in range(n_bands):
            w = float(obs_sums[i, 0]) / float(total_exits)
            if w > 0 and (P_obs[i].sum() > 0 or P_int[i].sum() > 0):
                jsd_total += w * _jsd(P_obs[i], P_int[i])
    delta = P_obs - P_int
    return dict(jsd=jsd_total, delta=delta, P_obs=P_obs, P_int=P_int)


def recurrence_matrix(h, epsilon=None):
    h = np.asarray(h, dtype=float)
    dist = np.abs(h[:, None] - h[None, :])
    if epsilon is None:
        n = len(h)
        if n > 300:
            idx = np.random.default_rng(0).integers(0, n, size=300)
            sample_dist = np.abs(h[idx, None] - h[None, idx]).ravel()
        else:
            sample_dist = dist.ravel()
        positive = sample_dist[sample_dist > 0]
        epsilon = float(np.percentile(positive, 10)) if len(positive) > 0 else 1e-6
    R = (dist < epsilon).astype(np.uint8)
    np.fill_diagonal(R, 0)
    return R, float(epsilon)


def rqa_stats(R, min_line=2):
    n = R.shape[0]
    RR = float(R.sum()) / (n * (n - 1)) if n > 1 else 0.0
    def run_lengths(lines):
        lengths = []
        for line in lines:
            count = 0
            for v in line:
                if v:
                    count += 1
                elif count >= min_line:
                    lengths.append(count); count = 0
                else:
                    count = 0
            if count >= min_line:
                lengths.append(count)
        return lengths
    vert_runs = run_lengths(R.T)
    diag_runs = run_lengths([np.diag(R, d) for d in range(-(n-1), n) if d != 0])
    total = float(R.sum())
    lam_pts = sum(v * c for v, c in zip(*np.unique(vert_runs, return_counts=True))) \
              if vert_runs else 0
    det_pts = sum(v * c for v, c in zip(*np.unique(diag_runs, return_counts=True))) \
              if diag_runs else 0
    return dict(RR=RR,
                laminarity=lam_pts / total if total > 0 else 0.0,
                DET=det_pts / total if total > 0 else 0.0,
                mean_diag=float(np.mean(diag_runs)) if diag_runs else 0.0,
                trapping=float(np.mean(vert_runs)) if vert_runs else 0.0)


def carrier_autocorr(h, max_lag=120, smooth_sigma=4.0):
    h_s = gaussian_filter1d(h.astype(float), sigma=smooth_sigma)
    n = len(h_s)
    h_norm = h_s - h_s.mean()
    acf_full = np.fft.irfft(np.abs(np.fft.rfft(h_norm)) ** 2, n=n)
    acf = acf_full[:max_lag + 1]
    acf /= acf[0] if acf[0] != 0 else 1.0
    peaks, _ = find_peaks(acf[5:], prominence=0.05)
    T_carrier = float(peaks[0] + 5) if len(peaks) > 0 else None
    h_peaks, _ = find_peaks(h_s, prominence=0.05)
    loops_100 = float(len(h_peaks) / n * 100)
    return dict(T_carrier=T_carrier, loops_100=loops_100,
                acf=acf, lags=np.arange(max_lag + 1))


def gate_events(h, margin, labels, tail=None, theta_tail=TAIL_THRESHOLD):
    """lib31 gate_events, preserved verbatim. Use detect_gates() for new analyses."""
    n = len(h)
    has_tail = tail is not None
    fold_d = h + (tail * LOG_VOCAB if has_tail else np.zeros(n))
    events = []
    for t in range(3, n - 3):
        if labels[t] != 0 or labels[t - 1] == 0: continue
        if has_tail and tail[t] >= theta_tail: continue
        pre_h   = float(h[max(0, t-3):t].mean())
        post_h  = float(h[t:min(n, t+3)].mean())
        delta_h = pre_h - post_h
        if delta_h < 0.05: continue
        pre_fd = fold_d[max(0, t-3):t]
        two_stroke = (len(pre_fd) >= 2 and
                      float(pre_fd[-1]) > float(pre_fd[-2]) and
                      float(pre_fd.max()) > fold_d[t])
        dwell_before = 0
        for s in range(t - 1, -1, -1):
            if labels[s] == 0: break
            dwell_before += 1
        events.append(dict(
            t=t, pre_h=pre_h, post_h=post_h, delta_h=delta_h,
            pre_fold_depth=float(pre_fd.max()) if len(pre_fd) > 0 else 0.0,
            margin_at_t=float(margin[t]),
            tail_at_t=float(tail[t]) if has_tail else None,
            two_stroke=two_stroke, dwell_before=dwell_before,
            state_before=int(labels[t - 1]),
        ))
    return events


def cycling_index(top_ids, labels, contested_bands):
    if top_ids is None: return []
    n = len(labels)
    results = []
    in_dwell, dwell_start = False, 0
    for t in range(n):
        if labels[t] in contested_bands and not in_dwell:
            in_dwell, dwell_start = True, t
        elif labels[t] not in contested_bands and in_dwell:
            in_dwell = False
            ids = top_ids[dwell_start:t]
            if len(ids) < 2: continue
            seen, changes, cycles = set(), 0, 0
            for i, tid in enumerate(ids):
                if i == 0: seen.add(tid); continue
                if tid != ids[i - 1]:
                    changes += 1
                    if tid in seen: cycles += 1
                seen.add(tid)
            results.append(dict(t_start=dwell_start, length=t - dwell_start,
                                n_changes=changes, n_cycles=cycles,
                                cycling=cycles / changes if changes > 0 else 0.0))
    return results


def phase_surrogate(h, stat_fn, n_surrogates=200, rng_seed=42):
    observed = stat_fn(h)
    rng = np.random.default_rng(rng_seed)
    h_f = np.fft.rfft(h)
    amplitudes = np.abs(h_f)
    null_vals = []
    for _ in range(n_surrogates):
        phases = rng.uniform(0, 2 * np.pi, len(h_f))
        h_surr = np.fft.irfft(amplitudes * np.exp(1j * phases), n=len(h))
        try: null_vals.append(float(stat_fn(h_surr)))
        except Exception: pass
    null_arr = np.array(null_vals)
    return dict(
        observed=float(observed),
        null_median=float(np.median(null_arr)) if len(null_arr) else float("nan"),
        null_95th=float(np.percentile(null_arr, 95)) if len(null_arr) else float("nan"),
        p_above=float((null_arr < observed).mean()) if len(null_arr) else float("nan"),
    )


def analyse_run(logprobs_seq, top_tokens=None,
                frozen_edges=None, n_surrogates=200, rqa_max_n=400):
    """
    Full analysis of one response. UPGRADED: now also runs detect_gates()
    and gate_summary() with margin and span statistics.
    """
    sig = raw_signals(logprobs_seq, top_tokens)
    h, margin, tail = sig["h"], sig["margin"], sig["tail"]
    varent    = sig["varentropy"]    # NEW (D8)
    fold_depth = sig["fold_depth"]
    n = len(h)

    bp = partition(h, edges=frozen_edges)
    theta_H  = float(bp.edges[0]) if len(bp.edges) > 0 else float(h.mean())
    states   = four_states(h, tail, theta_H)
    state_fracs = four_state_summary(states)
    C, P = event_matrix(bp.labels, bp.n_bands)
    dw = dwell_times(bp.labels, bp.n_bands)
    dwell_out = {}
    for b, lengths in dw.items():
        dwell_out[b] = dict(band_name=bp.band_name(b), lengths=lengths,
                            tail=tail_test(lengths))
    car = carrier_autocorr(h)
    h_rqa = h[:rqa_max_n] if n > rqa_max_n else h
    R, eps = recurrence_matrix(h_rqa)
    rqa = rqa_stats(R); rqa["epsilon"] = eps

    gates_lib31 = gate_events(h, margin, bp.labels, tail=tail)

    # NEW (D9): also run detect_gates for span analysis and margin classification
    gates_lib32 = detect_gates(h, margin=margin, varentropy=varent)
    g_summary   = gate_summary(gates_lib32, n)

    contested = [b for b in range(bp.n_bands) if b > 0]
    cyc = cycling_index(sig["top_ids"], bp.labels, contested) if sig["top_ids"] else []
    surrogates = {}
    if n_surrogates > 0:
        def lam_stat(hs):
            return rqa_stats(recurrence_matrix(hs[:rqa_max_n])[0])["laminarity"]
        def mcd_stat(hs):
            bp_s = partition(hs, edges=bp.edges)
            dl = dwell_times(bp_s.labels, bp_s.n_bands)
            cd = [v for b in range(1, bp_s.n_bands) for v in dl.get(b, [])]
            return float(np.mean(cd)) if len(cd) >= 2 else float("nan")
        surrogates["laminarity"]           = phase_surrogate(h, lam_stat, n_surrogates)
        surrogates["mean_contested_dwell"] = phase_surrogate(h, mcd_stat, n_surrogates)

    contested_dwells = [v for b in range(1, bp.n_bands) for v in dw.get(b, [])]
    narrow_gates  = [g for g in gates_lib31
                     if states[max(0, g["t"]-1)] == STATE_NARROW_CONTEST]
    broad_attempt = [g for g in gates_lib31
                     if states[max(0, g["t"]-1)] == STATE_BROAD_CONTEST]

    return dict(
        signals=sig, bands=bp,
        states=states, state_fracs=state_fracs,
        event_counts=C, event_probs=P,
        dwells=dwell_out,
        carrier=car, rqa=rqa,
        gates=gates_lib31,
        gates_v2=gates_lib32,          # NEW (D9): detect_gates() output
        gate_summary=g_summary,        # NEW: margin + span statistics
        cycling=cyc,
        surrogates=surrogates,
        meta=dict(
            n_tokens=n, n_bands=bp.n_bands, band_method=bp.method,
            band_names=bp.names, band_centers=bp.centers.tolist(),
            band_edges=bp.edges.tolist(),
            n_exits=int(C.sum()),
            n_gate_events=len(gates_lib31),
            n_broad_contest_gates=len(broad_attempt),
            n_narrow_contest_gates=len(narrow_gates),
            two_stroke_frac=(sum(g["two_stroke"] for g in gates_lib31) /
                             len(gates_lib31) if gates_lib31 else float("nan")),
            mean_pre_fold_depth=(float(np.mean([g["pre_fold_depth"]
                                 for g in gates_lib31]))
                                 if gates_lib31 else float("nan")),
            n_contested_dwells=len(contested_dwells),
        ),
    )


def intrinsic_reference(logprobs_list, top_tokens_list=None):
    if top_tokens_list is None:
        top_tokens_list = [None] * len(logprobs_list)
    all_h = np.concatenate([raw_signals(lps)["h"] for lps in logprobs_list])
    frozen_edges, _ = find_band_edges(all_h)
    n_bands = len(frozen_edges) + 1
    per_run = [analyse_run(lps, tt, frozen_edges=frozen_edges, n_surrogates=0)
               for lps, tt in zip(logprobs_list, top_tokens_list)]
    pooled_C, pooled_P = pool_event_matrices(
        [r["event_counts"] for r in per_run], n_bands)
    return dict(frozen_edges=frozen_edges, pooled_C=pooled_C, pooled_P=pooled_P,
                per_run=per_run, n_bands=n_bands)


def flatten(result, intrinsic=None):
    """
    Flat dict of load-bearing scalars. UPGRADED: adds margin, varentropy,
    and span statistics from lib32 gate_summary.
    """
    meta = result["meta"]
    car  = result["carrier"]
    rqa  = result["rqa"]
    bp   = result["bands"]
    C, P = result["event_counts"], result["event_probs"]
    dw   = result["dwells"]
    surr = result["surrogates"]
    gates = result["gates"]
    # NEW: lib32 gate summary
    gs   = result.get("gate_summary", {})

    low_tail       = dw.get(0, {}).get("tail", {})
    cont_dwells_all = [v for b in range(1, bp.n_bands)
                       for v in dw.get(b, {}).get("lengths", [])]
    cont_tail      = tail_test(cont_dwells_all)
    n_b = bp.n_bands
    offdiag = float(P[~np.eye(n_b, dtype=bool)].sum()) if n_b > 1 else 0.0
    sf = result.get("state_fracs", {})

    out = dict(
        n_tokens=meta["n_tokens"], n_bands=meta["n_bands"],
        band_method=meta.get("band_method", "unknown"),
        band_edges=meta["band_edges"], band_centers=meta["band_centers"],
        n_exits=meta["n_exits"],
        frac_true_commit   =sf.get("true_commit",    float("nan")),
        frac_false_commit  =sf.get("false_commit",   float("nan")),
        frac_narrow_contest=sf.get("narrow_contest", float("nan")),
        frac_broad_contest =sf.get("broad_contest",  float("nan")),
        mean_tail=float(result["signals"]["tail"].mean()),
        max_tail =float(result["signals"]["tail"].max()),
        mean_fold_depth=float(result["signals"]["fold_depth"].mean()),
        max_fold_depth =float(result["signals"]["fold_depth"].max()),
        T_carrier=car["T_carrier"], loops_100=car["loops_100"],
        laminarity=rqa["laminarity"], DET=rqa["DET"],
        mean_diag=rqa["mean_diag"], trapping=rqa["trapping"],
        low_dwell_mean=low_tail.get("mean"),
        low_dwell_mef=low_tail.get("mef_slope"),
        low_is_heavy=low_tail.get("is_heavy"),
        low_inconclusive=low_tail.get("inconclusive", True),
        cont_dwell_mean=cont_tail.get("mean"),
        cont_dwell_mef=cont_tail.get("mef_slope"),
        cont_is_heavy=cont_tail.get("is_heavy"),
        cont_inconclusive=cont_tail.get("inconclusive", True),
        cont_p99=cont_tail.get("p99"),
        offdiag_mass=offdiag,
        n_gates=meta["n_gate_events"],
        n_broad_gates =meta.get("n_broad_contest_gates",  0),
        n_narrow_gates=meta.get("n_narrow_contest_gates", 0),
        two_stroke_frac=meta["two_stroke_frac"],
        mean_pre_fold_depth=meta.get("mean_pre_fold_depth", float("nan")),
        lam_p_above=surr.get("laminarity", {}).get("p_above"),
        mcd_p_above=surr.get("mean_contested_dwell", {}).get("p_above"),
        # NEW (D7, D8, D10, D11): margin, varentropy, span statistics
        gate_deadlock_frac=gs.get("deadlock_frac",    float("nan")),
        gate_decided_frac =gs.get("decided_frac",     float("nan")),
        gate_mean_margin  =gs.get("mean_margin",       float("nan")),
        gate_median_margin=gs.get("median_margin",     float("nan")),
        gate_mean_varentropy=gs.get("mean_varentropy_at_gates", float("nan")),
        span_mean     =gs.get("span_mean",         float("nan")),
        span_median   =gs.get("span_median",       float("nan")),
        span_p95      =gs.get("span_p95",          float("nan")),
        span_clock_frac=gs.get("span_token_clock_frac", float("nan")),
        span_long_frac =gs.get("span_long_span_frac",   float("nan")),
    )

    if intrinsic is not None:
        agt = agenda(result["event_counts"], intrinsic["pooled_C"], n_b)
        out["agenda_jsd"]   = agt["jsd"]
        out["agenda_delta"] = agt["delta"].tolist()

    return out
