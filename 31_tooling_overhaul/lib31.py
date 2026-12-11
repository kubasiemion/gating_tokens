"""
Exp 31 — Theory-native analysis library.  Revision 2.

Six explicit design decisions (made before build, not defaulted):

  D1. Transition = band-change event only. Self-transitions excluded from the
      event matrix. Dwell-time distributions are stored separately and kept apart.
      The event matrix C[i,j] counts exits from band i that landed in band j (i≠j).

  D2. Band partition is frozen from the intrinsic (high-T) run and applied to the
      observed (low-T) run. Divergence is only meaningful when both runs share a
      partition over the same support. Caller owns the two-step protocol.

  D3. Two named sampling regimes:
        n_intrinsic_samples — stochastic runs at high T; each is an independent
                              sample of the branching-ratio distribution.
        n_determinism_runs  — greedy T=0 copies; must be bit-identical.
                              N here is a determinism check, not statistics.

  D4. MIN_DWELL_EVENTS = 20. Below this count, tail_test() returns inconclusive
      and refuses to call tail shape. Underpowered ≠ consistent with heavy tail.

  D5. Agenda divergence uses Jensen-Shannon (not KL). JSD is bounded, symmetric,
      and stable under sparsity. No smoothing parameter needed.

  D6. agenda() returns BOTH the JSD scalar and the signed per-edge matrix
      delta[i,j] = P_obs[i,j] - P_intrinsic[i,j]. Positive = preferred exit
      (enhanced above intrinsic). Negative = masked exit (suppressed below
      intrinsic). Returned from day one, interpreted in iteration 2.

Scope (iteration 1):
  Single prompt, single model, coarse bands, event matrix + dwell distributions,
  JSD scalar + signed-edge vector, regression test against exp 06-12.
  NOT: per-layer/per-head, aggregate-over-many-prompts, interpretation layer.
"""

import numpy as np
from dataclasses import dataclass
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import kstest, expon

# ── Constants ─────────────────────────────────────────────────────────────────

MIN_DWELL_EVENTS = 20       # D4: below this, tail shape is inconclusive

VOCAB_SIZE   = 100_000      # approximate GPT-4o vocabulary; adjust per model
LOG_VOCAB    = np.log(VOCAB_SIZE)   # ≈ 11.5 nats — converts tail prob to entropy scale
TAIL_THRESHOLD = 0.01       # minimum meaningful tail mass; below = effectively zero

# Four-state labels (H × tail space)
STATE_TRUE_COMMIT    = 0    # H low, tail low  — one winner globally
STATE_FALSE_COMMIT   = 1    # H low, tail high — spurious leader (old Otsu trap)
STATE_NARROW_CONTEST = 2    # H high, tail low — debating a known candidate set
STATE_BROAD_CONTEST  = 3    # H high, tail high — fold attempt, open field
STATE_NAMES = {0: "true_commit", 1: "false_commit",
               2: "narrow_contest", 3: "broad_contest"}


# ── Raw signals (compute once, everything derives from here) ──────────────────

def raw_signals(logprobs_seq, top_tokens=None, vocab_size=VOCAB_SIZE):
    """
    Per-token signal spine from top-5 log-probs.

    Returns dict:
      h          : Shannon entropy (nats) of top-5 slice, unsmoothed
      margin     : top-1 minus top-2 logprob gap (commitment strength)
      rank_decay : slope of logprob vs rank (negative = focused, near-0 = flat soup)
      tail       : probability mass outside top-5 = 1 - sum(exp(lps)), clipped [0,1]
      fold_depth : H + tail * log(vocab_size)
                   Linear upper-bound on true entropy assuming tail is uniformly
                   distributed over remaining vocabulary. Peaks at fold attempts
                   (broad contest) where both H and tail are high.
                   At true commitment: fold_depth → 0. At false commitment: H≈0
                   but fold_depth = tail * log(V) > 0 — the spurious commit is exposed.
      top_ids    : top-1 token identities if provided, else None
    """
    n = len(logprobs_seq)
    h, margin, rdecay = np.zeros(n), np.zeros(n), np.zeros(n)
    tail = np.zeros(n)

    for i, lps in enumerate(logprobs_seq):
        lp_raw = np.array(lps, dtype=np.float64)
        # tail from raw log-probs (before any shifting — API values sum ≤ 1)
        tail[i] = float(np.clip(1.0 - np.sum(np.exp(lp_raw)), 0.0, 1.0))
        # shift for numerically stable entropy / margin computation
        lp = lp_raw - lp_raw.max()
        p = np.exp(lp); p /= p.sum()
        h[i]      = float(-np.sum(p * np.log(p + 1e-12)))
        margin[i] = float(lp_raw[0] - lp_raw[1]) if len(lp_raw) > 1 else 0.0
        k = len(lp_raw)
        rdecay[i] = float(np.polyfit(np.arange(k, dtype=float), lp_raw, 1)[0])

    fold_depth = h + tail * np.log(vocab_size)

    return dict(h=h, margin=margin, rank_decay=rdecay, tail=tail,
                fold_depth=fold_depth,
                top_ids=list(top_tokens) if top_tokens is not None else None)


# ── Band detection (histogram-gap, not Otsu) ──────────────────────────────────

@dataclass
class BandPartition:
    """
    Data-derived partition of H into quasi-stationary bands.
    All edges are per-run, never fixed across runs.
    When comparing runs: derive from intrinsic, freeze, apply to observed (D2).
    method: 'gap' | 'elbow' | 'none' | 'frozen' — how edges were found.
    """
    edges:   np.ndarray   # band boundary H values, length = n_bands - 1
    labels:  np.ndarray   # per-token band index (0 = lowest H)
    n_bands: int
    centers: np.ndarray   # H centroid per band
    names:   list         # "low", "mid", "high", etc.
    method:  str = "unknown"

    def band_name(self, idx):
        return self.names[idx] if idx < len(self.names) else f"band{idx}"


def find_elbow(h, n_bins=60, smooth_sigma=1.5,
               drop_factor=5.0, min_spike_frac=0.25):
    """
    Elbow detector for spike+diffuse H distributions.

    When there is a dominant low-H spike (committed tokens) but no second
    peak (the contested region is a diffuse cloud), the gap-finder fails
    because the valley has no right-hand prominence. The elbow is the point
    where density drops sharply from the spike and stays low.

    Algorithm: find the histogram peak; scan rightward; return the first
    bin where smooth density < peak / drop_factor AND stays below 2×
    that threshold for the next bin (not a temporary dip).

    Returns: edge H value (float) or None if no clear spike.
    """
    if len(h) < 20:
        return None
    counts, bin_edges = np.histogram(h, bins=n_bins)
    smooth = gaussian_filter1d(counts.astype(float), sigma=smooth_sigma)
    peak_val = smooth.max()
    if peak_val == 0:
        return None

    peak_idx = int(np.argmax(smooth))

    # Spike must account for a meaningful fraction of the total mass
    spike_mass = smooth[:peak_idx + 2].sum()
    if spike_mass / smooth.sum() < min_spike_frac:
        return None     # no dominant spike, gap-finder is more appropriate

    threshold = peak_val / drop_factor
    for i in range(peak_idx + 1, len(smooth) - 1):
        if smooth[i] < threshold:
            # confirm it stays low in the next bin too (not a transient dip)
            if smooth[i + 1] < threshold * 2.0:
                return float(bin_edges[i])
    return None


def find_band_edges(h, n_bins=60, smooth_sigma=1.5, min_gap_rel=0.12,
                    elbow_drop_factor=5.0):
    """
    Locate band boundaries. Two-stage strategy:

    Stage 1 — Gap finder: valleys in the smoothed histogram (clean bimodal).
    Stage 2 — Elbow detector: right edge of dominant low-H spike (spike+diffuse).

    Returns (edges, method) where method is 'gap', 'elbow', or 'none'.
    """
    if len(h) < 20:
        return np.array([]), "none"

    counts, bin_edges = np.histogram(h, bins=n_bins)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    smooth  = gaussian_filter1d(counts.astype(float), sigma=smooth_sigma)
    peak_val = smooth.max()
    if peak_val == 0:
        return np.array([]), "none"

    # Stage 1: gap finder
    valleys, _ = find_peaks(-smooth, prominence=min_gap_rel * peak_val)
    if len(valleys) > 0:
        return centers[valleys], "gap"

    # Stage 2: elbow fallback
    elbow = find_elbow(h, n_bins, smooth_sigma, elbow_drop_factor)
    if elbow is not None:
        return np.array([elbow]), "elbow"

    return np.array([]), "none"


def partition(h, edges=None, n_bins=60, smooth_sigma=1.5, min_gap_rel=0.12):
    """
    Partition H trace into bands.

    If edges is provided (D2: frozen from intrinsic run), uses those.
    Otherwise auto-derives edges using gap-finder then elbow fallback.
    n_bands=1 is valid (uniform H: vacuum with one high band).

    BandPartition.method records which detection strategy was used.
    """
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
    bp.method = method   # 'gap', 'elbow', 'none', or 'frozen'
    return bp


# ── Four-state classifier (H × tail space) ───────────────────────────────────

def four_states(h, tail, theta_H, theta_tail=TAIL_THRESHOLD):
    """
    Classify each token into one of four dynamical states.

    theta_H    : H band edge (from partition or elbow detector)
    theta_tail : tail threshold (default TAIL_THRESHOLD = 0.01)

    States:
      0 TRUE_COMMIT    — H < θ_H, tail < θ_tail: one winner globally
      1 FALSE_COMMIT   — H < θ_H, tail ≥ θ_tail: spurious leader
                         (top-1 wins within top-5 but distribution still flat)
                         Old Otsu called this "committed" — it isn't.
      2 NARROW_CONTEST — H ≥ θ_H, tail < θ_tail: debating a known candidate set
      3 BROAD_CONTEST  — H ≥ θ_H, tail ≥ θ_tail: fold attempt, open field
                         Maximum saddle depth: competitors both within and beyond top-5.

    Returns integer array with values in {0,1,2,3}.
    """
    h_high  = h    >= theta_H
    t_high  = tail >= theta_tail
    states  = np.zeros(len(h), dtype=int)
    states[~h_high & ~t_high] = STATE_TRUE_COMMIT      # 0
    states[~h_high &  t_high] = STATE_FALSE_COMMIT     # 1
    states[ h_high & ~t_high] = STATE_NARROW_CONTEST   # 2
    states[ h_high &  t_high] = STATE_BROAD_CONTEST    # 3
    return states


def four_state_summary(states):
    """Fraction of tokens in each state."""
    n = len(states)
    return {STATE_NAMES[s]: float((states == s).sum()) / n for s in range(4)}


# ── Event matrix (D1: band changes only, no self-transitions) ─────────────────

def event_matrix(labels, n_bands):
    """
    Count matrix C[i,j] = number of exits from band i that landed in band j (i≠j).
    Diagonal is zero by construction (D1).
    Row-normalised P[i,j] = probability of landing in j given exiting i.
    Returns (C, P).
    """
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
    """Pool event counts from multiple intrinsic-sample runs (D3)."""
    C_pool = np.zeros((n_bands, n_bands), dtype=int)
    for C in matrices:
        C_pool += C
    row_sums = C_pool.sum(axis=1, keepdims=True)
    safe = np.where(row_sums > 0, row_sums, 1)
    P_pool = np.where(row_sums > 0, C_pool / safe, 0.0)
    return C_pool, P_pool


# ── Dwell-time distributions (kept separate from event matrix, D1) ────────────

def dwell_times(labels, n_bands):
    """
    Dwell lengths per band (consecutive token runs in each band).
    These are NOT in the event matrix — kept separate by design (D1).
    """
    dwells = {b: [] for b in range(n_bands)}
    if len(labels) == 0:
        return dwells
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
    """
    Test whether dwell times are heavier-tailed than exponential.

    D4: returns inconclusive if len(dwell_list) < MIN_DWELL_EVENTS.
    A clean exponential = disconfirmation of heteroclinic masking.
    Underpowered ≠ consistent with heavy tail.

    Method: mean excess function (MEF). Constant MEF = exponential.
    Increasing MEF = heavy tail. Decreasing = lighter than exponential.
    """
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


# ── Agenda: divergence from intrinsic branching ratios (D5, D6) ───────────────

def _jsd(p, q):
    """Jensen-Shannon divergence between two distributions. Bounded [0, log(2)]."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    p = p / (p.sum() + 1e-12); q = q / (q.sum() + 1e-12)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / (b[mask] + 1e-12))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def agenda(obs_events, int_events, n_bands):
    """
    Agenda signal: how does exit-selection in the observed (low-T) run deviate
    from the intrinsic (high-T) branching ratios?

    Both event matrices must use the SAME band partition (D2).
    obs_events, int_events: count matrices from event_matrix().

    Returns (D6):
      jsd        : scalar aggregate JSD [0, log(2)] weighted by exit frequency
      delta      : signed per-edge matrix (P_obs - P_intrinsic)
                   positive = preferred exit (enhanced above intrinsic)
                   negative = masked exit (suppressed below intrinsic)
      P_obs      : row-normalised observed exit matrix
      P_int      : row-normalised intrinsic exit matrix
    """
    obs_sums = obs_events.sum(axis=1, keepdims=True)
    int_sums = int_events.sum(axis=1, keepdims=True)
    safe_obs = np.where(obs_sums > 0, obs_sums, 1)
    safe_int = np.where(int_sums > 0, int_sums, 1)
    P_obs = np.where(obs_sums > 0, obs_events / safe_obs, 0.0)
    P_int = np.where(int_sums > 0, int_events / safe_int, 0.0)

    # per-band JSD, weighted by observed exit frequency
    total_exits = obs_sums.sum()
    jsd_total = 0.0
    if total_exits > 0:
        for i in range(n_bands):
            w = float(obs_sums[i, 0]) / float(total_exits)
            if w > 0 and (P_obs[i].sum() > 0 or P_int[i].sum() > 0):
                jsd_total += w * _jsd(P_obs[i], P_int[i])

    delta = P_obs - P_int   # signed per-edge (D6)

    return dict(jsd=jsd_total, delta=delta, P_obs=P_obs, P_int=P_int)


# ── Recurrence quantification (periodicity replacement) ───────────────────────

def recurrence_matrix(h, epsilon=None):
    """
    Binary recurrence matrix R[i,j] = 1 if |H[i] - H[j]| < epsilon.
    epsilon defaults to 10th percentile of positive pairwise distances (adaptive).
    """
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
    """
    Recurrence quantification: laminarity (dwell), DET (retry loops), trapping time.
    """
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

    return dict(
        RR=RR,
        laminarity=lam_pts / total if total > 0 else 0.0,
        DET=det_pts / total if total > 0 else 0.0,
        mean_diag=float(np.mean(diag_runs)) if diag_runs else 0.0,
        trapping=float(np.mean(vert_runs)) if vert_runs else 0.0,
    )


# ── Carrier from H autocorrelation (proven robust, replaces Schuster on spikes) ─

def carrier_autocorr(h, max_lag=120, smooth_sigma=4.0):
    """
    Carrier period from autocorrelation of the smoothed H signal.
    This is the H_s loop-count method from exp 01-12, the proven instrument.
    """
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


# ── Gate events (fold landings, not elevation spikes) ─────────────────────────

def gate_events(h, margin, labels, tail=None, theta_tail=TAIL_THRESHOLD):
    """
    Commitment events: fold landings where BOTH H and tail collapse simultaneously.

    Requires: labels[t] == 0 (entering low H band) AND tail[t] < theta_tail.
    Without tail signal: H-drop only (backward-compatible).

    Without the tail condition, a false commit (H low but tail still live)
    would be counted as a gate — it isn't. The tail requirement filters these.

    two_stroke: detected using fold_depth peak (H + tail*log(V)), not H alone.
    state_before: band label of the preceding token (records whether the fold
                  attempt was narrow or broad contest).
    pre_fold_depth: maximum fold_depth in the 3-token window before commitment
                    — the depth of the saddle that was overcome.
    """
    n = len(h)
    has_tail = tail is not None
    fold_d = h + (tail * LOG_VOCAB if has_tail else np.zeros(n))
    events = []

    for t in range(3, n - 3):
        if labels[t] != 0 or labels[t - 1] == 0:
            continue
        if has_tail and tail[t] >= theta_tail:
            continue    # tail hasn't collapsed → false commit, skip

        pre_h   = float(h[max(0, t-3):t].mean())
        post_h  = float(h[t:min(n, t+3)].mean())
        delta_h = pre_h - post_h
        if delta_h < 0.05:
            continue

        # two_stroke via fold_depth: approach peak followed by collapse
        pre_fd = fold_d[max(0, t-3):t]
        two_stroke = (len(pre_fd) >= 2 and
                      float(pre_fd[-1]) > float(pre_fd[-2]) and
                      float(pre_fd.max()) > fold_d[t])

        dwell_before = 0
        for s in range(t - 1, -1, -1):
            if labels[s] == 0:
                break
            dwell_before += 1

        events.append(dict(
            t=t,
            pre_h=pre_h, post_h=post_h, delta_h=delta_h,
            pre_fold_depth=float(pre_fd.max()) if len(pre_fd) > 0 else 0.0,
            margin_at_t=float(margin[t]),
            tail_at_t=float(tail[t]) if has_tail else None,
            two_stroke=two_stroke,
            dwell_before=dwell_before,
            state_before=int(labels[t - 1]),
        ))
    return events


# ── Top-k identity cycling (saddle retry signature) ───────────────────────────

def cycling_index(top_ids, labels, contested_bands):
    """
    Within contested-band dwells, measure top-1 token identity oscillation.
    Cycling = the model proposes, retracts, re-proposes the same continuations.
    Returns list of per-dwell dicts.
    """
    if top_ids is None:
        return []
    n = len(labels)
    results = []
    in_dwell, dwell_start = False, 0
    for t in range(n):
        if labels[t] in contested_bands and not in_dwell:
            in_dwell, dwell_start = True, t
        elif labels[t] not in contested_bands and in_dwell:
            in_dwell = False
            ids = top_ids[dwell_start:t]
            if len(ids) < 2:
                continue
            seen, changes, cycles = set(), 0, 0
            for i, tid in enumerate(ids):
                if i == 0:
                    seen.add(tid); continue
                if tid != ids[i - 1]:
                    changes += 1
                    if tid in seen:
                        cycles += 1
                seen.add(tid)
            results.append(dict(t_start=dwell_start, length=t - dwell_start,
                                n_changes=changes, n_cycles=cycles,
                                cycling=cycles / changes if changes > 0 else 0.0))
    return results


# ── Phase-shuffled surrogate null ─────────────────────────────────────────────

def phase_surrogate(h, stat_fn, n_surrogates=200, rng_seed=42):
    """
    Phase-randomized surrogate null. Preserves power spectrum, randomizes phase.
    Returns (observed, null_median, null_95th, p_above).
    """
    observed = stat_fn(h)
    rng = np.random.default_rng(rng_seed)
    h_f = np.fft.rfft(h)
    amplitudes = np.abs(h_f)
    null_vals = []
    for _ in range(n_surrogates):
        phases = rng.uniform(0, 2 * np.pi, len(h_f))
        h_surr = np.fft.irfft(amplitudes * np.exp(1j * phases), n=len(h))
        try:
            null_vals.append(float(stat_fn(h_surr)))
        except Exception:
            pass
    null_arr = np.array(null_vals)
    return dict(
        observed=float(observed),
        null_median=float(np.median(null_arr)) if len(null_arr) else float("nan"),
        null_95th=float(np.percentile(null_arr, 95)) if len(null_arr) else float("nan"),
        p_above=float((null_arr < observed).mean()) if len(null_arr) else float("nan"),
    )


# ── Single-run analysis ───────────────────────────────────────────────────────

def analyse_run(logprobs_seq, top_tokens=None,
                frozen_edges=None, n_surrogates=200, rqa_max_n=400):
    """
    Full analysis of one response.

    If frozen_edges is provided (D2: from an intrinsic run), uses those bands.
    Otherwise derives bands from this run's H distribution.

    Returns nested dict. Key outputs:
      signals     : h, margin, rank_decay arrays
      bands       : BandPartition
      event_counts: raw count matrix C (D1: band changes only)
      event_probs : row-normalised P
      dwells      : {band_idx: {'lengths': [...], 'tail': {...}}}
      carrier     : T_carrier, loops_100
      rqa         : laminarity, DET, mean_diag, trapping
      gates       : commitment events
      cycling     : per-dwell saddle-retry stats
      surrogates  : nulls for laminarity and mean contested dwell
      meta        : summary scalars
    """
    sig = raw_signals(logprobs_seq, top_tokens)
    h, margin, tail = sig["h"], sig["margin"], sig["tail"]
    fold_depth = sig["fold_depth"]
    n = len(h)

    bp = partition(h, edges=frozen_edges)

    # Four-state classifier: uses band edge as theta_H
    theta_H = float(bp.edges[0]) if len(bp.edges) > 0 else float(h.mean())
    states = four_states(h, tail, theta_H)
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

    # Gate events with tail signal (filters false commits)
    gates = gate_events(h, margin, bp.labels, tail=tail)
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

    broad_gates   = [g for g in gates if g["state_before"] == 1]  # from band 1+
    narrow_gates  = [g for g in gates
                     if states[max(0, g["t"]-1)] == STATE_NARROW_CONTEST]
    broad_attempt = [g for g in gates
                     if states[max(0, g["t"]-1)] == STATE_BROAD_CONTEST]

    return dict(
        signals=sig, bands=bp,
        states=states, state_fracs=state_fracs,
        event_counts=C, event_probs=P,
        dwells=dwell_out,
        carrier=car, rqa=rqa,
        gates=gates, cycling=cyc,
        surrogates=surrogates,
        meta=dict(
            n_tokens=n, n_bands=bp.n_bands, band_method=bp.method,
            band_names=bp.names, band_centers=bp.centers.tolist(),
            band_edges=bp.edges.tolist(),
            n_exits=int(C.sum()),
            n_gate_events=len(gates),
            n_broad_contest_gates=len(broad_attempt),
            n_narrow_contest_gates=len(narrow_gates),
            two_stroke_frac=(sum(g["two_stroke"] for g in gates) / len(gates)
                             if gates else float("nan")),
            mean_pre_fold_depth=(float(np.mean([g["pre_fold_depth"] for g in gates]))
                                 if gates else float("nan")),
            n_contested_dwells=len(contested_dwells),
        ),
    )


# ── Intrinsic reference (D3: pool N stochastic high-T samples) ────────────────

def intrinsic_reference(logprobs_list, top_tokens_list=None):
    """
    Build the intrinsic (high-T) reference from N stochastic samples.

    D3: each sample is an independent draw; pool counts across all runs.
    Returns:
      frozen_edges   : use these for all observed runs (D2)
      pooled_C       : pooled event count matrix
      pooled_P       : row-normalised pooled matrix
      per_run        : list of per-run analysis results
    """
    if top_tokens_list is None:
        top_tokens_list = [None] * len(logprobs_list)

    # derive bands from pooled H of all intrinsic runs
    all_h = np.concatenate([
        raw_signals(lps)["h"] for lps in logprobs_list
    ])
    frozen_edges, _ = find_band_edges(all_h)   # unpack (edges, method)
    n_bands = len(frozen_edges) + 1

    per_run = [
        analyse_run(lps, tt, frozen_edges=frozen_edges, n_surrogates=0)
        for lps, tt in zip(logprobs_list, top_tokens_list)
    ]

    pooled_C, pooled_P = pool_event_matrices(
        [r["event_counts"] for r in per_run], n_bands
    )

    return dict(frozen_edges=frozen_edges, pooled_C=pooled_C, pooled_P=pooled_P,
                per_run=per_run, n_bands=n_bands)


# ── Compact flat summary (for jsonl logging) ───────────────────────────────────

def flatten(result, intrinsic=None):
    """
    Flat dict of load-bearing scalars. If intrinsic provided, includes agenda.
    """
    meta = result["meta"]
    car  = result["carrier"]
    rqa  = result["rqa"]
    bp   = result["bands"]
    C, P = result["event_counts"], result["event_probs"]
    dw   = result["dwells"]
    surr = result["surrogates"]
    gates = result["gates"]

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
        # four-state fractions (the primary characterisation)
        frac_true_commit   =sf.get("true_commit",    float("nan")),
        frac_false_commit  =sf.get("false_commit",   float("nan")),
        frac_narrow_contest=sf.get("narrow_contest", float("nan")),
        frac_broad_contest =sf.get("broad_contest",  float("nan")),
        # tail signal summary
        mean_tail=float(result["signals"]["tail"].mean()),
        max_tail =float(result["signals"]["tail"].max()),
        mean_fold_depth=float(result["signals"]["fold_depth"].mean()),
        max_fold_depth =float(result["signals"]["fold_depth"].max()),
        # carrier
        T_carrier=car["T_carrier"], loops_100=car["loops_100"],
        # recurrence
        laminarity=rqa["laminarity"], DET=rqa["DET"],
        mean_diag=rqa["mean_diag"], trapping=rqa["trapping"],
        # dwell tails
        low_dwell_mean=low_tail.get("mean"),
        low_dwell_mef=low_tail.get("mef_slope"),
        low_is_heavy=low_tail.get("is_heavy"),
        low_inconclusive=low_tail.get("inconclusive", True),
        cont_dwell_mean=cont_tail.get("mean"),
        cont_dwell_mef=cont_tail.get("mef_slope"),
        cont_is_heavy=cont_tail.get("is_heavy"),
        cont_inconclusive=cont_tail.get("inconclusive", True),
        cont_p99=cont_tail.get("p99"),
        # event matrix
        offdiag_mass=offdiag,
        # gate events (with tail-filtered false-commit rejection)
        n_gates=meta["n_gate_events"],
        n_broad_gates =meta.get("n_broad_contest_gates",  0),
        n_narrow_gates=meta.get("n_narrow_contest_gates", 0),
        two_stroke_frac=meta["two_stroke_frac"],
        mean_pre_fold_depth=meta.get("mean_pre_fold_depth", float("nan")),
        # surrogates
        lam_p_above=surr.get("laminarity", {}).get("p_above"),
        mcd_p_above=surr.get("mean_contested_dwell", {}).get("p_above"),
    )

    if intrinsic is not None:
        agt = agenda(result["event_counts"], intrinsic["pooled_C"], n_b)
        out["agenda_jsd"]   = agt["jsd"]
        out["agenda_delta"] = agt["delta"].tolist()   # signed per-edge (D6)

    return out
