"""
Exp 30 — core analysis library.
All functions are CPU-only and model-free; import and test anywhere.
"""

import numpy as np


# ── H computation ─────────────────────────────────────────────────────────────

def compute_H(top5_logprobs):
    """Shannon entropy (bits) from top-5 log-probs."""
    probs = np.exp(np.array(top5_logprobs, dtype=np.float64))
    probs = probs / probs.sum()
    return float(-np.sum(probs * np.log2(probs + 1e-12)))


def compute_H_trace(logprobs_seq):
    """H_raw for every token. logprobs_seq: list of list-of-5 log-probs."""
    return np.array([compute_H(lp) for lp in logprobs_seq])


# ── Otsu threshold ────────────────────────────────────────────────────────────

def otsu_threshold(h_trace, n_bins=256):
    """Otsu's method: returns scalar threshold on H values."""
    h_min, h_max = h_trace.min(), h_trace.max()
    if h_max <= h_min:
        return float(h_min)
    bins = np.linspace(h_min, h_max, n_bins + 1)
    hist, _ = np.histogram(h_trace, bins=bins)
    hist = hist.astype(np.float64) / hist.sum()
    centers = 0.5 * (bins[:-1] + bins[1:])
    cumw = np.cumsum(hist)
    cumm = np.cumsum(hist * centers)
    total_mean = cumm[-1]
    best_theta, best_sigma = centers[0], 0.0
    for i in range(1, len(hist)):
        w0, w1 = cumw[i], 1.0 - cumw[i]
        if w0 < 1e-12 or w1 < 1e-12:
            continue
        mu0 = cumm[i] / w0
        mu1 = (total_mean - cumm[i]) / w1
        sigma = w0 * w1 * (mu0 - mu1) ** 2
        if sigma > best_sigma:
            best_sigma, best_theta = sigma, centers[i]
    return float(best_theta)


# ── Gate spike train ──────────────────────────────────────────────────────────

def gate_spike_train(h_trace, theta=None):
    """
    Returns (spike_train, theta).
    spike_train[t] = 1 where H > theta, else 0.
    """
    if theta is None:
        theta = otsu_threshold(h_trace)
    return (h_trace > theta).astype(np.int32), float(theta)


def gate_frac(spike_train):
    return float(spike_train.sum()) / len(spike_train)


# ── Burst computation ─────────────────────────────────────────────────────────

def compute_burst_sizes(spike_train, W_BURST=10):
    """
    Cluster contiguous gate spikes separated by ≤ W_BURST tokens into bursts.
    Returns (burst_sizes, burst_centers) — both lists of ints.
    """
    positions = np.where(spike_train > 0)[0]
    if len(positions) == 0:
        return [], []
    bursts, centers = [], []
    current = [int(positions[0])]
    for pos in positions[1:]:
        if int(pos) - current[-1] <= W_BURST:
            current.append(int(pos))
        else:
            bursts.append(len(current))
            centers.append(int(np.mean(current)))
            current = [int(pos)]
    bursts.append(len(current))
    centers.append(int(np.mean(current)))
    return bursts, centers


def mean_burst_size(spike_train, W_BURST=10):
    sizes, _ = compute_burst_sizes(spike_train, W_BURST)
    return float(np.mean(sizes)) if sizes else 0.0


# ── Schuster periodogram ──────────────────────────────────────────────────────

def schuster_periodogram(spike_train, f_min=0.005, f_max=0.08, n_freqs=500):
    """
    Schuster periodogram of the gate spike train.
    Returns a dict with: freqs, power, f_dom, T_dom,
    S_carrier, S_sub, S_dc, ratio_sub.

    Band definitions:
      carrier : [0.015, 0.055]  cycles/token  (periods ~18–67t, core carrier band)
      sub     : [0.005, 0.015)  cycles/token  (period-doubling subharmonic band)
      dc      : [0.000, 0.010)  cycles/token  (fixed-point / DC collapse)
    """
    N = len(spike_train)
    t = np.arange(N, dtype=np.float64)
    freqs = np.linspace(f_min, f_max, n_freqs)
    n_spikes = spike_train.sum()

    spike_f = spike_train.astype(np.float64)
    cos_sum = np.array([np.sum(spike_f * np.cos(2 * np.pi * f * t)) for f in freqs])
    sin_sum = np.array([np.sum(spike_f * np.sin(2 * np.pi * f * t)) for f in freqs])
    power = cos_sum ** 2 + sin_sum ** 2
    if n_spikes > 0:
        power /= n_spikes

    carrier_mask = (freqs >= 0.015) & (freqs <= 0.055)
    sub_mask = (freqs >= 0.005) & (freqs < 0.015)
    dc_mask = freqs < 0.010

    S_carrier = float(power[carrier_mask].sum()) if carrier_mask.any() else 0.0
    S_sub = float(power[sub_mask].sum()) if sub_mask.any() else 0.0
    S_dc = float(power[dc_mask].sum()) if dc_mask.any() else 0.0

    if carrier_mask.any() and power[carrier_mask].max() > 0:
        f_dom = float(freqs[carrier_mask][power[carrier_mask].argmax()])
        T_dom = 1.0 / f_dom
    else:
        f_dom, T_dom = float("nan"), float("nan")

    return {
        "freqs": freqs,
        "power": power,
        "f_dom": f_dom,
        "T_dom": T_dom,
        "S_carrier": S_carrier,
        "S_sub": S_sub,
        "S_dc": S_dc,
        "ratio_sub": S_sub / S_carrier if S_carrier > 0 else float("nan"),
    }


# ── Self-similarity profile ───────────────────────────────────────────────────

def self_similarity_profile(h_trace, burst_centers, window=40, min_events=10):
    """
    Mean H(τ) profile centred on burst events.
    τ ∈ [-window, +window].
    Returns (tau, mean_profile) or (tau, None) if too few events.
    """
    tau = np.arange(-window, window + 1)
    N = len(h_trace)
    profiles = []
    for pos in burst_centers:
        lo, hi = pos - window, pos + window + 1
        if lo < 0 or hi > N:
            continue
        profiles.append(h_trace[lo:hi])
    if len(profiles) < min_events:
        return tau, None
    return tau, np.mean(profiles, axis=0)


# ── Bifurcation search ────────────────────────────────────────────────────────

def find_bifurcation_points(alpha_values, mean_burst_sizes, baseline_alpha=1.0):
    """
    Locate α_1, α_2, α_3 where mean_burst_size ≥ 2x, 4x, 8x the baseline.
    Returns dict with alpha_1, alpha_2, alpha_3, delta (or None if not found).
    """
    alphas = np.array(alpha_values)
    mbs = np.array(mean_burst_sizes)

    baseline_idx = np.argmin(np.abs(alphas - baseline_alpha))
    mbs_0 = mbs[baseline_idx]
    if mbs_0 <= 0:
        return {"alpha_1": None, "alpha_2": None, "alpha_3": None, "delta": None}

    def first_crossing(multiplier):
        mask = (alphas > baseline_alpha) & (mbs >= multiplier * mbs_0)
        if mask.any():
            return float(alphas[mask][0])
        return None

    a1 = first_crossing(2)
    a2 = first_crossing(4)
    a3 = first_crossing(8)

    delta = None
    if a1 is not None and a2 is not None and a3 is not None:
        d1 = a2 - a1
        d2 = a3 - a2
        if d2 > 0:
            delta = d1 / d2

    return {"alpha_1": a1, "alpha_2": a2, "alpha_3": a3, "delta": delta,
            "mbs_0": float(mbs_0)}


# ── Run record helpers ────────────────────────────────────────────────────────

GATE_FRAC_MIN = 0.05   # hard reliability floor — do not lower without re-validating

def summarise_run(logprobs_seq, alpha, prompt_key, run_idx, W_BURST=10):
    """
    Full analysis of a single generation run.
    Returns a flat dict suitable for jsonl logging.

    T_dom and all spectral fields are None when gate_frac < GATE_FRAC_MIN.
    Downstream code must check T_dom_reliable before using T_dom.
    """
    h = compute_H_trace(logprobs_seq)
    spikes, theta = gate_spike_train(h)
    gf = gate_frac(spikes)
    burst_sizes, burst_centers = compute_burst_sizes(spikes, W_BURST)
    mbs = float(np.mean(burst_sizes)) if burst_sizes else 0.0
    n_bursts = len(burst_sizes)

    reliable = gf >= GATE_FRAC_MIN

    if reliable:
        spectral = schuster_periodogram(spikes)
        T_dom    = spectral["T_dom"]
        f_dom    = spectral["f_dom"]
        S_carrier = spectral["S_carrier"]
        S_sub    = spectral["S_sub"]
        S_dc     = spectral["S_dc"]
        ratio_sub = spectral["ratio_sub"]
    else:
        T_dom = f_dom = S_carrier = S_sub = S_dc = ratio_sub = None

    return {
        "alpha": float(alpha),
        "prompt_key": prompt_key,
        "run": run_idx,
        "n_tokens": len(h),
        "mean_H": float(h.mean()),
        "otsu_theta": theta,
        "gate_frac": gf,
        "T_dom_reliable": reliable,
        "n_bursts": n_bursts,
        "mean_burst_size": mbs,
        "burst_sizes": burst_sizes,
        "burst_centers": burst_centers,
        "T_dom": T_dom,
        "f_dom": f_dom,
        "S_carrier": S_carrier,
        "S_sub": S_sub,
        "S_dc": S_dc,
        "ratio_sub": ratio_sub,
    }
