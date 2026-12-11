"""
Exp 29 — Feigenbaum search: spectral analysis of existing corpora.

Exploratory. Each run appends findings to README.md.
Looks for: period-doubling signatures, subharmonic power, spectral route.

Data sources:
  A) exp 03 freq_vs_temp  — temperature sweep, GPT-4o + Flash, T=0.3–1.3
  B) exp 13 attractor_temp_sweep — counting groove, T=0.3–2.0, 10 runs/cell
  C) exp 28 percolation   — hoax vs irrational thinking tokens

Key measurement: gate-clustering FFT on UNSMOOTHED Otsu spike train.
Do NOT use H_s. The carrier must come from the gate positions, not the kernel.
"""

import json, re
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from collections import defaultdict

# ── paths ─────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).parents[3]
EXP_DIR = Path(__file__).parent
EXP03   = ROOT / "classifier/experiments/01_carrier_freq/03_freq_vs_temp/responses.jsonl"
EXP13   = ROOT / "classifier/experiments/13_attractor_temp_sweep/raw"
EXP28   = ROOT / "classifier/experiments/28_percolation_thinking/raw"

# ── signal helpers ────────────────────────────────────────────────────────────
def H_raw_from_toplps(top_lps_flat):
    """top_lps_flat: list of 5-element lists (or flat list of 5 floats per token)"""
    H = []
    for row in top_lps_flat:
        lps = np.array(row, dtype=float)
        lps -= lps.max()
        ps = np.exp(lps); ps /= ps.sum()
        H.append(float(-(ps * np.log(ps + 1e-12)).sum()))
    return np.array(H)

def otsu_threshold(H):
    counts, bins = np.histogram(H, bins=100)
    centers = (bins[:-1] + bins[1:]) / 2
    total = counts.sum()
    best_var, theta = 0.0, centers[0]
    w0 = 0
    for i in range(len(counts)):
        w0 += counts[i]; w1 = total - w0
        if w0 == 0 or w1 == 0: continue
        mu0 = np.sum(counts[:i+1] * centers[:i+1]) / w0
        mu1 = np.sum(counts[i+1:] * centers[i+1:]) / w1
        var = w0 * w1 * (mu0 - mu1) ** 2
        if var > best_var: best_var, theta = var, centers[i]
    return theta

def spectral_profile(H_raw, min_tokens=80):
    """Returns dict of spectral features from unsmoothed gate spike train."""
    n = len(H_raw)
    if n < min_tokens:
        return None
    theta = otsu_threshold(H_raw)
    gate = (H_raw > theta).astype(float)
    gate_frac = gate.mean()

    # FFT of unsmoothed spike train
    g = gate - gate.mean()
    freqs = np.fft.rfftfreq(n)
    psd   = np.abs(np.fft.rfft(g)) ** 2

    # band definitions (cycles/token)
    def band_power(lo, hi):
        mask = (freqs >= lo) & (freqs <= hi)
        return float(psd[mask].sum()) if mask.any() else 0.0

    def band_peak(lo, hi):
        mask = (freqs >= lo) & (freqs <= hi)
        if not mask.any(): return 0.0, 0.0
        idx = np.argmax(psd[mask])
        return float(freqs[mask][idx]), float(psd[mask][idx])

    S_dc       = band_power(0.000, 0.010)   # DC / very slow
    S_sub2     = band_power(0.010, 0.020)   # ~50–100t: subharmonic of carrier
    S_carrier  = band_power(0.020, 0.050)   # ~20–50t: carrier band
    S_harm     = band_power(0.050, 0.100)   # harmonic of carrier
    S_total    = float(psd.sum()) + 1e-12

    f_dom, _   = band_peak(0.010, 0.080)    # dominant in broad band
    T_dom      = 1.0 / f_dom if f_dom > 0 else 0.0

    # H_s loop count (for comparison with prior experiments)
    H_s = gaussian_filter1d(H_raw, sigma=4)
    from scipy.signal import find_peaks
    peaks = find_peaks(H_s, prominence=0.05)[0]
    loops100 = float(len(peaks) / n * 100)

    return dict(
        n          = n,
        theta      = round(float(theta), 3),
        gate_frac  = round(gate_frac, 3),
        T_dom      = round(T_dom, 1),
        f_dom      = round(f_dom, 4),
        S_dc       = round(S_dc / S_total, 4),
        S_sub2     = round(S_sub2 / S_total, 4),
        S_carrier  = round(S_carrier / S_total, 4),
        S_harm     = round(S_harm / S_total, 4),
        ratio_sub  = round(S_sub2 / (S_carrier + 1e-9), 3),   # key: rises on period doubling
        ratio_dc   = round(S_dc   / (S_carrier + 1e-9), 3),   # rises on DC collapse
        loops100   = round(loops100, 2),
    )

# ── corpus A: exp 03 freq_vs_temp ─────────────────────────────────────────────
def analyze_exp03():
    print("\n" + "="*60)
    print("CORPUS A — exp 03 freq_vs_temp (T=0.3–1.3)")
    print("="*60)

    with open(EXP03) as f:
        records = [json.loads(l) for l in f if l.strip()]

    # group by (model, temperature)
    groups = defaultdict(list)
    for r in records:
        tl = r.get('top_logprobs', [])
        if not tl or r.get('n_tokens', 0) < 80:
            continue
        # top_logprobs is flat list of 5-element lists
        H = H_raw_from_toplps(tl)
        sp = spectral_profile(H)
        if sp:
            key = (r['model'], float(r['temperature']))
            groups[key].append(sp)

    print(f"\n{'model':<12} {'T':>5}  {'n':>4}  {'T_dom':>6}  {'loops':>6}  "
          f"{'S_car':>7}  {'S_sub2':>7}  {'ratio_sub':>10}  {'ratio_dc':>9}  {'gate%':>6}")
    print("-" * 80)

    for (model, T) in sorted(groups.keys()):
        sps = groups[(model, T)]
        def m(k): return round(np.median([s[k] for s in sps]), 3)
        print(f"{model:<12} {T:>5.1f}  {len(sps):>4}  {m('T_dom'):>6.1f}  "
              f"{m('loops100'):>6.2f}  {m('S_carrier'):>7.4f}  {m('S_sub2'):>7.4f}  "
              f"{m('ratio_sub'):>10.3f}  {m('ratio_dc'):>9.3f}  {m('gate_frac'):>6.3f}")

    return groups

# ── corpus B: exp 13 counting groove ─────────────────────────────────────────
def analyze_exp13():
    print("\n" + "="*60)
    print("CORPUS B — exp 13 counting groove (T=0.3–2.0)")
    print("="*60)

    groups = defaultdict(list)
    for fpath in sorted(EXP13.glob("*.json")):
        stem = fpath.stem  # e.g. gpt4o_T1.5_run03 or flash_T0.7_run02
        m = re.match(r'(gpt4o|flash)_T([\d.]+)_run(\d+)', stem)
        if not m: continue
        model_tag, T_str, run = m.group(1), m.group(2), m.group(3)
        T = float(T_str)

        d = json.loads(fpath.read_text())
        tl = d.get('top_lps', [])
        if not tl or len(tl) < 80: continue
        H = H_raw_from_toplps(tl)
        sp = spectral_profile(H)
        if sp:
            groups[(model_tag, T)].append(sp)

    print(f"\n{'model':<8} {'T':>5}  {'n':>4}  {'T_dom':>6}  {'loops':>6}  "
          f"{'S_car':>7}  {'S_sub2':>7}  {'ratio_sub':>10}  {'ratio_dc':>9}  {'gate%':>6}")
    print("-" * 80)

    for (model, T) in sorted(groups.keys(), key=lambda x: (x[0], x[1])):
        sps = groups[(model, T)]
        def m(k): return round(np.median([s[k] for s in sps]), 3)
        print(f"{model:<8} {T:>5.1f}  {len(sps):>4}  {m('T_dom'):>6.1f}  "
              f"{m('loops100'):>6.2f}  {m('S_carrier'):>7.4f}  {m('S_sub2'):>7.4f}  "
              f"{m('ratio_sub'):>10.3f}  {m('ratio_dc'):>9.3f}  {m('gate_frac'):>6.3f}")

    return groups

# ── corpus C: exp 28 hoax vs irrational thinking tokens ──────────────────────
def analyze_exp28():
    print("\n" + "="*60)
    print("CORPUS C — exp 28 hoax vs irrational thinking tokens")
    print("="*60)

    THINK_END = {"</think>", "<|/think|>"}
    groups = defaultdict(list)

    for fpath in sorted(EXP28.glob("*.json")):
        d = json.loads(fpath.read_text())
        key = d['prompt_key']
        toks = d['tokens_lp']
        # find boundary
        boundary = None
        for i, t in enumerate(toks):
            if any(m in t.get('token','') for m in THINK_END):
                boundary = i + 1; break
        think_toks = toks[:boundary] if boundary else toks
        if len(think_toks) < 100: continue

        H = H_raw_from_toplps([
            [x['logprob'] for x in t['top_logprobs']]
            for t in think_toks if t.get('top_logprobs')
        ])
        sp = spectral_profile(H)
        if sp:
            groups[key].append(sp)

    print(f"\n{'prompt':<14}  {'n_runs':>6}  {'T_dom':>6}  {'loops':>6}  "
          f"{'S_car':>7}  {'S_sub2':>7}  {'ratio_sub':>10}  {'mean_H_proxy':>13}")
    print("-" * 75)

    for key in ['irrational', 'n78', 'ivt', 'hoax', 'cilantro']:
        sps = groups.get(key, [])
        if not sps: continue
        def m(k): return round(np.median([s[k] for s in sps]), 3)
        print(f"{key:<14}  {len(sps):>6}  {m('T_dom'):>6.1f}  {m('loops100'):>6.2f}  "
              f"{m('S_carrier'):>7.4f}  {m('S_sub2'):>7.4f}  {m('ratio_sub'):>10.3f}  "
              f"{'gate_frac':>13}: {m('gate_frac')}")

    return groups

# ── README append ─────────────────────────────────────────────────────────────
def log_to_readme(text):
    readme = EXP_DIR / "README.md"
    content = readme.read_text()
    # append before the Pivot section
    marker = "\n## Pivot"
    if marker in content:
        content = content.replace(marker, "\n" + text + marker)
    else:
        content += "\n" + text
    readme.write_text(content)

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    g03 = analyze_exp03()
    g13 = analyze_exp13()
    g28 = analyze_exp28()
    print("\nDone. Results above. Appending peek to README...")
