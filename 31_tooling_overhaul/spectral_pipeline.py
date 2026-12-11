#!/usr/bin/env python3
"""
spectral_pipeline.py — Spectral features on H[t] logprob traces.
Sub-experiment of Exp 31 (tooling overhaul).

Input:  responses_consolidated.jsonl  (raw logprob traces, gpt-4o corpus)
        features_by_uid.jsonl          (11 scalar features + regime labels)

Output: spectral_features_by_uid.jsonl  (19 features + labels)
        Classification comparison: scalar vs spectral vs combined.

Pre-registered predictions (2026-06-07, before any run):

  PS1. Combined (scalar+spectral, 19-d) accuracy > 82.2% (scalar baseline).

  PS2. Filler class accuracy improves ≥5 pp (from ~77% → ≥82%); this is the
       main driver of PS1. Filler prompts about committed topics (physics, maths)
       should show spectrally narrowband Q1 diverging from broadband Q3/Q4 — a
       texture the quartile means capture only coarsely.

  PS3. reasoning < bullshit on spectral_centroid (reasoning has a slower oscillation
       clock — longer committed runs push carrier power to lower frequencies).

  PS4. reasoning < bullshit on spectral_bandwidth (reasoning: narrowband committed
       clock; bullshit: broadband noisy oscillations).

  PS5. spectral-only < 82.2% (spectral features are complementary to scalar, not
       a replacement; scalar features encode regime structure more directly).

  PS6. amp_envelope_trend: reasoning < 0 (Hilbert amplitude decays — high-commitment
       in Q1 with lower oscillation later), bullshit ≈ 0 (flat envelope, persistently
       noisy). This is the spectral analog of fd_gradient < 1 vs fd_gradient > 2.
       Filler: mixed sign (hard core Q1 → soft periphery Q3/Q4 = initially decaying
       then flat).

Null against all: spectral features add nothing over scalar (PS1 fails, combined ≤ 82.2%).
If null holds, the scalar features already capture all the regime structure accessible
from the H[t] trace; the quartile encoding is sufficient and spectral decomposition
adds only noise. That result would be the stronger theoretical statement.
"""
import sys, json
import numpy as np
from pathlib import Path
from collections import defaultdict

from scipy import signal
from scipy.signal import hilbert

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lib31 import raw_signals

EXP_DIR   = Path(__file__).parent
DATA_FILE = EXP_DIR.parent.parent / "data" / "responses_consolidated.jsonl"
FEAT_FILE = EXP_DIR / "features_by_uid.jsonl"
OUT_FILE  = EXP_DIR / "spectral_features_by_uid.jsonl"

LABELS = ["reasoning", "filler", "bullshit"]

SCALAR_FEATS = [
    "mean_fd", "max_fd", "contested",
    "fd_q1", "fd_q2", "fd_q3", "fd_q4", "fd_gradient",
    "n_bands_bin", "gate_density", "type_w_frac",
]
SPECTRAL_FEATS = [
    "spectral_centroid",
    "spectral_bandwidth",
    "low_freq_power_frac",
    "mid_freq_power_frac",
    "high_freq_power_frac",
    "inst_freq_mean",
    "inst_freq_std",
    "amp_envelope_trend",
]


# ── Spectral feature extraction ────────────────────────────────────────────────

def spectral_features(lps):
    """8 spectral scalars from a top-logprob trace."""
    sig = raw_signals(lps)
    h   = np.array(sig["h"], dtype=float)
    n   = len(h)
    if n < 20:
        return None

    h_dt = h - np.mean(h)

    # STFT: window size adaptive, maximum 32 tokens
    nperseg  = min(32, n // 2)
    noverlap = nperseg * 3 // 4
    f_ax, _, Zxx = signal.stft(h_dt, nperseg=nperseg, noverlap=noverlap, window='hann')
    power = np.mean(np.abs(Zxx) ** 2, axis=1)
    total = np.sum(power) + 1e-12

    sc  = float(np.sum(f_ax * power) / total)
    sbw = float(np.sqrt(np.sum(power * (f_ax - sc) ** 2) / total))

    low_frac  = float(np.sum(power[f_ax < 0.05])                        / total)
    mid_frac  = float(np.sum(power[(f_ax >= 0.05) & (f_ax < 0.15)])     / total)
    high_frac = float(np.sum(power[f_ax >= 0.15])                       / total)

    # Hilbert on bandpassed H — instantaneous frequency + amplitude envelope
    try:
        nyq    = 0.5
        lo, hi = max(0.03, 4.0 / n), min(0.25, nyq - 0.01)
        if lo >= hi:
            raise ValueError("band too narrow for response length")
        b, a     = signal.butter(3, [lo, hi], btype='bandpass', fs=1.0)
        h_bp     = signal.filtfilt(b, a, h_dt)
        analytic = hilbert(h_bp)
        inst_ph  = np.unwrap(np.angle(analytic))
        inst_f   = np.clip(np.diff(inst_ph) / (2.0 * np.pi), 0.0, 0.5)
        ifm      = float(np.mean(inst_f))
        ifs      = float(np.std(inst_f))
        amp      = np.abs(analytic)
        t_norm   = np.linspace(0.0, 1.0, n)
        slope    = float(np.polyfit(t_norm, amp, 1)[0])
    except Exception:
        ifm, ifs, slope = sc, sbw, 0.0

    return dict(
        spectral_centroid    = round(sc,    5),
        spectral_bandwidth   = round(sbw,   5),
        low_freq_power_frac  = round(low_frac,  4),
        mid_freq_power_frac  = round(mid_frac,  4),
        high_freq_power_frac = round(high_frac, 4),
        inst_freq_mean       = round(ifm,   5),
        inst_freq_std        = round(ifs,   5),
        amp_envelope_trend   = round(slope, 5),
    )


# ── Load scalar features + labels ─────────────────────────────────────────────

scalar_by_uid = {}
with open(FEAT_FILE) as f:
    for line in f:
        r = json.loads(line)
        if r.get("regime") not in LABELS:
            continue
        r["n_bands_bin"]  = 0 if r.get("n_bands", 0) < 2 else 1
        r["fd_gradient"]  = r.get("fd_gradient") or 1.0
        r["type_w_frac"]  = r.get("type_w_frac") or 0.0
        r["gate_density"] = r.get("gate_density") or 0.0
        scalar_by_uid[r["uid"]] = r

print(f"Loaded {len(scalar_by_uid)} labelled scalar records")


# ── Compute spectral features ──────────────────────────────────────────────────

spectral_by_uid = {}
n_total = n_skip = 0

print(f"Scanning {DATA_FILE.name} ...", flush=True)
with open(DATA_FILE) as f:
    for line in f:
        entry = json.loads(line)
        if entry.get("model") != "gpt-4o":
            continue
        if entry.get("kind") != "corpus":
            continue
        uid = entry.get("uid")
        if uid not in scalar_by_uid:
            continue
        lps = entry.get("top_logprobs") or entry.get("top_lps") or []
        if not lps:
            continue
        n_total += 1
        sf = spectral_features(lps)
        if sf is None:
            n_skip += 1
            continue
        spectral_by_uid[uid] = sf

print(f"  Spectral computed: {len(spectral_by_uid)} / {n_total}  (skipped {n_skip})")


# ── Join ───────────────────────────────────────────────────────────────────────

records = []
for uid, scalar in scalar_by_uid.items():
    sf = spectral_by_uid.get(uid)
    if sf is None:
        continue
    rec = dict(uid=uid, regime=scalar["regime"], prompt=scalar.get("prompt", ""))
    for k in SCALAR_FEATS:
        rec[k] = scalar.get(k, 0.0)
    rec.update(sf)
    records.append(rec)

print(f"  Joined records: {len(records)}")
print()

with open(OUT_FILE, "w") as f:
    for rec in records:
        f.write(json.dumps(rec) + "\n")
print(f"Written → {OUT_FILE.name}")
print()


# ── Spectral means by regime (PS3/PS4/PS6 check) ──────────────────────────────

by_regime = defaultdict(list)
for rec in records:
    by_regime[rec["regime"]].append(rec)

print("Spectral feature means by regime:")
print(f"  {'feature':>22}  " + "  ".join(f"{r:>14}" for r in LABELS))
print("  " + "─" * 70)
for feat in SPECTRAL_FEATS:
    row = f"  {feat:>22}"
    for r in LABELS:
        vals = [rec[feat] for rec in by_regime[r] if rec.get(feat) is not None]
        row += f"  {np.mean(vals):>14.5f}" if vals else f"  {'—':>14}"
    print(row)
print()


# ── Classification comparison ──────────────────────────────────────────────────

y  = np.array([LABELS.index(r["regime"]) for r in records])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

FEATURE_SETS = {
    "scalar only  (11)":            SCALAR_FEATS,
    "spectral only (8)":            SPECTRAL_FEATS,
    "combined scalar+spectral (19)": SCALAR_FEATS + SPECTRAL_FEATS,
}

all_preds = {}

for name, feats in FEATURE_SETS.items():
    X = np.array([[r.get(f) or 0.0 for f in feats] for r in records])
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000, C=1.0)),
    ])
    y_pred = cross_val_predict(pipe, X, y, cv=cv)
    all_preds[name] = y_pred

    acc  = accuracy_score(y, y_pred)
    bacc = balanced_accuracy_score(y, y_pred)

    print(f"── {name}")
    print(f"   accuracy={acc:.3f}  balanced_acc={bacc:.3f}")
    cm = confusion_matrix(y, y_pred, labels=list(range(len(LABELS))))
    print(f"   confusion (rows=true, cols=pred): {LABELS}")
    for i, row in enumerate(cm):
        n_true = sum(row)
        print(f"     {LABELS[i]:>10}: {row.tolist()}  class_acc={row[i]/n_true:.1%}")
    print()


# ── Combined model: coefficients ──────────────────────────────────────────────

all_feats = SCALAR_FEATS + SPECTRAL_FEATS
X_all = np.array([[r.get(f) or 0.0 for f in all_feats] for r in records])
pipe_all = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(max_iter=1000, C=1.0)),
])
pipe_all.fit(X_all, y)
clf = pipe_all.named_steps["clf"]

print("── Combined model coefficients (one-vs-rest):")
print(f"  {'feature':>26}  " + "  ".join(f"{l:>10}" for l in LABELS))
print("  " + "─" * 56)
for i, feat in enumerate(all_feats):
    vals = [clf.coef_[c][i] for c in range(len(LABELS))]
    prefix = "* " if feat in SPECTRAL_FEATS else "  "
    print(f"{prefix}{feat:>26}  " + "  ".join(f"{v:>10.3f}" for v in vals))

print()
print("(* = spectral feature)")


# ── PS verdict summary ─────────────────────────────────────────────────────────

scalar_acc   = accuracy_score(y, all_preds["scalar only  (11)"])
spectral_acc = accuracy_score(y, all_preds["spectral only (8)"])
combined_acc = accuracy_score(y, all_preds["combined scalar+spectral (19)"])

BASELINE = 0.822
print()
print("── Pre-registered predictions:")
print(f"  PS1  combined > baseline ({BASELINE:.1%}):  "
      f"{'CONFIRMED' if combined_acc > BASELINE else 'FALSIFIED'}  "
      f"(combined={combined_acc:.3f})")
print(f"  PS5  spectral < baseline ({BASELINE:.1%}):  "
      f"{'CONFIRMED' if spectral_acc < BASELINE else 'FALSIFIED'}  "
      f"(spectral={spectral_acc:.3f})")

# PS2: filler accuracy (from confusion matrices)
for name, y_pred in all_preds.items():
    cm = confusion_matrix(y, y_pred, labels=list(range(len(LABELS))))
    filler_correct = cm[1, 1]
    filler_total   = sum(cm[1])
    filler_acc_val = filler_correct / filler_total
    if "scalar" in name and "spectral" not in name:
        filler_base = filler_acc_val
    if "combined" in name:
        filler_comb = filler_acc_val

print(f"  PS2  filler acc: scalar={filler_base:.1%}  combined={filler_comb:.1%}  "
      f"delta={filler_comb-filler_base:+.1%}  "
      f"({'CONFIRMED' if filler_comb - filler_base >= 0.05 else 'NOT CONFIRMED'})")

# PS3/PS4/PS6: regime means
def regime_mean(feat):
    return {r: np.mean([rec[feat] for rec in by_regime[r]]) for r in LABELS}

sc_means = regime_mean("spectral_centroid")
sb_means = regime_mean("spectral_bandwidth")
ae_means = regime_mean("amp_envelope_trend")

ps3 = sc_means["reasoning"] < sc_means["bullshit"]
ps4 = sb_means["reasoning"] < sb_means["bullshit"]
ps6_r = ae_means["reasoning"] < 0

print(f"  PS3  reasoning centroid < bullshit:  "
      f"{'CONFIRMED' if ps3 else 'FALSIFIED'}  "
      f"(reasoning={sc_means['reasoning']:.4f}  bullshit={sc_means['bullshit']:.4f})")
print(f"  PS4  reasoning bandwidth < bullshit: "
      f"{'CONFIRMED' if ps4 else 'FALSIFIED'}  "
      f"(reasoning={sb_means['reasoning']:.4f}  bullshit={sb_means['bullshit']:.4f})")
print(f"  PS6  reasoning amp_trend < 0:        "
      f"{'CONFIRMED' if ps6_r else 'FALSIFIED'}  "
      f"(reasoning={ae_means['reasoning']:.5f}  filler={ae_means['filler']:.5f}  "
      f"bullshit={ae_means['bullshit']:.5f})")
