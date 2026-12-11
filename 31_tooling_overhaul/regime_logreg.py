#!/usr/bin/env python3
"""
regime_logreg.py — Baseline logistic regression on lib31 scalar features.

Input:  features_by_uid.jsonl  (from regime_survey.py)
Labels: reasoning / filler / bullshit

Reports: 5-fold stratified CV accuracy, confusion matrix, coefficients.
This is the scalar baseline the spectral features must beat.
"""
import json
import numpy as np
from pathlib import Path
from collections import Counter

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, balanced_accuracy_score)
from sklearn.pipeline import Pipeline

FEAT_FILE = Path(__file__).parent / "features_by_uid.jsonl"

LABELS = ["reasoning", "filler", "bullshit"]

# Feature sets to compare
FEATURE_SETS = {
    "minimal (mean_fd + n_bands)": [
        "mean_fd", "n_bands_bin",
    ],
    "temporal (fd profile)": [
        "fd_q1", "fd_q2", "fd_q3", "fd_q4", "fd_gradient", "n_bands_bin",
    ],
    "full scalar": [
        "mean_fd", "max_fd", "contested",
        "fd_q1", "fd_q2", "fd_q3", "fd_q4", "fd_gradient",
        "n_bands_bin", "gate_density", "type_w_frac",
    ],
}

# ── Load ───────────────────────────────────────────────────────────────────────

records = []
with open(FEAT_FILE) as f:
    for line in f:
        r = json.loads(line)
        if r.get("regime") not in LABELS:
            continue
        # Derived / cleaned fields
        r["n_bands_bin"]  = 0 if r.get("n_bands", 0) < 2 else 1
        r["fd_gradient"]  = r.get("fd_gradient") or 1.0   # NaN → 1 (neutral)
        r["type_w_frac"]  = r.get("type_w_frac") or 0.0   # None → 0
        r["gate_density"] = r.get("gate_density") or 0.0
        records.append(r)

y = np.array([LABELS.index(r["regime"]) for r in records])
print(f"Loaded {len(records)} records  {dict(Counter(r['regime'] for r in records))}")
print()

# ── Evaluate each feature set ──────────────────────────────────────────────────

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, feats in FEATURE_SETS.items():
    X = np.array([[r[f] for f in feats] for r in records])

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000, C=1.0)),
    ])

    y_pred = cross_val_predict(pipe, X, y, cv=cv)
    acc    = accuracy_score(y, y_pred)
    bacc   = balanced_accuracy_score(y, y_pred)

    print(f"── {name} ({'×'.join(str(len(feats))+' feat' for _ in [0])})")
    print(f"   accuracy={acc:.3f}  balanced_acc={bacc:.3f}")
    cm = confusion_matrix(y, y_pred, labels=list(range(len(LABELS))))
    print(f"   confusion (rows=true, cols=pred):  {LABELS}")
    for i, row in enumerate(cm):
        print(f"     {LABELS[i]:>10}: {row.tolist()}")
    print()

# ── Full model: coefficients ───────────────────────────────────────────────────

feats = FEATURE_SETS["full scalar"]
X = np.array([[r[f] for f in feats] for r in records])
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(max_iter=1000, C=1.0, )),
])
pipe.fit(X, y)
clf = pipe.named_steps["clf"]
y_pred_full = cross_val_predict(pipe, X, y, cv=cv)

print("── Full model coefficients (one-vs-rest direction per class):")
print(f"  {'feature':>14}  " + "  ".join(f"{l:>10}" for l in LABELS))
print("  " + "─"*52)
for i, feat in enumerate(feats):
    vals = [clf.coef_[c][i] for c in range(len(LABELS))]
    print(f"  {feat:>14}  " + "  ".join(f"{v:>10.3f}" for v in vals))

# ── Error analysis: where does it fail? ───────────────────────────────────────
print()
print("── Misclassified examples (sample, full feature set):")
wrong = [(i, LABELS[y[i]], LABELS[y_pred_full[i]], records[i]["prompt"])
         for i in range(len(y)) if y[i] != y_pred_full[i]]
# sample worst confusions
from collections import Counter
conf_pairs = Counter((LABELS[y[i]], LABELS[y_pred_full[i]]) for i in range(len(y)) if y[i] != y_pred_full[i])
print(f"  Confusion pairs: {dict(conf_pairs.most_common(6))}")
print()
# show a few
for true, pred, prompt in [(LABELS[y[i]], LABELS[y_pred_full[i]], records[i]["prompt"])
                            for i in range(len(y)) if y[i] != y_pred_full[i]][:8]:
    print(f"  true={true:>10}  pred={pred:>10}  '{prompt}'")
