#!/usr/bin/env python3
"""
regime_transfer.py — Step 2: apply gpt-4o-trained classifier to Flash features.

Train: features_by_uid.jsonl (730 gpt-4o corpus entries, noisy labels)
Test:  flash_features.jsonl (70 Flash entries, hand-labelled)

Pre-registered prediction (from README Step 1 results, before running):
  PT1. Flash bullshit is misclassified as reasoning by the gpt-4o classifier.
       Rationale: Flash bullshit fd_gradient=0.938 ≈ gpt-4o reasoning fd_gradient=1.33,
       and Flash bullshit contested=0.410, which is in the filler zone for gpt-4o.
       The classifier will read Flash bullshit as somewhere between reasoning and filler.
  PT2. Flash filler accuracy < Flash reasoning accuracy. Flash filler clusters with
       Flash reasoning on the key features (fd_gradient, contested), so filler is
       the harder class.
  PT3. Overall accuracy on Flash < 82.2% (in-distribution gpt-4o accuracy). The
       feature distributions shift enough to degrade performance.
"""
import sys, json
import numpy as np
from pathlib import Path
from collections import Counter

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

sys.path.insert(0, str(Path(__file__).parent.parent))

EXP_DIR   = Path(__file__).parent.parent
TRAIN_FILE = EXP_DIR / "features_by_uid.jsonl"
TEST_FILE  = Path(__file__).parent / "flash_features.jsonl"

LABELS = ["reasoning", "filler", "bullshit"]

FEATS = [
    "mean_fd", "max_fd", "contested",
    "fd_q1", "fd_q2", "fd_q3", "fd_q4", "fd_gradient",
    "n_bands_bin", "gate_density", "type_w_frac",
]

def load_records(path, model_filter=None):
    records = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("regime") not in LABELS:
                continue
            if model_filter and r.get("model") != model_filter:
                continue
            r["n_bands_bin"]  = 0 if r.get("n_bands", 0) < 2 else 1
            r["fd_gradient"]  = r.get("fd_gradient") or 1.0
            r["type_w_frac"]  = r.get("type_w_frac") or 0.0
            r["gate_density"] = r.get("gate_density") or 0.0
            records.append(r)
    return records

def to_Xy(records):
    X = np.array([[r.get(f) or 0.0 for f in FEATS] for r in records])
    y = np.array([LABELS.index(r["regime"]) for r in records])
    return X, y

# ── Train on full gpt-4o corpus ────────────────────────────────────────────────

train_recs = load_records(TRAIN_FILE)
X_train, y_train = to_Xy(train_recs)
print(f"Train: {len(train_recs)} gpt-4o records  {dict(Counter(r['regime'] for r in train_recs))}")

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(max_iter=1000, C=1.0)),
])
pipe.fit(X_train, y_train)

# In-distribution accuracy (sanity check — full fit, not CV)
y_pred_train = pipe.predict(X_train)
print(f"Train accuracy (full fit, not CV): {accuracy_score(y_train, y_pred_train):.3f}")
print()

# ── Test on Flash ──────────────────────────────────────────────────────────────

flash_recs = load_records(TEST_FILE, model_filter="gemini-2.5-flash")
X_flash, y_flash = to_Xy(flash_recs)
print(f"Test (Flash): {len(flash_recs)} records  {dict(Counter(r['regime'] for r in flash_recs))}")

y_pred_flash = pipe.predict(X_flash)
acc = accuracy_score(y_flash, y_pred_flash)
print(f"Flash accuracy: {acc:.3f}")
print()

cm = confusion_matrix(y_flash, y_pred_flash, labels=list(range(len(LABELS))))
print(f"Confusion matrix (rows=true, cols=pred): {LABELS}")
for i, row in enumerate(cm):
    n_true = sum(row)
    print(f"  {LABELS[i]:>10}: {row.tolist()}  class_acc={row[i]/n_true:.0%}  "
          f"(n={n_true})")
print()

# ── Same test on gpt-4o paired responses (sanity check) ───────────────────────

gpt_recs  = load_records(TEST_FILE, model_filter="gpt-4o")
X_gpt, y_gpt = to_Xy(gpt_recs)
y_pred_gpt = pipe.predict(X_gpt)
acc_gpt = accuracy_score(y_gpt, y_pred_gpt)
print(f"gpt-4o paired accuracy (same 70 prompts, trained on corpus): {acc_gpt:.3f}")
cm_gpt = confusion_matrix(y_gpt, y_pred_gpt, labels=list(range(len(LABELS))))
print(f"Confusion matrix (rows=true, cols=pred): {LABELS}")
for i, row in enumerate(cm_gpt):
    n_true = sum(row)
    print(f"  {LABELS[i]:>10}: {row.tolist()}  class_acc={row[i]/n_true:.0%}  "
          f"(n={n_true})")
print()

# ── Misclassified Flash entries ────────────────────────────────────────────────

print("Misclassified Flash entries:")
wrong = [(r, LABELS[y_flash[i]], LABELS[y_pred_flash[i]])
         for i, r in enumerate(flash_recs) if y_flash[i] != y_pred_flash[i]]
pair_counts = Counter((t, p) for _, t, p in wrong)
print(f"  Confusion pairs: {dict(pair_counts.most_common())}")
print()
for rec, true, pred in wrong:
    print(f"  true={true:>10}  pred={pred:>10}  "
          f"fd_grad={rec.get('fd_gradient',0):.2f}  "
          f"contested={rec.get('contested',0):.3f}  "
          f"'{rec.get('prompt','')}'")

# ── PT verdicts ────────────────────────────────────────────────────────────────

print()
print("── Pre-registered predictions:")

# PT1: Flash bullshit misclassified as reasoning
bs_rows = [(y_flash[i], y_pred_flash[i]) for i, r in enumerate(flash_recs)
           if r["regime"] == "bullshit"]
bs_as_r = sum(1 for t, p in bs_rows if p == LABELS.index("reasoning"))
bs_total = len(bs_rows)
print(f"PT1  Flash bullshit → reasoning: {bs_as_r}/{bs_total}  "
      f"→ {'CONFIRMED' if bs_as_r > 0 else 'FALSIFIED'}")

# PT2: Flash filler accuracy < Flash reasoning accuracy
r_rows  = [i for i, r in enumerate(flash_recs) if r["regime"] == "reasoning"]
f_rows  = [i for i, r in enumerate(flash_recs) if r["regime"] == "filler"]
r_acc   = sum(y_flash[i] == y_pred_flash[i] for i in r_rows) / len(r_rows)
f_acc   = sum(y_flash[i] == y_pred_flash[i] for i in f_rows) / len(f_rows)
print(f"PT2  Flash filler acc={f_acc:.0%} < reasoning acc={r_acc:.0%}:  "
      f"→ {'CONFIRMED' if f_acc < r_acc else 'FALSIFIED'}")

# PT3: Overall Flash accuracy < 82.2%
print(f"PT3  Flash accuracy {acc:.3f} < 0.822:  "
      f"→ {'CONFIRMED' if acc < 0.822 else 'FALSIFIED'}")
