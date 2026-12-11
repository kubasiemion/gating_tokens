"""
Distillation experiment: how much of the NN's accuracy is recoverable
from simple aggregate statistics (no temporal structure, no CNN)?

Approach:
  1. Load processed digests + binary labels (same split as train_binary.py)
  2. Extract AggregateFeatures (the NN's own 11-feature path) for every sample
  3. Fit logistic regressions with progressive feature subsets
  4. Compare accuracy to the trained NN on the same test split

Feature subsets tested:
  A. mean_H only                    (1 feature)
  B. mean_H + std_H                 (2 features — attractor_density proxy)
  C. mean_H + std_H + h_start       (3 features)
  D. all 11 aggregate features      (full hand-crafted set)
  E. trained NN (reference)

Output: accuracy table + per-class breakdown + logistic regression coefficients.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'model'))

from classifier_combined import CombinedPrototypeClassifier, AggregateFeatures

# ── same constants as train_binary.py ────────────────────────────────────────
PROCESSED_DIR  = ROOT / 'data' / 'processed'
CHECKPOINT     = ROOT / 'model' / 'checkpoints_binary' / 'best.pt'
BINARY_CLASSES = ['bullshit', 'reasoning']
SRC_LABELS     = [1, 2]
TEMPERATURE    = 2.0
SEED           = 42

FEATURE_NAMES = [
    'mean_H', 'std_H', 'H_first20', 'H_last20', 'delta_H20',
    'mean_dH', 'std_dH', 'mean_d2H', 'std_d2H',
    't_argmin', 'h_start',
]

SUBSETS = {
    'A: mean_H':                  [0],
    'B: mean_H + std_H':          [0, 1],
    'C: + h_start':               [0, 1, 10],
    'D: + H_first20, H_last20':   [0, 1, 2, 3, 4, 10],
    'E: all 11 features':         list(range(11)),
}


# ── data loading ─────────────────────────────────────────────────────────────

def load_binary():
    digests = torch.load(PROCESSED_DIR / 'digests.pt')
    labels  = torch.load(PROCESSED_DIR / 'labels.pt')
    mask    = torch.zeros(len(labels), dtype=torch.bool)
    for s in SRC_LABELS:
        mask |= (labels == s)
    digests = digests[mask]
    labels  = (labels[mask] - 1)   # 1→0 (bullshit), 2→1 (reasoning)
    return digests, labels


def make_split(labels):
    y   = labels.numpy()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, tmp_idx = next(sss.split(range(len(y)), y))
    y_tmp = y[tmp_idx]
    sss2  = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    rel_val, rel_test = next(sss2.split(range(len(tmp_idx)), y_tmp))
    val_idx  = tmp_idx[rel_val]
    test_idx = tmp_idx[rel_test]
    return train_idx, val_idx, test_idx


# ── feature extraction ────────────────────────────────────────────────────────

def extract_agg_features(digests):
    agg = AggregateFeatures()
    with torch.no_grad():
        feats = agg(digests)   # (N, 11)
    return feats.numpy()


# ── NN predictions ────────────────────────────────────────────────────────────

def nn_predict(digests):
    model = CombinedPrototypeClassifier(2, temperature=TEMPERATURE)
    model.load_state_dict(torch.load(CHECKPOINT, map_location='cpu'))
    model.eval()
    with torch.no_grad():
        logits = model(digests)
        preds  = logits.argmax(dim=-1).numpy()
        probs  = F.softmax(logits, dim=-1).numpy()
    return preds, probs


# ── per-class accuracy ────────────────────────────────────────────────────────

def per_class(y_true, y_pred):
    results = {}
    for i, name in enumerate(BINARY_CLASSES):
        mask = y_true == i
        results[name] = accuracy_score(y_true[mask], y_pred[mask])
    return results


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print('Loading data...')
    digests, labels = load_binary()
    y = labels.numpy()
    print(f'  {len(y)} samples  bullshit={( y==0).sum()}  reasoning={(y==1).sum()}')

    train_idx, val_idx, test_idx = make_split(labels)
    print(f'  split: train={len(train_idx)}  val={len(val_idx)}  test={len(test_idx)}')

    # aggregate features (N, 11)
    print('\nExtracting aggregate features...')
    X = extract_agg_features(digests)

    X_tr, y_tr = X[train_idx], y[train_idx]
    X_te, y_te = X[test_idx],  y[test_idx]

    # ── logistic regression ablations ────────────────────────────────────────
    print('\n' + '─' * 62)
    print(f'{"Classifier":<35} {"test_acc":>8}  {"bullshit":>8}  {"reasoning":>9}')
    print('─' * 62)

    lr_results = {}
    for label, cols in SUBSETS.items():
        clf = LogisticRegression(max_iter=1000, random_state=SEED)
        clf.fit(X_tr[:, cols], y_tr)
        y_pred = clf.predict(X_te[:, cols])
        acc    = accuracy_score(y_te, y_pred)
        pc     = per_class(y_te, y_pred)
        lr_results[label] = (clf, cols, acc, pc)
        print(f'{label:<35} {acc:>8.3f}  {pc["bullshit"]:>8.3f}  {pc["reasoning"]:>9.3f}')

    # ── NN reference ─────────────────────────────────────────────────────────
    print('\nRunning NN...')
    nn_preds, nn_probs = nn_predict(digests)
    nn_acc = accuracy_score(y_te, nn_preds[test_idx])
    nn_pc  = per_class(y_te, nn_preds[test_idx])
    print(f'{"F: NN (reference)":<35} {nn_acc:>8.3f}  {nn_pc["bullshit"]:>8.3f}  {nn_pc["reasoning"]:>9.3f}')
    print('─' * 62)

    # ── coefficients for the best LR model (all 11 features) ─────────────────
    clf_full, cols_full, _, _ = lr_results['E: all 11 features']
    print('\nLogistic regression coefficients (all 11 features):')
    print(f'  {"feature":<12}  {"coef (→reasoning)":>18}')
    for name, coef in sorted(zip(FEATURE_NAMES, clf_full.coef_[0]),
                              key=lambda x: abs(x[1]), reverse=True):
        bar = '█' * int(abs(coef) * 6)
        sign = '+' if coef > 0 else '-'
        print(f'  {name:<12}  {coef:>+8.3f}  {sign}{bar}')

    # ── error analysis: where do LR-all and NN disagree? ─────────────────────
    clf_all  = lr_results['E: all 11 features'][0]
    lr_preds = clf_all.predict(X_te[:, list(range(11))])
    nn_te    = nn_preds[test_idx]

    agree    = (lr_preds == nn_te).sum()
    disagree = (lr_preds != nn_te).sum()
    print(f'\nLR-all vs NN on test set:')
    print(f'  agree={agree}  disagree={disagree}  ({disagree/(agree+disagree)*100:.1f}% mismatch)')

    # where do they both agree but get the label wrong?
    both_wrong = ((lr_preds != y_te) & (nn_te != y_te)).sum()
    lr_only_wrong = ((lr_preds != y_te) & (nn_te == y_te)).sum()
    nn_only_wrong = ((lr_preds == y_te) & (nn_te != y_te)).sum()
    print(f'  both wrong:    {both_wrong}')
    print(f'  LR wrong only: {lr_only_wrong}  (cases where CNN temporal structure helps)')
    print(f'  NN wrong only: {nn_only_wrong}  (cases where simple features win)')


if __name__ == '__main__':
    main()
