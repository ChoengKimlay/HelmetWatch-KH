"""Metrics for the binary helmet task, written with NumPy only.

Why these metrics: the classes are imbalanced, so plain accuracy can look
good while the model misses most riders without helmets. Macro F1 weighs
both classes equally, and the recall of class 1 ("no_helmet") tells how many
unhelmeted riders the model finds.
"""
from typing import Dict, Sequence

import numpy as np

from .labels import CLASS_NAMES


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], k: int = 2) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def classification_report(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict:
    cm = confusion_matrix(y_true, y_pred)
    out = {"n": int(cm.sum()), "accuracy": float(np.trace(cm) / max(1, cm.sum())),
           "confusion_matrix": cm.tolist(), "per_class": {}}
    f1s = []
    for c, name in enumerate(CLASS_NAMES):
        tp = cm[c, c]
        prec = tp / cm[:, c].sum() if cm[:, c].sum() else 0.0
        rec = tp / cm[c, :].sum() if cm[c, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        out["per_class"][name] = {"precision": float(prec), "recall": float(rec),
                                  "f1": float(f1), "support": int(cm[c, :].sum())}
    out["macro_f1"] = float(np.mean(f1s))
    out["no_helmet_recall"] = out["per_class"]["no_helmet"]["recall"]
    return out
