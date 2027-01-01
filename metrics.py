"""Pooled confusion matrix metrics, unchanged from Code-DUFLP."""
from __future__ import annotations
import numpy as np


def confusion_matrix_fixed(y_true, y_pred, classes):
    classes = list(classes)
    if len(set(classes)) != len(classes):
        raise ValueError("Fixed classes must be unique")
    lookup = {label: j for j, label in enumerate(classes)}
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true/y_pred mismatch")
    try:
        truth_index = np.fromiter((lookup[v] for v in y_true), dtype=np.int64, count=len(y_true))
        pred_index = np.fromiter((lookup[v] for v in y_pred), dtype=np.int64, count=len(y_pred))
    except KeyError as e:
        raise ValueError(f"Unexpected label: {e}") from e
    cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(cm, (truth_index, pred_index), 1)
    return cm


def macro_metrics(cm):
    cm = np.asarray(cm, dtype=np.int64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or len(cm) < 2 or np.any(cm < 0):
        raise ValueError("Need nonnegative fixed-class square confusion matrix")
    N = int(cm.sum())
    if not N:
        return dict(accuracy=float('nan'), macro_f1=float('nan'), gmean=float('nan'))
    diag = cm.diagonal().astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    recall = np.divide(diag, support, out=np.zeros_like(diag), where=support > 0)
    f1 = np.divide(2 * diag, support + predicted, out=np.zeros_like(diag), where=(support + predicted) > 0)
    # Fixed label set, undefined class-wise Recall = 0. If any zero -> exact 0.
    # For the main full-stream comparison every class should have positive support;
    # user must not silently drop absent classes (report/flag them).
    gmean = 0.0 if np.any(recall == 0) else float(np.exp(np.log(recall).mean()))
    return dict(accuracy=float(diag.sum()/N), macro_f1=float(f1.mean()), gmean=gmean)


def classification_metrics(y_true, y_pred, classes):
    return macro_metrics(confusion_matrix_fixed(y_true, y_pred, classes))
