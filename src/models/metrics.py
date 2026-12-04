"""Metric helpers aligned with the business requirements (Recall >= 0.85, FPR < 0.15)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from src.config import MAX_FPR, TARGET_RECALL


def fpr_score(y_true, y_pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return fp / (fp + tn) if (fp + tn) else 0.0


def binary_report(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    rec = recall_score(y_true, y_pred, zero_division=0)
    fpr = fpr_score(y_true, y_pred)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "recall": float(rec),
        "fpr": float(fpr),
        "specificity": float(1 - fpr),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "meets_requirements": bool(rec >= TARGET_RECALL and fpr < MAX_FPR),
    }


def fpr_at_recall(y_true, scores, recall: float = TARGET_RECALL) -> float:
    """Smallest achievable FPR while keeping recall >= `recall` (lower is better)."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = tpr >= recall
    return float(fpr[ok].min()) if ok.any() else 1.0


def choose_threshold(y_true, scores, target_recall: float = TARGET_RECALL, max_fpr: float = MAX_FPR,
                     fpr_margin: float = 0.05) -> dict:
    """Pick the operating point on validation data.

    Missing a disorder is the costliest error, so we take the threshold with the *highest recall* whose
    validation FPR stays within the false-alarm budget max_fpr - fpr_margin (0.10: safety margin against
    val->prod shift). If no such point reaches the recall target, fall back to the lowest-FPR point with
    recall >= target_recall."""
    fpr, tpr, thr = roc_curve(y_true, scores)
    finite = np.isfinite(thr)
    fpr, tpr, thr = fpr[finite], tpr[finite], thr[finite]
    budget = np.where(fpr <= max_fpr - fpr_margin)[0]
    if len(budget):
        i = budget[np.argmax(tpr[budget])]
        if tpr[i] >= target_recall:
            return {"threshold": float(thr[i]), "val_recall": float(tpr[i]), "val_fpr": float(fpr[i]),
                    "rule": f"max recall s.t. FPR<={max_fpr - fpr_margin:.2f}"}
    ok = np.where(tpr >= target_recall)[0]
    if len(ok):
        i = ok[np.argmin(fpr[ok])]
        return {"threshold": float(thr[i]), "val_recall": float(tpr[i]), "val_fpr": float(fpr[i]),
                "rule": "min FPR s.t. recall>=target"}
    return {"threshold": 0.5, "val_recall": float("nan"), "val_fpr": float("nan"), "rule": "default 0.5"}


def bootstrap_ci(y_true, y_pred, metric, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42) -> tuple:
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    vals = [metric(y_true[idx], y_pred[idx]) for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(metric(y_true, y_pred)), float(lo), float(hi)
