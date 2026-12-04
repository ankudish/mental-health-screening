"""Deep evaluation: per-class recall, error analysis, curves, calibration, interpretability."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src.config import FIGURES_DIR, MAX_FPR, TARGET_RECALL
from src.models.metrics import bootstrap_ci, fpr_score
from src.utils.plotting import ORDER, PALETTE, plt, save
from sklearn.metrics import recall_score

LENGTH_BUCKETS = [0, 10, 30, 100, 300, 10_000]


def error_analysis(df: pd.DataFrame, scores: np.ndarray, threshold: float, n_examples: int = 5) -> dict:
    d = df[["post_id", "text_clean", "label", "is_disorder"]].copy()
    d["n_words"] = d["text_clean"].str.split().str.len()
    d["score"] = scores
    d["pred"] = (scores >= threshold).astype(int)
    d["error"] = np.where((d.pred == 1) & (d.is_disorder == 0), "FP",
                          np.where((d.pred == 0) & (d.is_disorder == 1), "FN", "ok"))
    by_class = d.groupby("label").apply(lambda g: pd.Series({
        "n": len(g), "detected_as_disorder": float(g["pred"].mean())}), include_groups=False)
    d["len_bucket"] = pd.cut(d["n_words"], LENGTH_BUCKETS, right=False).astype(str)
    by_len = d.groupby("len_bucket", observed=True).apply(lambda g: pd.Series({
        "n": len(g), "fn_rate": float(((g.error == "FN").sum()) / max(1, (g.is_disorder == 1).sum())),
        "fp_rate": float(((g.error == "FP").sum()) / max(1, (g.is_disorder == 0).sum()))}), include_groups=False)
    fn = d[d.error == "FN"].nsmallest(n_examples, "score")
    fp = d[d.error == "FP"].nlargest(n_examples, "score")
    trim = lambda s: s if len(s) < 220 else s[:220] + "..."
    return {
        "by_class": by_class.round(4).to_dict(orient="index"),
        "by_length": by_len.round(4).to_dict(orient="index"),
        "n_fn": int((d.error == "FN").sum()), "n_fp": int((d.error == "FP").sum()),
        "fn_examples": [{"label": r.label, "score": round(r.score, 3), "text": trim(r.text_clean)} for r in fn.itertuples()],
        "fp_examples": [{"label": r.label, "score": round(r.score, 3), "text": trim(r.text_clean)} for r in fp.itertuples()],
        "fn_median_words": float(d.loc[d.error == "FN", "n_words"].median()) if (d.error == "FN").any() else None,
        "all_median_words": float(d["n_words"].median()),
    }


def confidence_intervals(y, scores, threshold, n_boot: int = 1000) -> dict:
    pred = (scores >= threshold).astype(int)
    r = bootstrap_ci(y, pred, lambda a, b: recall_score(a, b, zero_division=0), n_boot)
    f = bootstrap_ci(y, pred, fpr_score, n_boot)
    return {"recall": {"value": r[0], "ci95": [r[1], r[2]]}, "fpr": {"value": f[0], "ci95": [f[1], f[2]]}}


def plot_curves(curves: dict[str, tuple], threshold_points: dict[str, tuple], path, title: str):
    """curves: name -> (y_true, scores)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, (y, s) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        axes[0].plot(fpr, tpr, label=name, lw=1.6)
        p, r, _ = precision_recall_curve(y, s)
        axes[1].plot(r, p, label=name, lw=1.6)
    axes[0].axhline(TARGET_RECALL, color="grey", ls="--", lw=1); axes[0].axvline(MAX_FPR, color="grey", ls="--", lw=1)
    axes[0].fill_between([0, MAX_FPR], TARGET_RECALL, 1, color="green", alpha=0.07, label="business zone")
    for name, (fx, ty) in threshold_points.items():
        axes[0].scatter([fx], [ty], s=40, zorder=5, edgecolor="k")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("Recall (TPR)"); axes[0].set_title("ROC"); axes[0].legend(fontsize=8)
    axes[0].set_xlim(0, 0.5); axes[0].set_ylim(0.5, 1.0)
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Precision-Recall")
    axes[1].set_xlim(0.5, 1.0); axes[1].set_ylim(0.5, 1.0)
    fig.suptitle(title, fontweight="bold")
    save(fig, path)


def plot_confusion(y_true_lbl: pd.Series, pred: np.ndarray, path, title: str):
    """Rows: true 4-class label, columns: predicted binary decision."""
    tab = pd.crosstab(y_true_lbl, pd.Series(np.where(pred == 1, "Disorder", "Normal"), index=y_true_lbl.index))
    tab = tab.reindex(index=ORDER, columns=["Normal", "Disorder"]).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    ax.imshow(tab.values / tab.values.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.values[i, j]
            ax.text(j, i, f"{v}\n{v / tab.values[i].sum():.1%}", ha="center", va="center", fontsize=9)
    ax.set_xticks([0, 1], tab.columns); ax.set_yticks(range(len(ORDER)), ORDER)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True class"); ax.set_title(title); ax.grid(False)
    save(fig, path)


def plot_calibration(y, scores, path):
    prob_true, prob_pred = calibration_curve(y, scores, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot([0, 1], [0, 1], "--", color="grey"); ax.plot(prob_pred, prob_true, "o-", color=PALETTE["Depression"])
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency"); ax.set_title("Calibration (test)")
    save(fig, path)


def multiclass_confusion(y_true, y_pred, labels, path, title):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Oranges", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n{cm[i, j] / cm[i].sum():.0%}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(labels)), labels, rotation=20); ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title); ax.grid(False)
    save(fig, path)


def top_logreg_terms(pipeline, k: int = 15) -> dict:
    clf = pipeline.named_steps["clf"]
    est = getattr(clf, "estimator", clf)
    if hasattr(clf, "calibrated_classifiers_"):
        est = clf.calibrated_classifiers_[0].estimator
    names = pipeline.named_steps["features"].get_feature_names_out()
    coef = est.coef_.ravel()
    order = np.argsort(coef)
    return {"disorder": [(names[i].split("__", 1)[1], round(float(coef[i]), 3)) for i in order[::-1][:k]],
            "normal": [(names[i].split("__", 1)[1], round(float(coef[i]), 3)) for i in order[:k]]}


def plot_top_terms(terms: dict, path):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    items = terms["normal"][::-1] + terms["disorder"][::-1]
    items = sorted(items, key=lambda t: t[1])
    ax.barh([t[0] for t in items], [t[1] for t in items],
            color=[PALETTE["Suicidal"] if t[1] > 0 else PALETTE["Normal"] for t in items])
    ax.set_title("Most influential features (coefficients)"); ax.tick_params(axis="y", labelsize=8)
    save(fig, path)


FIG = FIGURES_DIR
