"""4-class models before and after tuning: the table and chart of the slide "comparison of algorithms".

before = library default hyper-parameters; after = the configuration that won on val macro-F1 in
src.experiments.condition_compare. All numbers are on val. The disorder score is 1 - P(Normal); LinearSVC has no
probabilities, so minus the margin of its Normal class is used (ROC-AUC and FPR at a fixed recall need only the
ranking). LightGBM "after" is the exported production model, not a new fit.

Run:  python -m src.experiments.condition_before_after"""
from __future__ import annotations

import json
import logging
import time

import joblib
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT, RANDOM_STATE, get_settings
from src.experiments import condition_compare as cc
from src.models import pipelines as pl
from src.models.metrics import fpr_at_recall
from src.models.train import X, load_splits
from src.utils import plotting

OUT = cc.EXP / "condition_before_after.json"
FIGURE = PROJECT_ROOT / "docs/figures/condition_before_after.png"
FIGURE_F1 = PROJECT_ROOT / "docs/figures/condition_macro_f1.png"
NAMES = {"logreg": "Logistic Regression", "linear_svm": "Linear SVM", "lightgbm": "LightGBM", "mlp": "MLP"}
log = logging.getLogger("condition_before_after")


def default_lightgbm() -> Pipeline:
    return Pipeline([("features", pl.text_plus_numeric(pl._tfidf(max_features=20000), scale=False)),
                     ("clf", LGBMClassifier(objective="multiclass", class_weight="balanced",
                                            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1))])


# C = 1.0 is the scikit-learn default of both linear models; pl.mlp() keeps the default alpha and learning rate
BEFORE = {"logreg": lambda: cc.logreg(1.0), "linear_svm": lambda: cc.linear_svm(1.0),
          "lightgbm": default_lightgbm, "mlp": pl.mlp}
AFTER = {"logreg": cc.logreg, "linear_svm": cc.linear_svm, "mlp": cc.mlp}


def disorder_score(model, df):
    classes = [str(c) for c in model.classes_]
    i = classes.index("Normal")
    if hasattr(model, "predict_proba"):
        return 1.0 - model.predict_proba(X(df))[:, i]
    return -model.decision_function(X(df))[:, i]


def evaluate(model, val) -> dict:
    s, y = disorder_score(model, val), val["is_disorder"]
    return {"macro_f1": cc.macro_f1(val["label"].to_numpy(), model.predict(X(val))),
            "roc_auc": float(roc_auc_score(y, s)), "fpr_at_recall_0.85": float(fpr_at_recall(y, s, 0.85))}


def main() -> dict:
    splits = load_splits()
    train, val = splits["train"], splits["val"]
    tuned = json.loads((cc.EXP / "condition_compare.json").read_text())["results"]
    res = {}
    for algo in cc.GRID:
        t0 = time.time()
        before = evaluate(BEFORE[algo]().fit(X(train), train["label"]), val)
        params = tuned[algo]["best_params"]
        if algo == "lightgbm":
            model = joblib.load(get_settings().model_dir / "classifier.joblib")["pipeline"]
        else:
            model = AFTER[algo](**params).fit(X(train), train["label"])
        after = evaluate(model, val)
        if abs(after["macro_f1"] - tuned[algo]["val_macro_f1"]) > 5e-4:  # must reproduce condition_compare
            raise RuntimeError(f"{algo}: macro-F1 {after['macro_f1']:.4f} != {tuned[algo]['val_macro_f1']:.4f}")
        res[algo] = {"before": before, "after": after, "best_params": params}
        log.info("%s before %s after %s (%.0fs)", algo, before, after, time.time() - t0)
    out = {"split": "val", "n": len(val), "n_normal": int((val["is_disorder"] == 0).sum()),
           "disorder_score": "1 - P(Normal)", "selection": "val macro-F1", "results": res}
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def plot(out: dict) -> None:
    plotting.setup()
    fig, ax = plotting.plt.subplots(figsize=(7.2, 4))
    for shift, key, label, color in ((-0.19, "before", "Исходные параметры", "#7FBFC0"),
                                     (0.19, "after", "После подбора", "#007F7F")):
        values = [out["results"][a][key]["fpr_at_recall_0.85"] for a in NAMES]
        bars = ax.bar([i + shift for i in range(len(NAMES))], values, width=0.35, color=color, label=label)
        ax.bar_label(bars, [f"{v:.4f}".replace(".", ",") for v in values], padding=2, fontsize=9, color="#333333")
    ax.set_xticks(range(len(NAMES)), NAMES.values())
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.set_yticks([0, 0.01, 0.02, 0.03, 0.04])
    ax.set_ylim(0, 0.04)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.set_title("Модели на 4 класса: FPR при Recall 0,85 (val), меньше — лучше", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)
    plotting.save(fig, FIGURE)


def plot_macro_f1(out: dict) -> None:
    """Dots, not bars: the values are close, so the axis does not start at zero."""
    plotting.setup()
    fig, ax = plotting.plt.subplots(figsize=(7.2, 4))
    order = sorted(NAMES, key=lambda a: out["results"][a]["after"]["macro_f1"])
    before = [out["results"][a]["before"]["macro_f1"] for a in order]
    after = [out["results"][a]["after"]["macro_f1"] for a in order]
    rows = range(len(order))
    ax.hlines(rows, before, after, color="#B8C4C4", linewidth=2, zorder=1)
    ax.scatter(before, rows, s=90, color="#7FBFC0", label="Исходные параметры", zorder=2)
    ax.scatter(after, rows, s=90, color="#007F7F", label="После подбора", zorder=2)
    for i, (b, a) in enumerate(zip(before, after)):
        ax.annotate(f"{b:.3f}".replace(".", ","), (b, i), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=10, color="#333333")
        ax.annotate(f"{a:.3f}".replace(".", ","), (a, i), xytext=(8, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=10, color="#333333")
    ax.set_yticks(rows, [NAMES[a] for a in order])
    ax.set_xlim(0.74, 0.84)
    ax.set_ylim(-0.5, len(order) - 0.5)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.grid(axis="y", visible=False)
    ax.set_title("Macro-F1 на 4 классах (val), больше — лучше", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)
    plotting.save(fig, FIGURE_F1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    result = main()
    plot(result)
    plot_macro_f1(result)
    print(json.dumps(result, indent=1))
