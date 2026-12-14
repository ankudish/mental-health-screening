"""Condition model (4 classes): compare algorithms the same way the binary model was chosen.

Candidates use the same inputs as their binary counterparts (TF-IDF + the 13 numeric features; the MLP
sees text only through SVD). Each gets a small grid; the configuration with the best macro-F1 on val
wins within its algorithm, and the algorithm with the best val macro-F1 wins overall. Test and external
are scored once at the end. A paired bootstrap gives the 95% CI of the macro-F1 difference between
every candidate and the current production model (LogReg) on the same rows.

Run:  python -m src.experiments.condition_compare"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.config import RANDOM_STATE, REPORTS_DIR
from src.models import pipelines as pl
from src.models.train import X, load_splits

EXP = REPORTS_DIR / "experiments"
LABELS = ["Normal", "Anxiety", "Depression", "Suicidal"]
log = logging.getLogger("condition_compare")


def logreg(C):
    return Pipeline([("features", pl.text_plus_numeric()),
                     ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))])


def linear_svm(C):
    return Pipeline([("features", pl.text_plus_numeric()),
                     ("clf", LinearSVC(C=C, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE))])


def lightgbm(n_estimators, learning_rate, num_leaves):
    return Pipeline([("features", pl.text_plus_numeric(pl._tfidf(max_features=20000), scale=False)),
                     ("clf", LGBMClassifier(objective="multiclass", class_weight="balanced",
                                            n_estimators=n_estimators, learning_rate=learning_rate,
                                            num_leaves=num_leaves, colsample_bytree=0.5,
                                            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1))])


def mlp(alpha):
    return Pipeline([("features", pl.text_only(pl._tfidf(max_features=50000))),
                     ("svd", TruncatedSVD(n_components=300, random_state=RANDOM_STATE)),
                     ("scale", StandardScaler()),
                     ("clf", MLPClassifier(hidden_layer_sizes=(256,), alpha=alpha, learning_rate_init=3e-4,
                                           early_stopping=True, max_iter=200, random_state=RANDOM_STATE))])


GRID = {
    "logreg": [({"C": c}, lambda c=c: logreg(c)) for c in (1.0, 3.0, 10.0)],
    "linear_svm": [({"C": c}, lambda c=c: linear_svm(c)) for c in (0.1, 0.3, 1.0)],
    "lightgbm": [({"n_estimators": n, "learning_rate": lr, "num_leaves": nl}, lambda n=n, lr=lr, nl=nl: lightgbm(n, lr, nl))
                 for n, lr, nl in ((400, 0.1, 31), (800, 0.05, 31), (400, 0.1, 63))],
    "mlp": [({"alpha": a}, lambda a=a: mlp(a)) for a in (1e-3, 8e-3)],
}


def macro_f1(y, p) -> float:
    return float(f1_score(y, p, labels=LABELS, average="macro"))


def paired_bootstrap(y, pred_a, pred_b, n=1000, seed=RANDOM_STATE) -> dict:
    """95% CI of macro-F1(b) - macro-F1(a) on the same resampled rows."""
    rng = np.random.default_rng(seed)
    y, pred_a, pred_b = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        diffs.append(macro_f1(y[idx], pred_b[idx]) - macro_f1(y[idx], pred_a[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": macro_f1(y, pred_b) - macro_f1(y, pred_a), "ci95": [float(lo), float(hi)]}


def summarize(y, pred) -> dict:
    rep = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
    return {"macro_f1": macro_f1(y, pred),
            "f1": {k: round(rep[k]["f1-score"], 4) for k in LABELS},
            "recall": {k: round(rep[k]["recall"], 4) for k in LABELS}}


def main() -> dict:
    splits = load_splits()
    y = {s: splits[s]["label"].to_numpy() for s in ("train", "val", "test", "external")}
    results, preds = {}, {}
    for algo, grid in GRID.items():
        best = None
        for params, make in grid:
            t0 = time.time()
            m = make().fit(X(splits["train"]), y["train"])
            f1 = macro_f1(y["val"], m.predict(X(splits["val"])))
            log.info("%s %s: val macro-F1 %.4f (%.0fs)", algo, params, f1, time.time() - t0)
            row = {"params": params, "val_macro_f1": f1, "fit_sec": round(time.time() - t0, 1)}
            results.setdefault(algo, {"grid": []})["grid"].append(row)
            if best is None or f1 > best[0]:
                best = (f1, params, m)
        f1, params, m = best
        results[algo]["best_params"] = params
        results[algo]["val_macro_f1"] = f1
        results[algo]["has_probabilities"] = hasattr(m, "predict_proba")
        preds[algo] = {s: m.predict(X(splits[s])) for s in ("test", "external")}
        for s in ("test", "external"):
            results[algo][s] = summarize(y[s], preds[algo][s])
    for algo in GRID:
        if algo != "logreg":
            results[algo]["vs_logreg"] = {s: paired_bootstrap(y[s], preds["logreg"][s], preds[algo][s])
                                          for s in ("test", "external")}
    winner = max(GRID, key=lambda a: results[a]["val_macro_f1"])
    out = {"selection": "best val macro-F1 within and across algorithms", "labels": LABELS,
           "winner_on_val": winner, "results": results}
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / "condition_compare.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    res = main()
    for a, r in res["results"].items():
        print(f"{a:11s} val {r['val_macro_f1']:.4f}  test {r['test']['macro_f1']:.4f}  "
              f"external {r['external']['macro_f1']:.4f}  {r['best_params']}")
    print("winner on val:", res["winner_on_val"])
