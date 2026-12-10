"""Model training & experiments.

Stages (python -m src.models.train --stage <name>):
  baseline   - 3.1  TF-IDF + Logistic Regression with default params
  compare    - 3.2a LogReg / LinearSVM / LightGBM / MLP with default params
  tune       - 3.2b RandomizedSearchCV (stratified 3-fold CV) for all four algorithms
  final      - 3.3  model selection, deep evaluation, export of artifacts
  all        - everything above
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, make_scorer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import FIGURES_DIR, RANDOM_STATE, REPORTS_DIR, get_settings
from src.db import get_engine
from src.features.build import MODEL_NUMERIC_FEATURES
from src.features.lexicon import lexicon_info
from src.models import evaluation as ev
from src.models import pipelines as pl
from src.models.metrics import binary_report, choose_threshold, fpr_at_recall
from src.utils import plotting

log = logging.getLogger("train")
EXP_DIR = REPORTS_DIR / "experiments"
MODEL_VERSION = "1.0.0"
DISPLAY = {"baseline": "Baseline LogReg (TF-IDF)", "logreg": "LogReg", "linear_svm": "Linear SVM",
           "lightgbm": "LightGBM", "mlp": "MLP (SVD+NN)"}


# ------------------------------------------------------------------ data
def load_splits(engine=None) -> dict[str, pd.DataFrame]:
    engine = engine or get_engine()
    df = pd.read_sql("SELECT * FROM features.post_features ORDER BY post_id", engine)
    return {s: g.reset_index(drop=True) for s, g in df.groupby("split")}


def X(df: pd.DataFrame) -> pd.DataFrame:
    return df[["text_clean"] + MODEL_NUMERIC_FEATURES]


def scores_of(model, df: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X(df))[:, 1]
    d = model.decision_function(X(df))
    return 1 / (1 + np.exp(-d))  # monotone squashing, only for ranking metrics


def _dump(name: str, obj) -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / f"{name}.json").write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _load(name: str):
    return json.loads((EXP_DIR / f"{name}.json").read_text(encoding="utf-8"))


def evaluate_on(model, splits, threshold_from: str = "val", names=("val", "test")) -> dict:
    s_val = scores_of(model, splits[threshold_from])
    op = choose_threshold(splits[threshold_from]["is_disorder"], s_val)
    out = {"operating_point": op}
    for n in names:
        s = scores_of(model, splits[n])
        out[n] = binary_report(splits[n]["is_disorder"], s, op["threshold"])
        out[n]["at_0.5"] = binary_report(splits[n]["is_disorder"], s, 0.5)
        out[n]["fpr_at_recall_0.85"] = fpr_at_recall(splits[n]["is_disorder"], s, 0.85)
    return out


# ------------------------------------------------------------------ 3.1 baseline
def stage_baseline(splits) -> dict:
    t = time.time()
    model = pl.baseline_logreg().fit(X(splits["train"]), splits["train"]["is_disorder"])
    res = evaluate_on(model, splits)
    res["fit_seconds"] = round(time.time() - t, 1)
    s_test = scores_of(model, splits["test"])
    res["error_analysis_test"] = ev.error_analysis(splits["test"], s_test, res["operating_point"]["threshold"])
    res["error_analysis_test_at_0.5"] = ev.error_analysis(splits["test"], s_test, 0.5)
    joblib.dump(model, EXP_DIR / "baseline.joblib")
    _dump("baseline", res)
    log.info("baseline test: %s", {k: round(v, 4) for k, v in res["test"].items() if isinstance(v, float)})
    return res


# ------------------------------------------------------------------ 3.2a default comparison
def stage_compare(splits) -> dict:
    res = {}
    for name, factory in pl.MODEL_FACTORIES.items():
        t = time.time()
        model = factory().fit(X(splits["train"]), splits["train"]["is_disorder"])
        r = evaluate_on(model, splits, names=("val",))
        r["fit_seconds"] = round(time.time() - t, 1)
        res[name] = r
        log.info("default %-10s val roc_auc=%.4f fpr@rec85=%.4f (%.0fs)", name, r["val"]["roc_auc"],
                 r["val"]["fpr_at_recall_0.85"], r["fit_seconds"])
    _dump("compare_default", res)
    return res


# ------------------------------------------------------------------ 3.2b tuning
def fpr_at_recall_scorer():
    return make_scorer(fpr_at_recall, greater_is_better=False,
                       response_method=("predict_proba", "decision_function"))


def stage_tune(splits, only: list[str] | None = None, n_iter_scale: float = 1.0) -> dict:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "fpr_at_recall85": fpr_at_recall_scorer()}
    res = _load("tuning") if (EXP_DIR / "tuning.json").exists() else {}
    for name, factory in pl.MODEL_FACTORIES.items():
        if only and name not in only:
            continue
        t = time.time()
        search = RandomizedSearchCV(factory(), pl.SEARCH_SPACES[name],
                                    n_iter=max(2, int(pl.N_ITER[name] * n_iter_scale)),
                                    scoring=scoring, refit="roc_auc", cv=cv, random_state=RANDOM_STATE,
                                    n_jobs=1 if name == "lightgbm" else 3, verbose=0, error_score="raise")
        search.fit(X(splits["train"]), splits["train"]["is_disorder"])
        cvr = pd.DataFrame(search.cv_results_)
        top = cvr.sort_values("rank_test_roc_auc").head(5)
        r = evaluate_on(search.best_estimator_, splits, names=("val",))
        r.update({
            "best_params": search.best_params_,
            "cv_best": {m: float(cvr.loc[search.best_index_, f"mean_test_{m}"]) for m in scoring},
            "cv_best_std": {m: float(cvr.loc[search.best_index_, f"std_test_{m}"]) for m in scoring},
            "cv_top5": [{"params": p, "roc_auc": float(a), "pr_auc": float(b), "fpr_at_recall85": float(-c)}
                        for p, a, b, c in zip(top["params"], top["mean_test_roc_auc"], top["mean_test_pr_auc"],
                                              top["mean_test_fpr_at_recall85"])],
            "n_candidates": int(len(cvr)),
            "search_seconds": round(time.time() - t, 1),
        })
        res[name] = r
        joblib.dump(search.best_estimator_, EXP_DIR / f"tuned_{name}.joblib")
        _dump("tuning", res)
        log.info("tuned %-10s cv roc_auc=%.4f val roc_auc=%.4f fpr@rec85=%.4f (%.0fs) %s", name,
                 r["cv_best"]["roc_auc"], r["val"]["roc_auc"], r["val"]["fpr_at_recall_0.85"],
                 r["search_seconds"], search.best_params_)
    return res


# ------------------------------------------------------------------ 3.3 final model
def measure_latency(predictor, texts: list[str], n: int = 300) -> dict:
    times = []
    for t in texts[:n]:
        t0 = time.perf_counter()
        predictor.predict(t)
        times.append((time.perf_counter() - t0) * 1000)
    a = np.array(times)
    return {"n": len(a), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "max_ms": float(a.max())}


def select_best(tuning: dict) -> tuple[str, pd.DataFrame]:
    rows = []
    for name, r in tuning.items():
        rows.append({"model": name, "cv_roc_auc": r["cv_best"]["roc_auc"], "val_roc_auc": r["val"]["roc_auc"],
                     "val_pr_auc": r["val"]["pr_auc"], "val_fpr_at_recall85": r["val"]["fpr_at_recall_0.85"],
                     "val_recall": r["val"]["recall"], "val_fpr": r["val"]["fpr"],
                     "meets": r["val"]["meets_requirements"]})
    table = pd.DataFrame(rows).sort_values(["meets", "val_fpr_at_recall85", "val_roc_auc"],
                                            ascending=[False, True, False]).reset_index(drop=True)
    return table.loc[0, "model"], table


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_condition_model(splits) -> tuple[Pipeline, dict]:
    """Second head: which condition (4 classes). Used to explain *what* was detected."""
    labels = ["Normal", "Anxiety", "Depression", "Suicidal"]
    best, best_f1 = None, -1
    grid = []
    for C in (1.0, 3.0, 10.0):
        m = Pipeline([("features", pl.text_plus_numeric()),
                      ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))])
        m.fit(X(splits["train"]), splits["train"]["label"])
        f1 = f1_score(splits["val"]["label"], m.predict(X(splits["val"])), average="macro")
        grid.append({"C": C, "val_macro_f1": float(f1)})
        if f1 > best_f1:
            best, best_f1 = m, f1
    rep = {"grid": grid, "labels": labels}
    for s in ("test", "external"):
        pred = best.predict(X(splits[s]))
        rep[s] = classification_report(splits[s]["label"], pred, labels=labels, output_dict=True, zero_division=0)
        ev.multiclass_confusion(splits[s]["label"], pred, labels, FIGURES_DIR / f"condition_confusion_{s}.png",
                                f"Condition model - {s}")
    return best, rep


def recalibrate_on_target(df: pd.DataFrame, scores: np.ndarray) -> dict:
    """Domain shift remedy: choose the threshold on 50% of the target-domain data (deterministic md5 split)
    and evaluate on the other 50%.

    The calibration set is small (~130 negatives -> SE of FPR ~0.025), so the noisy FPR side is not used as a
    hard budget; instead the critical recall side is fixed with a margin (recall >= 0.90) and FPR minimised.
    The val rule (max recall s.t. FPR <= 0.10) is reported too for comparison."""
    import hashlib as _h
    from sklearn.metrics import roc_curve
    half = df["post_id"].map(lambda i: int(_h.md5(str(i).encode()).hexdigest(), 16) % 2 == 0).values
    y = df["is_disorder"].values
    fpr, tpr, thr = roc_curve(y[half], scores[half])
    ok = np.where(tpr >= 0.90)[0]
    i = ok[np.argmin(fpr[ok])]
    op = {"threshold": float(thr[i]), "calib_recall": float(tpr[i]), "calib_fpr": float(fpr[i]),
          "rule": "min FPR s.t. recall>=0.90 on target calibration half"}
    val_rule = choose_threshold(y[half], scores[half])
    out = {"operating_point": op, "n_calib": int(half.sum()), "n_eval": int((~half).sum()),
           "val_rule_on_eval": {"threshold": val_rule["threshold"],
                                **{k: v for k, v in binary_report(y[~half], scores[~half], val_rule["threshold"]).items()
                                   if k in ("recall", "fpr")}},
           "eval": binary_report(y[~half], scores[~half], op["threshold"])}
    out["eval"]["ci95"] = ev.confidence_intervals(y[~half], scores[~half], op["threshold"])
    return out


def stage_final(splits) -> dict:
    plotting.setup()
    tuning = _load("tuning")
    best_name, table = select_best(tuning)
    log.info("selection table:\n%s", table.to_string())
    tuned = joblib.load(EXP_DIR / f"tuned_{best_name}.joblib")
    model = tuned
    if not hasattr(tuned, "predict_proba"):  # LinearSVC -> calibrated probabilities
        model = Pipeline(tuned.steps[:-1] + [("clf", CalibratedClassifierCV(
            clone(tuned.steps[-1][1]), method="sigmoid", cv=3))])
        model.fit(X(splits["train"]), splits["train"]["is_disorder"])

    res = evaluate_on(model, splits, names=("val", "test", "external"))
    thr = res["operating_point"]["threshold"]
    scores = {s: scores_of(model, splits[s]) for s in ("val", "test", "external")}
    for s in ("test", "external"):
        res[s]["ci95"] = ev.confidence_intervals(splits[s]["is_disorder"].values, scores[s], thr)
        res[s]["error_analysis"] = ev.error_analysis(splits[s], scores[s], thr)
        ev.plot_confusion(splits[s]["label"], (scores[s] >= thr).astype(int),
                          FIGURES_DIR / f"final_confusion_{s}.png", f"{DISPLAY[best_name]} - {s}")
    ev.plot_calibration(splits["test"]["is_disorder"], scores["test"], FIGURES_DIR / "final_calibration.png")
    res["external_recalibrated"] = recalibrate_on_target(splits["external"], scores["external"])

    # ROC/PR of all tuned models + baseline on the test set (for the report)
    curves, points, test_scores = {}, {}, pd.DataFrame({
        "post_id": splits["test"]["post_id"], "label": splits["test"]["label"],
        "is_disorder": splits["test"]["is_disorder"],
        "n_words": splits["test"]["text_clean"].str.split().str.len(),
        "first_person_sg_ratio": splits["test"]["first_person_sg_ratio"]})
    ext_scores = pd.DataFrame({"post_id": splits["external"]["post_id"], "is_disorder": splits["external"]["is_disorder"]})
    base = joblib.load(EXP_DIR / "baseline.joblib")
    for name, m in [("baseline", base)] + [(n, joblib.load(EXP_DIR / f"tuned_{n}.joblib")) for n in tuning]:
        s = scores_of(m, splits["test"])
        test_scores[f"score_{name}"] = s
        ext_scores[f"score_{name}"] = scores_of(m, splits["external"])
        curves[DISPLAY[name]] = (splits["test"]["is_disorder"], s)
    test_scores["score_final"] = scores["test"]
    ext_scores["score_final"] = scores["external"]
    points[DISPLAY[best_name]] = (res["test"]["fpr"], res["test"]["recall"])
    ev.plot_curves(curves, points, FIGURES_DIR / "models_roc_pr_test.png", "Tuned models on the test split")
    test_scores.to_csv(EXP_DIR / "test_scores.csv", index=False)
    ext_scores.to_csv(EXP_DIR / "external_scores.csv", index=False)
    pd.DataFrame({"y": splits["val"]["is_disorder"], **{f"score_{n}": scores_of(
        joblib.load(EXP_DIR / f"tuned_{n}.joblib"), splits["val"]) for n in tuning}}).to_csv(
        EXP_DIR / "val_scores.csv", index=False)

    # interpretability (linear models expose coefficients)
    try:
        terms = ev.top_logreg_terms(joblib.load(EXP_DIR / "tuned_logreg.joblib"))
        ev.plot_top_terms(terms, FIGURES_DIR / "logreg_top_terms.png")
        res["top_terms_logreg"] = terms
    except Exception as exc:  # pragma: no cover
        log.warning("top terms failed: %s", exc)

    cond_model, cond_report = train_condition_model(splits)
    res["condition_model"] = cond_report

    # ---------- export ----------
    settings = get_settings()
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    bundle = {"pipeline": model, "threshold": thr, "algorithm": best_name, "version": MODEL_VERSION,
              "numeric_features": MODEL_NUMERIC_FEATURES, "text_column": "text_clean"}
    disorder_path = settings.model_dir / "disorder_classifier.joblib"
    cond_path = settings.model_dir / "condition_classifier.joblib"
    joblib.dump(bundle, disorder_path, compress=3)
    joblib.dump({"pipeline": cond_model, "version": MODEL_VERSION, "labels": cond_report["labels"]},
                cond_path, compress=3)

    from src.models.predictor import Predictor  # noqa: E402 (needs the files written above)
    card = {
        "model_version": MODEL_VERSION, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": "binary: mental-disorder signal (Anxiety/Depression/Suicidal) vs Normal; "
                "+ 4-class condition head",
        "algorithm": best_name, "best_params": tuning[best_name]["best_params"], "threshold": thr,
        "threshold_rule": res["operating_point"]["rule"],
        "metrics": {s: {k: res[s][k] for k in ("roc_auc", "pr_auc", "recall", "fpr", "precision", "f1",
                                                 "meets_requirements")} for s in ("val", "test", "external")},
        "external_recalibrated": {"threshold": res["external_recalibrated"]["operating_point"]["threshold"],
                                  **{k: res["external_recalibrated"]["eval"][k] for k in ("recall", "fpr", "meets_requirements")}},
        "note": "On a new target domain re-select the threshold on labelled target data (see external_recalibrated).",
        "artifacts": {"disorder_classifier.joblib": _sha256(disorder_path),
                      "condition_classifier.joblib": _sha256(cond_path)},
        "runtime": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                    "lightgbm": __import__("lightgbm").__version__, "numpy": np.__version__,
                    "pandas": pd.__version__, "joblib": joblib.__version__},
        "training_data": {s: int(len(splits[s])) for s in splits},
        "lexicon": lexicon_info(),  # features lex_* depend on it: the API checks it matches at load time
    }
    (settings.model_dir / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    predictor = Predictor.load(settings.model_dir)
    res["latency"] = measure_latency(predictor, splits["test"]["text_clean"].tolist())
    card["latency_ms"] = res["latency"]
    # Kafka priority routing: P(Suicidal) threshold re-selected on val for this model (src.models.routing)
    from src.models.routing import build_routing_card, load_texts
    card["routing"] = res["routing"] = build_routing_card(predictor, load_texts(get_engine()))
    (REPORTS_DIR / "routing.json").write_text(json.dumps(card["routing"], indent=2), encoding="utf-8")
    (settings.model_dir / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    try:  # FR-10: register the new model version in ml.model_registry
        from src.models.registry import register
        res["registered_version"] = register(get_engine(), settings.model_dir)
    except Exception as exc:  # pragma: no cover - DB is optional for offline training
        log.warning("model registry unavailable: %s", exc)
    res["selection_table"] = table.to_dict(orient="records")
    res["selected"] = best_name
    _dump("final", res)
    log.info("FINAL %s test recall=%.4f fpr=%.4f | external recall=%.4f fpr=%.4f | p95 latency %.1f ms",
             best_name, res["test"]["recall"], res["test"]["fpr"], res["external"]["recall"],
             res["external"]["fpr"], res["latency"]["p95_ms"])
    return res


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["baseline", "compare", "tune", "final", "all"])
    ap.add_argument("--only", nargs="*", help="tune only these models")
    ap.add_argument("--n-iter-scale", type=float, default=1.0)
    a = ap.parse_args()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    log.info("splits: %s", {k: len(v) for k, v in splits.items()})
    if a.stage in ("baseline", "all"):
        stage_baseline(splits)
    if a.stage in ("compare", "all"):
        stage_compare(splits)
    if a.stage in ("tune", "all"):
        stage_tune(splits, a.only, a.n_iter_scale)
    if a.stage in ("final", "all"):
        stage_final(splits)


if __name__ == "__main__":
    main()
