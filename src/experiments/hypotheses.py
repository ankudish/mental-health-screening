"""Statistical verification of the project hypotheses (section 1.3).

H1  The final model meets the business requirements on the hold-out test split:
    lower 95% CI bound of Recall >= 0.85 AND upper 95% CI bound of FPR < 0.15 (bootstrap).
H2  Texts with a disorder contain more first-person singular pronouns than Normal texts
    (one-sided Mann-Whitney U on the train split, alpha = 0.05).
H3  Adding engineered psycholinguistic + web-scraped lexicon features to TF-IDF improves PR-AUC of
    Logistic Regression (paired bootstrap on test: 95% CI of the difference > 0).
H4  The best tuned non-linear model (LightGBM / MLP) makes significantly fewer errors than the tuned
    linear model at the business operating point (McNemar test, alpha = 0.05).
H5  The model generalises to an independent, balanced dataset (external split) and still meets
    Recall >= 0.85 and FPR < 0.15 with the threshold transferred from val (bootstrap CI).
H6  After re-selecting the threshold on 50% of the target-domain (external) data, the requirements are
    met on the other 50% (point estimates; bootstrap CI reported) - i.e. the domain shift is a threshold
    shift, not a ranking failure.

Run:  python -m src.experiments.hypotheses"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.contingency_tables import mcnemar

from src.config import MAX_FPR, REPORTS_DIR, TARGET_RECALL
from src.models.metrics import choose_threshold

EXP = REPORTS_DIR / "experiments"
ALPHA = 0.05


def paired_bootstrap_diff(y, s_a, s_b, metric, n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    y, s_a, s_b = map(np.asarray, (y, s_a, s_b))
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(metric(y[idx], s_b[idx]) - metric(y[idx], s_a[idx]))
    lo, hi = np.quantile(diffs, [ALPHA / 2, 1 - ALPHA / 2])
    return {"diff": float(metric(y, s_b) - metric(y, s_a)), "ci95": [float(lo), float(hi)],
            "p_value_one_sided": float(np.mean(np.asarray(diffs) <= 0))}


def h1_h5(final: dict, split: str, hid: str) -> dict:
    ci = final[split]["ci95"]
    ok = ci["recall"]["ci95"][0] >= TARGET_RECALL and ci["fpr"]["ci95"][1] < MAX_FPR
    return {"id": hid, "split": split, "criterion": "recall CI low >= 0.85 and FPR CI high < 0.15",
            "recall": ci["recall"], "fpr": ci["fpr"], "confirmed": bool(ok)}


def h2(features: pd.DataFrame) -> dict:
    tr = features[features.split == "train"]
    a = tr.loc[tr.is_disorder == 1, "first_person_sg_ratio"]
    b = tr.loc[tr.is_disorder == 0, "first_person_sg_ratio"]
    u, p = stats.mannwhitneyu(a, b, alternative="greater")
    rbc = 2 * u / (len(a) * len(b)) - 1  # rank-biserial correlation (effect size)
    return {"id": "H2", "test": "Mann-Whitney U (one-sided)", "U": float(u), "p_value": float(p),
            "effect_size_rank_biserial": float(rbc), "median_disorder": float(a.median()),
            "median_normal": float(b.median()), "mean_disorder": float(a.mean()), "mean_normal": float(b.mean()),
            "confirmed": bool(p < ALPHA)}


def h3(splits: dict) -> dict:
    from sklearn.base import clone

    from src.models.pipelines import text_only
    from src.models.train import X
    tuned = joblib.load(EXP / "tuned_logreg.joblib")
    with_num = tuned
    text_model = clone(tuned)
    text_model.steps[0] = ("features", text_only(clone(tuned.named_steps["features"].named_transformers_["tfidf"])))
    text_model.fit(X(splits["train"]), splits["train"]["is_disorder"])
    y = splits["test"]["is_disorder"].values
    s_text = text_model.predict_proba(X(splits["test"]))[:, 1]
    s_num = with_num.predict_proba(X(splits["test"]))[:, 1]
    pr = paired_bootstrap_diff(y, s_text, s_num, average_precision_score)
    roc = paired_bootstrap_diff(y, s_text, s_num, roc_auc_score)
    return {"id": "H3", "test": "paired bootstrap (1000) on test", "pr_auc_text_only": float(average_precision_score(y, s_text)),
            "pr_auc_text_plus_features": float(average_precision_score(y, s_num)), "delta_pr_auc": pr,
            "delta_roc_auc": roc, "confirmed": bool(pr["ci95"][0] > 0)}


def h4(tuning: dict) -> dict:
    test = pd.read_csv(EXP / "test_scores.csv")
    val = pd.read_csv(EXP / "val_scores.csv")
    nonlinear = max(("lightgbm", "mlp"), key=lambda n: tuning[n]["val"]["roc_auc"])
    linear = "logreg"
    y = test["is_disorder"].values
    preds = {}
    for n in (linear, nonlinear):
        thr = choose_threshold(val["y"], val[f"score_{n}"])["threshold"]
        preds[n] = (test[f"score_{n}"].values >= thr).astype(int)
    c_lin, c_non = preds[linear] == y, preds[nonlinear] == y
    table = [[int(np.sum(c_lin & c_non)), int(np.sum(c_lin & ~c_non))],
             [int(np.sum(~c_lin & c_non)), int(np.sum(~c_lin & ~c_non))]]
    res = mcnemar(table, exact=False, correction=True)
    return {"id": "H4", "test": "McNemar (chi2, continuity correction)", "linear": linear, "nonlinear": nonlinear,
            "contingency[lin_ok/non_ok]": table, "statistic": float(res.statistic), "p_value": float(res.pvalue),
            "errors_linear": int((~c_lin).sum()), "errors_nonlinear": int((~c_non).sum()),
            "confirmed": bool(res.pvalue < ALPHA and (~c_non).sum() < (~c_lin).sum())}


def run() -> dict:
    from src.db import get_engine
    from src.models.train import load_splits
    final = json.loads((EXP / "final.json").read_text())
    tuning = json.loads((EXP / "tuning.json").read_text())
    splits = load_splits()
    feats = pd.concat(splits.values())
    results = [h1_h5(final, "test", "H1"), h2(feats), h3(splits), h4(tuning), h1_h5(final, "external", "H5")]
    rc = final["external_recalibrated"]
    ci = rc["eval"]["ci95"]
    results.append({"id": "H6", "split": "external (50% calib / 50% eval)",
                    "criterion": "recall >= 0.85 and FPR < 0.15 on the evaluation half", "threshold": rc["operating_point"]["threshold"],
                    "recall": ci["recall"], "fpr": ci["fpr"],
                    "confirmed": bool(ci["recall"]["value"] >= TARGET_RECALL and ci["fpr"]["value"] < MAX_FPR)})
    out = {r["id"]: r for r in results}
    (REPORTS_DIR / "hypotheses.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out


if __name__ == "__main__":
    for k, v in run().items():
        print(k, "CONFIRMED" if v["confirmed"] else "REJECTED")
