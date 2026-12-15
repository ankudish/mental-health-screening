"""Feature ablation: does the final model rely on a feature that mostly encodes the *source* of a text?

Both models are re-fitted from the production pipeline (4-class LightGBM, disorder score 1 - P(Normal)) with
identical hyper-parameters; the only
difference is that the ablated one does not see the dropped numeric feature(s). Each model gets its own
operating threshold on val (same rule as the final model), then is scored on test and external.
The paired bootstrap gives a 95% CI of the metric difference (ablated - full) on the same rows.

Run:  python -m src.experiments.ablation [--drop upper_ratio ...]"""
from __future__ import annotations

import argparse
import json
import logging

from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import REPORTS_DIR
from src.models import pipelines as pl
from src.experiments.hypotheses import paired_bootstrap_diff
from src.models import evaluation as ev
from src.models.train import X, evaluate_on, load_splits, recalibrate_on_target, scores_of

EXP = REPORTS_DIR / "experiments"
log = logging.getLogger("ablation")


def without_features(pipeline, drop: list[str]):
    """Clone the pipeline; its ColumnTransformer's numeric block no longer lists the dropped columns."""
    p = clone(pipeline)
    ct = p.named_steps["features"]
    ct.transformers = [(n, t, [c for c in cols if c not in drop] if n == "num" else cols)
                       for n, t, cols in ct.transformers]
    return p


def summary(model, splits) -> tuple[dict, dict]:
    res = evaluate_on(model, splits, names=("val", "test", "external"))
    thr = res["operating_point"]["threshold"]
    scores = {s: scores_of(model, splits[s]) for s in ("test", "external")}
    out = {"threshold": thr}
    for s in ("val", "test", "external"):
        out[s] = {k: res[s][k] for k in ("roc_auc", "pr_auc", "recall", "fpr", "fp", "fn", "meets_requirements")}
        out[s]["fpr_at_recall_0.85"] = res[s]["fpr_at_recall_0.85"]
    for s in ("test", "external"):
        out[s]["ci95"] = ev.confidence_intervals(splits[s]["is_disorder"].values, scores[s], thr)
    rc = recalibrate_on_target(splits["external"], scores["external"])["eval"]
    out["external_recalibrated"] = {k: rc[k] for k in ("recall", "fpr", "meets_requirements")}
    return out, scores


def run(drop: list[str]) -> dict:
    splits = load_splits()
    from src.models.train import final_params
    base = pl.lightgbm_multiclass(**final_params()[0])
    y_train = splits["train"]["label"]
    models = {"full": clone(base), "ablated": without_features(base, drop)}
    results, scores = {}, {}
    for name, m in models.items():
        m.fit(X(splits["train"]), y_train)
        results[name], scores[name] = summary(m, splits)
        log.info("%s: %s", name, {s: (round(results[name][s]["recall"], 4), round(results[name][s]["fpr"], 4))
                                  for s in ("val", "test", "external")})
    diffs = {}
    for s in ("test", "external"):
        y = splits[s]["is_disorder"].values
        diffs[s] = {"roc_auc": paired_bootstrap_diff(y, scores["full"][s], scores["ablated"][s], roc_auc_score),
                    "pr_auc": paired_bootstrap_diff(y, scores["full"][s], scores["ablated"][s],
                                                    average_precision_score)}
    out = {"dropped": drop, "model": "LightGBM 4-class (production params, refit on train)", **results,
           "diff_ablated_minus_full": diffs}
    path = EXP / f"ablation_{'_'.join(drop)}.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    log.info("written %s", path)
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    a = argparse.ArgumentParser()
    a.add_argument("--drop", nargs="+", default=["upper_ratio"])
    run(a.parse_args().drop)


if __name__ == "__main__":
    main()
