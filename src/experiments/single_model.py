"""Can ONE 4-class model replace the two-model design?

The best 4-class model from condition_compare (LightGBM, multiclass) is refitted on train; its disorder
score is P(disorder) = 1 - P(Normal). That score goes through exactly the same procedure as the binary
model: FPR@Recall0.85 on val, threshold chosen on val with the same rule, one evaluation on test and
external with bootstrap CIs, and the same 50/50 recalibration on external. The binary LightGBM scores are
read from reports/experiments/*_scores.csv (column score_lightgbm: the tuned binary LightGBM, the production
model of the 1.x two-model design), and a paired bootstrap compares the two scores on the same rows.
This experiment is why 2.x serves one 4-class model.

Run:  python -m src.experiments.single_model"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src.config import REPORTS_DIR
from src.experiments.condition_compare import LABELS, lightgbm
from src.experiments.hypotheses import paired_bootstrap_diff
from src.models import evaluation as ev
from src.models.metrics import binary_report, choose_threshold, fpr_at_recall
from src.models.train import X, load_splits, recalibrate_on_target

EXP = REPORTS_DIR / "experiments"
log = logging.getLogger("single_model")


def binary_scores(splits) -> dict[str, np.ndarray]:
    """Scores of the tuned binary LightGBM, aligned to the rows of each split."""
    out = {}
    val = pd.read_csv(EXP / "val_scores.csv")
    assert len(val) == len(splits["val"]) and (val["y"].values == splits["val"]["is_disorder"].values).all()
    out["val"] = val["score_lightgbm"].to_numpy()
    for s in ("test", "external"):
        df = pd.read_csv(EXP / f"{s}_scores.csv")[["post_id", "score_lightgbm"]]
        out[s] = splits[s][["post_id"]].merge(df, on="post_id", how="left")["score_lightgbm"].to_numpy()
        assert not np.isnan(out[s]).any()
    return out


def main() -> dict:
    cfg = json.loads((EXP / "condition_compare.json").read_text())["results"]["lightgbm"]["best_params"]
    splits = load_splits()
    t0 = time.time()
    model = lightgbm(cfg["n_estimators"], cfg["learning_rate"], cfg["num_leaves"])
    model.fit(X(splits["train"]), splits["train"]["label"])
    log.info("multiclass LightGBM fitted in %.0fs", time.time() - t0)
    normal = list(model.classes_).index("Normal")
    single = {s: 1 - model.predict_proba(X(splits[s]))[:, normal] for s in ("val", "test", "external")}
    binary = binary_scores(splits)
    y = {s: splits[s]["is_disorder"].to_numpy() for s in single}

    res = {"single_model": {"algorithm": "LightGBM multiclass", "params": cfg,
                            "score": "P(disorder) = 1 - P(Normal)"}}
    for name, sc in (("single", single), ("binary", binary)):
        r = {"val": {"roc_auc": roc_auc_score(y["val"], sc["val"]),
                     "pr_auc": average_precision_score(y["val"], sc["val"]),
                     "fpr_at_recall_085": fpr_at_recall(y["val"], sc["val"])}}
        op = choose_threshold(y["val"], sc["val"])
        r["operating_point"] = op
        for s in ("test", "external"):
            r[s] = binary_report(y[s], sc[s], op["threshold"])
            r[s]["ci95"] = ev.confidence_intervals(y[s], sc[s], op["threshold"])
        rc = recalibrate_on_target(splits["external"], sc["external"])
        r["external_recalibrated"] = {"threshold": rc["operating_point"]["threshold"], **rc["eval"]}
        res[name] = r
    res["single_vs_binary"] = {s: {m: paired_bootstrap_diff(y[s], binary[s], single[s], f)
                                   for m, f in (("roc_auc", roc_auc_score), ("pr_auc", average_precision_score))}
                               for s in ("val", "test", "external")}
    # the same model also gives the condition; macro-F1 from its argmax (sanity check vs condition_compare)
    res["single_model"]["macro_f1"] = {s: float(f1_score(splits[s]["label"], model.predict(X(splits[s])),
                                                         labels=LABELS, average="macro"))
                                       for s in ("test", "external")}
    (EXP / "single_model.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    r = main()
    for name in ("binary", "single"):
        v, t, e, rc = r[name]["val"], r[name]["test"], r[name]["external"], r[name]["external_recalibrated"]
        print(f"{name:6s} val AUC {v['roc_auc']:.4f} FPR@R.85 {v['fpr_at_recall_085']:.4f} | thr "
              f"{r[name]['operating_point']['threshold']:.4f} | test R {t['recall']:.3f} FPR {t['fpr']:.3f} "
              f"AUC {t['roc_auc']:.4f} | ext R {e['recall']:.3f} FPR {e['fpr']:.3f} AUC {e['roc_auc']:.4f} | "
              f"recal R {rc['recall']:.3f} FPR {rc['fpr']:.3f}")
    print("single - binary:", json.dumps(r["single_vs_binary"], indent=1))
