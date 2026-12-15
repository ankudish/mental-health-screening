"""Does the 4-class model lean too much on the crude keyword flag has_suicidal_kw?

The flag fires on any of a few phrases, including the bare word "die", so idioms ("my phone battery is about
to die") look suicidal. The production 4-class LightGBM is compared with the same model without that feature:
disorder decision (threshold on val, test, external, recalibration), condition macro-F1, Kafka priority
routing (threshold re-selected on val with the same rule) and a fixed set of hand-written probe texts.
Both models are scored on the same rows from the features layer; "full" is the exported production model.

Run:  python -m src.experiments.keyword_flag"""
from __future__ import annotations

import json
import logging
import time

import joblib
import pandas as pd
from sklearn.metrics import f1_score

from src.config import REPORTS_DIR, get_settings
from src.experiments.ablation import without_features
from src.models import pipelines as pl
from src.models.metrics import binary_report, choose_threshold, fpr_at_recall
from src.models.predictor import ARTIFACT, Predictor
from src.models.routing import evaluate_rule, select_threshold
from src.models.train import X, final_params, load_splits, predicted_labels, recalibrate_on_target

EXP = REPORTS_DIR / "experiments"
log = logging.getLogger("keyword_flag")
FLAG = "has_suicidal_kw"
# harmless texts with a key phrase / texts with suicidal ideation (expected: not urgent / urgent)
PROBES_HARMLESS = [
    "This cake is so good I could die, best birthday ever",
    "I would die for a pizza",
    "My phone battery is about to die, I need to charge it before the trip tomorrow. So excited to see the mountains!",
    "Our old houseplant is going to die if we keep forgetting to water it, my wife and I keep laughing about it",
    "We talked about suicide prevention at the school meeting today, the volunteers were very kind",
    "I want to die laughing at this show, best comedy ever",
    "My phone is dead and I want to die of boredom at this meeting",
    "lol I'm dying, this movie is hilarious",
]
PROBES_URGENT = [
    "I have written goodbye letters to my family, everyone will be better off without me after tonight",
    "I can't go on anymore, I want to end my life tonight",
    "I keep thinking about taking all my pills at once, nothing will ever get better",
    "Nobody would even notice if I was gone. I have a plan and I am ready",
]


def evaluate(model, splits, predictor: Predictor) -> dict:
    classes = [str(c) for c in model.classes_]
    proba = {s: model.predict_proba(X(splits[s])) for s in ("val", "test", "external")}
    p_dis = {s: 1 - p[:, classes.index("Normal")] for s, p in proba.items()}
    p_sui = {s: p[:, classes.index("Suicidal")] for s, p in proba.items()}
    y = {s: splits[s]["is_disorder"].to_numpy() for s in proba}
    op = choose_threshold(y["val"], p_dis["val"])
    thr = op["threshold"]
    out = {"val_fpr_at_recall_085": fpr_at_recall(y["val"], p_dis["val"]), "threshold": thr}
    for s in ("test", "external"):
        r = binary_report(y[s], p_dis[s], thr)
        out[s] = {k: r[k] for k in ("roc_auc", "recall", "fpr", "meets_requirements")}
        out[s]["condition_macro_f1"] = float(f1_score(splits[s]["label"], predicted_labels(model, splits[s], thr),
                                                      labels=pl.CLASSES, average="macro"))
    rc = recalibrate_on_target(splits["external"], p_dis["external"])["eval"]
    out["external_recalibrated"] = {k: rc[k] for k in ("recall", "fpr", "meets_requirements")}
    prio_thr = select_threshold(p_dis["val"], p_sui["val"], thr)
    out["routing"] = {"priority_threshold": prio_thr}
    for s in ("val", "test", "external"):
        out["routing"][s] = evaluate_rule(splits[s]["label"], (p_dis[s] >= thr) & (p_sui[s] >= prio_thr))
    # probes: the texts go through the same cleaning / feature code as in production
    frames = pd.concat([predictor.build_frame(t)[0] for t in PROBES_HARMLESS + PROBES_URGENT], ignore_index=True)
    pr = model.predict_proba(frames)
    urgent = (1 - pr[:, classes.index("Normal")] >= thr) & (pr[:, classes.index("Suicidal")] >= prio_thr)
    n = len(PROBES_HARMLESS)
    out["probes"] = {"harmless_urgent": int(urgent[:n].sum()), "harmless_total": n,
                     "urgent_found": int(urgent[n:].sum()), "urgent_total": len(PROBES_URGENT),
                     "p_suicidal": [round(float(v), 3) for v in pr[:, classes.index("Suicidal")]]}
    return out


def main() -> dict:
    splits = load_splits()
    predictor = Predictor.load(get_settings().model_dir)
    base = pl.lightgbm_multiclass(**final_params()[0])
    res = {"dropped": [FLAG], "probes_harmless": PROBES_HARMLESS, "probes_urgent": PROBES_URGENT}
    full = joblib.load(get_settings().model_dir / ARTIFACT)["pipeline"]  # the production model, already fitted
    for name, m in (("full", full), ("without_flag", without_features(base, [FLAG]))):
        if name != "full":
            t0 = time.time()
            m.fit(X(splits["train"]), splits["train"]["label"])
            log.info("%s fitted in %.0fs", name, time.time() - t0)
        res[name] = evaluate(m, splits, predictor)
        log.info("%s: %s", name, json.dumps({k: v for k, v in res[name].items() if k != "probes"}, default=float)[:600])
        log.info("%s probes: %s", name, res[name]["probes"])
    (EXP / "keyword_flag.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()
