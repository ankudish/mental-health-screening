"""Priority routing of incoming anamnesis texts (Kafka topic priority / standard) by the model.

Rule: a text goes to the priority topic when the model sees a disorder signal (disorder probability >= the
model threshold) AND the condition head gives P(Suicidal) >= `priority_threshold`.

The threshold is selected on the validation split only: the highest recall of Suicidal texts such that at most
MAX_PRIORITY_SHARE of all traffic lands in the priority topic (a queue where everything is urgent is useless).
It is stored in model_card.json ("routing") together with the test / external results and the old keyword rule
for comparison, and has to be re-selected after every retraining (src.models.train does this).

Fallback: if no model is loaded, the keyword rule (has_suicidal_kw) is used, so intake never stops.

Run for the current model (updates model_card.json and reports/routing.json, no retraining):
    python -m src.models.routing
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src.features.text_features import compute_features

log = logging.getLogger("routing")

MAX_PRIORITY_SHARE = 0.30          # at most 30 % of the traffic may be routed as urgent (selected on val)
DEFAULT_PRIORITY_THRESHOLD = 0.30  # used only if the model card has no "routing" section
GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


def keyword_priority(text: str) -> bool:
    """Old rule, kept as fallback: one of a few hand-written suicidal phrases is present."""
    return bool(compute_features(text, text.lower())["has_suicidal_kw"])


def score_frame(predictor, texts) -> pd.DataFrame:
    """Disorder probability and P(Suicidal) of many texts at once (batch inference)."""
    frames = pd.concat([predictor.build_frame(t)[0] for t in texts], ignore_index=True)
    out = pd.DataFrame({"p_disorder": predictor.pipeline.predict_proba(frames)[:, 1]})
    cond = predictor.condition["pipeline"]
    out["p_suicidal"] = cond.predict_proba(frames)[:, list(cond.classes_).index("Suicidal")]
    return out


def evaluate_rule(labels: pd.Series, priority: np.ndarray) -> dict:
    labels, priority = pd.Series(labels).reset_index(drop=True), np.asarray(priority, dtype=bool)
    suicidal = (labels == "Suicidal").to_numpy()
    return {"recall_suicidal": round(float(priority[suicidal].mean()), 4) if suicidal.any() else None,
            "precision_suicidal": round(float(suicidal[priority].mean()), 4) if priority.any() else None,
            "priority_share": round(float(priority.mean()), 4),
            "normal_in_priority": round(float((labels[priority] == "Normal").mean()), 4) if priority.any() else None}


def select_threshold(p_disorder, p_suicidal, disorder_threshold: float,
                     max_share: float = MAX_PRIORITY_SHARE) -> float:
    """Lowest grid threshold (= highest recall) whose priority share does not exceed max_share."""
    is_dis = np.asarray(p_disorder) >= disorder_threshold
    for t in GRID:
        if (is_dis & (np.asarray(p_suicidal) >= t)).mean() <= max_share:
            return float(t)
    return float(GRID[-1])


def build_routing_card(predictor, splits: dict[str, pd.DataFrame], text_column: str = "text") -> dict:
    """Select the threshold on val and report val / test / external next to the keyword rule."""
    scored = {s: score_frame(predictor, df[text_column]) for s, df in splits.items()}
    val = scored["val"]
    thr = select_threshold(val.p_disorder, val.p_suicidal, predictor.threshold)
    card = {"rule": "priority if p_disorder >= model threshold and P(Suicidal) >= priority_threshold",
            "priority_threshold": thr, "selected_on": "val", "max_priority_share": MAX_PRIORITY_SHARE,
            "fallback": "keywords (has_suicidal_kw) when no model is loaded", "eval": {}}
    for s, df in splits.items():
        sc = scored[s]
        model_rule = (sc.p_disorder >= predictor.threshold) & (sc.p_suicidal >= thr)
        keywords = np.array([keyword_priority(t) for t in df[text_column]])
        card["eval"][s] = {"model": evaluate_rule(df["label"], model_rule.to_numpy()),
                           "keywords": evaluate_rule(df["label"], keywords)}
    return card


def load_texts(engine) -> dict[str, pd.DataFrame]:
    """Original texts (as they arrive at intake, not text_clean) with labels for val / test / external."""
    from sqlalchemy import text
    df = pd.read_sql(text("""SELECT c.text, c.label, f.split FROM features.post_features f
                             JOIN cleaned.posts c USING (post_id) WHERE f.split IN ('val', 'test', 'external')
                             ORDER BY c.post_id"""), engine)
    return {s: g.reset_index(drop=True) for s, g in df.groupby("split")}


def main() -> dict:
    from src.config import REPORTS_DIR, get_settings
    from src.db import get_engine
    from src.models.predictor import Predictor

    settings = get_settings()
    predictor = Predictor.load(settings.model_dir)
    routing = build_routing_card(predictor, load_texts(get_engine()))
    card_path = settings.model_dir / "model_card.json"
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["routing"] = routing
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "routing.json").write_text(json.dumps(routing, indent=2), encoding="utf-8")
    return routing


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    res = main()
    print(f"priority_threshold = {res['priority_threshold']} (selected on val, max share {res['max_priority_share']})")
    for split, ev in res["eval"].items():
        for rule, m in ev.items():
            print(f"{split:<9} {rule:<9} recall(Suicidal)={m['recall_suicidal']}  precision={m['precision_suicidal']}"
                  f"  share={m['priority_share']}")
