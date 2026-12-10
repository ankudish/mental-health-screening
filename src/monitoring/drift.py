"""Data / prediction drift monitoring with the Population Stability Index (PSI).

Reference = training split of the features layer; current = features of recent production
predictions (ml.predictions.features). Results go to monitoring.drift_reports and
reports/drift_report.json (used by the PDF report).
PSI < 0.1 ok, 0.1-0.25 warning, > 0.25 alert.

Run:  python -m src.monitoring.drift [--hours 24]"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.config import REPORTS_DIR
from src.db import get_engine
from src.features.build import MODEL_NUMERIC_FEATURES

log = logging.getLogger("drift")
WARN, ALERT = 0.1, 0.25


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    values = np.unique(reference)
    if len(values) <= bins:  # discrete feature (e.g. a 0/1 flag): quantile bins collapse, compare value shares
        ref = np.array([(reference == v).mean() for v in values] + [0.0])
        cur = np.array([(current == v).mean() for v in values] + [0.0])
        cur[-1] = 1.0 - cur[:-1].sum()  # values never seen in training
        ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
        return float(np.sum((cur - ref) * np.log(cur / ref)))
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / max(1, len(current))
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def status_of(value: float) -> str:
    return "alert" if value > ALERT else ("warning" if value > WARN else "ok")


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, features=MODEL_NUMERIC_FEATURES) -> pd.DataFrame:
    rows = []
    for f in features:
        if f in reference and f in current and len(current):
            v = psi(reference[f].values, current[f].values)
            rows.append({"feature": f, "psi": round(v, 4), "status": status_of(v),
                         "reference_n": len(reference), "current_n": len(current)})
    return pd.DataFrame(rows)


def load_current(engine, hours: int) -> pd.DataFrame:
    df = pd.read_sql(text("SELECT features FROM ml.predictions WHERE created_at > now() - make_interval(hours => :h) "
                          "AND features IS NOT NULL"), engine, params={"h": hours})
    if df.empty:
        return pd.DataFrame()
    return pd.DataFrame([f if isinstance(f, dict) else json.loads(f) for f in df["features"]])


def run(hours: int = 24) -> pd.DataFrame:
    engine = get_engine()
    cols = ", ".join(MODEL_NUMERIC_FEATURES)
    ref = pd.read_sql(f"SELECT {cols} FROM features.post_features WHERE split = 'train'", engine)
    cur = load_current(engine, hours)
    if cur.empty:
        log.warning("no recent predictions - using the external split as the current window (demo mode)")
        cur = pd.read_sql(f"SELECT {cols} FROM features.post_features WHERE split = 'external'", engine)
    rep = drift_report(ref, cur)
    rep.to_sql("drift_reports", engine, schema="monitoring", if_exists="append", index=False)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "drift_report.json").write_text(json.dumps(
        rep[["feature", "psi", "status", "current_n"]].to_dict(orient="records"), indent=1), encoding="utf-8")
    return rep


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(); ap.add_argument("--hours", type=int, default=24)
    print(run(ap.parse_args().hours).to_string(index=False))
