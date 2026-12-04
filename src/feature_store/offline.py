"""Offline feature store (PostgreSQL) + materialisation into the online store (Redis)."""
from __future__ import annotations

import logging

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.feature_store.online import OnlineFeatureStore

log = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "log_n_words", "first_person_sg_ratio", "negation_ratio", "absolutist_ratio",
    "neg_emotion_ratio", "pos_emotion_ratio", "has_suicidal_kw",
    "lex_depression", "lex_anxiety", "lex_suicidal",
]


def backfill(engine: Engine, start: str = "2024-01-01", end: str = "2025-01-01") -> pd.DataFrame:
    """Fill historical feature values month by month via the SQL function."""
    with engine.begin() as conn:
        rows = conn.execute(text("SELECT * FROM feature_store.backfill_range_monthly(:s, :e)"),
                            {"s": start, "e": end}).fetchall()
    return pd.DataFrame(rows, columns=["month_start", "rows_written"])


def latest_features(engine: Engine, entity_ids: list[int] | None = None) -> pd.DataFrame:
    cols = ", ".join(FEATURE_COLUMNS)
    where = "WHERE entity_id = ANY(:ids)" if entity_ids else ""
    q = f"""SELECT DISTINCT ON (entity_id) entity_id, event_ts, {cols}
            FROM feature_store.text_features_offline {where}
            ORDER BY entity_id, event_ts DESC"""
    return pd.read_sql(text(q), engine, params={"ids": entity_ids} if entity_ids else None)


def get_historical_features(engine: Engine, entity_df: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time correct join: for every (entity_id, as_of) take the latest values <= as_of."""
    cols = ", ".join(f"f.{c}" for c in FEATURE_COLUMNS)
    with engine.begin() as conn:
        conn.execute(text("CREATE TEMP TABLE _entities(entity_id BIGINT, as_of TIMESTAMPTZ) ON COMMIT DROP"))
        conn.execute(text("INSERT INTO _entities VALUES (:entity_id, :as_of)"),
                     entity_df[["entity_id", "as_of"]].to_dict("records"))
        res = conn.execute(text(f"""
            SELECT e.entity_id, e.as_of, f.event_ts, {cols}
            FROM _entities e
            LEFT JOIN LATERAL (
                SELECT * FROM feature_store.text_features_offline t
                WHERE t.entity_id = e.entity_id AND t.event_ts <= e.as_of
                ORDER BY t.event_ts DESC LIMIT 1) f ON TRUE"""))
        return pd.DataFrame(res.fetchall(), columns=list(res.keys()))


def materialize_online(engine: Engine, store: OnlineFeatureStore | None = None) -> int:
    """Copy the latest offline feature values of every entity into Redis."""
    store = store or OnlineFeatureStore()
    df = latest_features(engine)
    df["event_ts"] = df["event_ts"].astype(str)
    n = store.write_batch(df.to_dict("records"))
    with engine.begin() as conn:
        conn.execute(text("""INSERT INTO feature_store.materialization_log
                             (feature_view, rows_written, target) VALUES ('text_features', :n, 'redis')"""),
                     {"n": n})
    log.info("materialized %s entities into Redis", n)
    return n
