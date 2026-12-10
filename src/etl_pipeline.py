"""ETL pipeline:  CSV -> RAW -> CLEANED -> ENRICHED -> FEATURES -> feature store (PG + Redis).

Run:  python -m src.etl_pipeline [--skip-online]
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.config import DATA_DIR, REPORTS_DIR
from src.data.cleaning import clean_dataframe, remove_cross_dataset_leakage
from src.data.load_raw import load_raw, read_raw
from src.db import SQL_DIR, get_engine, run_sql_file
from src.feature_store import offline
from src.feature_store.online import OnlineFeatureStore
from src.features.build import ENRICHED_FEATURES, enrich_frame

log = logging.getLogger("etl")


def init_schema(engine: Engine) -> None:
    run_sql_file(SQL_DIR / "schema.sql", engine)
    run_sql_file(SQL_DIR / "layers.sql", engine)


def build_cleaned(engine: Engine) -> dict:
    raw = read_raw(engine)
    cleaned, report = clean_dataframe(raw)
    cleaned, n_leak = remove_cross_dataset_leakage(cleaned)
    report["dropped_train_rows_leaking_into_external_test"] = n_leak
    report["output_rows"] = int(len(cleaned))
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE cleaned.posts CASCADE"))
    cleaned.to_sql("_staging_cleaned", engine, schema="cleaned", if_exists="replace", index=False,
                   method="multi", chunksize=2000)
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO cleaned.posts (post_id, dataset, text, text_clean, label, is_disorder,
                                       n_duplicates, was_truncated, event_ts)
            SELECT post_id, dataset, text, text_clean, label, is_disorder, n_duplicates, was_truncated,
                   cleaned.synthetic_event_ts(post_id)
            FROM cleaned._staging_cleaned"""))
        conn.execute(text("DROP TABLE cleaned._staging_cleaned"))
    return report


def build_enriched(engine: Engine) -> int:
    df = pd.read_sql("SELECT post_id, text, text_clean FROM cleaned.posts ORDER BY post_id", engine)
    enr = enrich_frame(df)
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE enriched.posts CASCADE"))
    enr.to_sql("posts", engine, schema="enriched", if_exists="append", index=False,
               method="multi", chunksize=2000)
    return len(enr)


def build_features(engine: Engine) -> int:
    with engine.begin() as conn:
        return int(conn.execute(text("SELECT features.build_post_features()")).scalar())


def export_samples(engine: Engine, n: int = 200) -> None:
    df = pd.read_sql(f"SELECT * FROM features.post_features ORDER BY md5(post_id::text) LIMIT {n}", engine)
    # built_at is a run timestamp: without it the sample changes only when the data itself changes
    df = df.drop(columns=["built_at"], errors="ignore")
    (DATA_DIR / "samples").mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_DIR / "samples" / "post_features_sample.csv", index=False)


def run(skip_online: bool = False) -> dict:
    engine = get_engine()
    t0 = time.time()
    summary: dict = {}
    init_schema(engine)
    summary["raw_rows"] = load_raw(engine)
    log.info("raw loaded: %s", summary["raw_rows"])
    summary["cleaning"] = build_cleaned(engine)
    log.info("cleaned: %s", summary["cleaning"])
    summary["enriched_rows"] = build_enriched(engine)
    summary["features_rows"] = build_features(engine)
    bf = offline.backfill(engine)
    summary["feature_store_backfill_rows"] = int(bf["rows_written"].sum())
    if not skip_online:
        store = OnlineFeatureStore()
        if store.ping():
            summary["redis_materialized"] = offline.materialize_online(engine, store)
        else:
            log.warning("Redis is not reachable - online materialisation skipped")
    export_samples(engine)
    with engine.connect() as conn:
        summary["layer_counts"] = dict(conn.execute(text("SELECT layer, n FROM monitoring.v_layer_counts")).fetchall())
        summary["split_balance"] = [dict(r._mapping) for r in conn.execute(
            text("SELECT split, label, n, pct::float FROM features.v_split_balance"))]
    summary["enriched_features"] = ENRICHED_FEATURES
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "etl_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-online", action="store_true")
    res = run(skip_online=ap.parse_args().skip_online)
    print(json.dumps({k: res[k] for k in ("raw_rows", "cleaning", "layer_counts", "elapsed_sec")}, indent=2))
