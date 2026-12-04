"""Load source CSV files into the RAW layer (raw.mental_health_posts) unchanged."""
from __future__ import annotations

import hashlib
import logging

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.config import RAW_DIR, RAW_FILES

log = logging.getLogger(__name__)


def read_source(dataset: str) -> pd.DataFrame:
    path = RAW_DIR / RAW_FILES[dataset]
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    if "Unique_ID" in df.columns:
        ids = df["Unique_ID"].fillna("").str.replace(r"\.0$", "", regex=True)
        ids = ids.where(ids != "", pd.Series(range(len(df))).astype(str).radd("row_"))
    else:
        ids = pd.Series(range(len(df))).astype(str)
    out = pd.DataFrame({
        "dataset": dataset,
        "source_file": path.name,
        "source_row_id": ids.values,
        "text": df["text"].values,
        "status": df["status"].values,
    })
    out["row_hash"] = [
        hashlib.md5(f"{t}|{s}".encode("utf-8")).hexdigest() for t, s in zip(out["text"], out["status"])
    ]
    # duplicated ids inside a file would break the natural key -> make them unique
    dup = out.duplicated("source_row_id", keep=False)
    if dup.any():
        out.loc[dup, "source_row_id"] = out.loc[dup, "source_row_id"] + "_" + out.index[dup].astype(str)
    return out


def load_raw(engine: Engine, datasets: tuple[str, ...] = tuple(RAW_FILES)) -> dict[str, int]:
    """Full refresh of the raw layer (and, through FK cascade, of all derived layers)."""
    counts = {}
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE raw.mental_health_posts RESTART IDENTITY CASCADE"))
    for ds in datasets:
        df = read_source(ds)
        df.to_sql("mental_health_posts", engine, schema="raw", if_exists="append", index=False,
                  method="multi", chunksize=2000)
        counts[ds] = len(df)
        log.info("raw: loaded %s rows from %s", len(df), ds)
    return counts


def read_raw(engine: Engine) -> pd.DataFrame:
    return pd.read_sql("SELECT raw_id, dataset, text, status FROM raw.mental_health_posts ORDER BY raw_id", engine)
