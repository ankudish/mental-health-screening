"""PostgreSQL helpers (SQLAlchemy engine + running SQL files)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.config import PROJECT_ROOT, get_settings

SQL_DIR = PROJECT_ROOT / "sql"


@lru_cache(maxsize=4)
def get_engine(dsn: str | None = None) -> Engine:
    return create_engine(dsn or get_settings().pg_dsn, pool_pre_ping=True, future=True)


def run_sql_file(path: str | Path, engine: Engine | None = None) -> None:
    """Execute a .sql file (may contain several statements and $$-functions)."""
    engine = engine or get_engine()
    sql = Path(path).read_text(encoding="utf-8")
    raw = engine.raw_connection()
    try:
        with raw.cursor() as cur:
            cur.execute(sql)
        raw.commit()
    finally:
        raw.close()


def scalar(query: str, **params):
    with get_engine().connect() as conn:
        return conn.execute(text(query), params).scalar()
