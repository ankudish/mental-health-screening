"""Model registry in PostgreSQL (ml.model_registry): every trained model is registered, one is active.

Retraining flow (FR-10): new data -> `python -m src.etl_pipeline` -> `python -m src.models.train`
-> `python -m src.models.registry` (register + activate) -> `POST /model/reload` (hot swap in the API)."""
from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.config import get_settings
from src.models.predictor import ARTIFACT


def register(engine: Engine, model_dir: Path | None = None, activate: bool = True) -> str:
    model_dir = Path(model_dir or get_settings().model_dir)
    card = json.loads((model_dir / "model_card.json").read_text())
    version = f"{card['model_version']}+{card['artifacts'][ARTIFACT][:8]}"
    with engine.begin() as conn:
        if activate:
            conn.execute(text("UPDATE ml.model_registry SET is_active = FALSE WHERE is_active"))
        conn.execute(text("""
            INSERT INTO ml.model_registry (model_version, algorithm, threshold, metrics, artifact_path, is_active)
            VALUES (:v, :a, :t, CAST(:m AS JSONB), :p, :act)
            ON CONFLICT (model_version) DO UPDATE SET is_active = EXCLUDED.is_active, metrics = EXCLUDED.metrics"""),
            {"v": version, "a": card["algorithm"], "t": card["threshold"], "m": json.dumps(card["metrics"]),
             "p": str(model_dir / ARTIFACT), "act": activate})
    return version


def active_version(engine: Engine) -> str | None:
    with engine.connect() as conn:
        return conn.execute(text("SELECT model_version FROM ml.model_registry WHERE is_active LIMIT 1")).scalar()


if __name__ == "__main__":
    from src.db import get_engine
    print("registered and activated:", register(get_engine()))
