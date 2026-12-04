"""Writes predictions to ml.predictions (shared by API and Kafka consumer)."""
from __future__ import annotations

import json
from typing import Iterable, Mapping

from sqlalchemy import text
from sqlalchemy.engine import Engine

INSERT_SQL = text("""
    INSERT INTO ml.predictions (message_key, entity_id, source, model_version, disorder_proba,
        is_disorder_pred, predicted_label, true_label, latency_ms, kafka_topic, kafka_partition,
        kafka_offset, consumer_id, features)
    VALUES (:message_key, :entity_id, :source, :model_version, :disorder_proba, :is_disorder_pred,
        :predicted_label, :true_label, :latency_ms, :kafka_topic, :kafka_partition, :kafka_offset,
        :consumer_id, CAST(:features AS JSONB))
    ON CONFLICT (message_key) DO NOTHING""")

_DEFAULTS = {"message_key": None, "entity_id": None, "true_label": None, "kafka_topic": None,
             "kafka_partition": None, "kafka_offset": None, "consumer_id": None, "features": None,
             "predicted_label": None, "latency_ms": None}


class PredictionWriter:
    def __init__(self, engine: Engine):
        self.engine = engine

    def write_many(self, rows: Iterable[Mapping]) -> int:
        """Insert all rows in ONE transaction (all-or-nothing). Returns number of rows sent."""
        payload = []
        for r in rows:
            row = {**_DEFAULTS, **r}
            if isinstance(row["features"], dict):
                row["features"] = json.dumps(row["features"])
            payload.append(row)
        if not payload:
            return 0
        with self.engine.begin() as conn:
            conn.execute(INSERT_SQL, payload)
        return len(payload)
