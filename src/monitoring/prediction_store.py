"""Writes predictions to ml.predictions (shared by API and Kafka consumer)."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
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


def pseudonymize(patient_id: int | str | None) -> int | None:
    """Irreversible pseudonym of a patient id (63-bit HMAC-SHA256 with PSEUDONYM_SALT).
    Used by both the API and the Kafka consumer, so the real id never reaches the DB."""
    if patient_id is None or str(patient_id).strip() == "":
        return None
    salt = os.getenv("PSEUDONYM_SALT", "change-me").encode()
    digest = hmac.new(salt, str(patient_id).strip().encode(), hashlib.sha256).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFF_FFFF_FFFF_FFFF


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
