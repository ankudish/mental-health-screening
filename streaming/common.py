"""Message format and routing rules shared by producer and consumer."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from src.config import Settings
from src.features.text_features import compute_features

DLQ_TOPIC = "anamnesis.dlq"


def route_topic(text: str, settings: Settings) -> str:
    """Content-based routing: texts with suicidal key phrases go to the priority topic,
    which consumers read with priority and which can be scaled separately."""
    return settings.topic_priority if compute_features(text, text.lower())["has_suicidal_kw"] else settings.topic_standard


def make_message(entity_id: int | str, text: str, source: str = "db_replay", true_label: str | None = None) -> dict:
    return {"message_id": str(uuid.uuid4()), "entity_id": entity_id, "text": text, "source": source,
            "true_label": true_label, "sent_at": datetime.now(timezone.utc).isoformat()}


def encode(msg: dict) -> bytes:
    return json.dumps(msg, ensure_ascii=False).encode("utf-8")


def decode(raw: bytes) -> dict:
    msg = json.loads(raw.decode("utf-8"))
    if not isinstance(msg, dict) or not isinstance(msg.get("text"), str) or not msg["text"].strip():
        raise ValueError("message must be a JSON object with a non-empty 'text'")
    return msg
