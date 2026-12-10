"""Message format and routing rules shared by producer and consumer."""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone

from src.config import Settings
from src.models.routing import keyword_priority

DLQ_TOPIC = "anamnesis.dlq"
log = logging.getLogger("routing")


def route(text: str, settings: Settings, predictor=None) -> dict:
    """Choose the topic of an incoming text.

    With a model: priority if it sees a disorder signal and P(Suicidal) >= the threshold from the model card
    (see src.models.routing). Without a model, or if it fails, the keyword rule is used as a fallback,
    so intake never stops. Returns the decision with its method, so it can be audited."""
    decision = None
    if predictor is not None:
        try:
            decision = predictor.priority(text)
        except Exception as exc:  # keep accepting messages even if scoring fails
            log.warning("model routing failed, falling back to keywords: %s", exc)
    if decision is None:
        decision = {"priority": keyword_priority(text), "method": "keywords"}
    decision["topic"] = settings.topic_priority if decision["priority"] else settings.topic_standard
    return decision


def route_topic(text: str, settings: Settings, predictor=None) -> str:
    return route(text, settings, predictor)["topic"]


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
