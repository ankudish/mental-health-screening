"""Online feature store on Redis: one hash per entity  ->  fs:text_features:<entity_id>."""
from __future__ import annotations

from typing import Iterable, Mapping

import redis

from src.config import get_settings

FEATURE_VIEW = "text_features"
TTL_SECONDS = 60 * 60 * 24 * 30


def _key(entity_id: int | str, view: str = FEATURE_VIEW) -> str:
    return f"fs:{view}:{entity_id}"


class OnlineFeatureStore:
    def __init__(self, client: "redis.Redis | None" = None, view: str = FEATURE_VIEW):
        self.client = client or redis.Redis.from_url(get_settings().redis_url, decode_responses=True)
        self.view = view

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except redis.RedisError:
            return False

    def write(self, entity_id: int | str, features: Mapping[str, float], event_ts: str | None = None) -> None:
        mapping = {k: float(v) for k, v in features.items()}
        if event_ts:
            mapping["_event_ts"] = event_ts
        key = _key(entity_id, self.view)
        pipe = self.client.pipeline()
        pipe.hset(key, mapping=mapping)
        pipe.expire(key, TTL_SECONDS)
        pipe.execute()

    def write_batch(self, rows: Iterable[Mapping], id_field: str = "entity_id", ts_field: str = "event_ts",
                    batch_size: int = 1000) -> int:
        n = 0
        pipe = self.client.pipeline(transaction=False)
        for row in rows:
            feats = {k: float(v) for k, v in row.items() if k not in (id_field, ts_field) and v is not None}
            if row.get(ts_field) is not None:
                feats["_event_ts"] = str(row[ts_field])
            key = _key(row[id_field], self.view)
            pipe.hset(key, mapping=feats)
            pipe.expire(key, TTL_SECONDS)
            n += 1
            if n % batch_size == 0:
                pipe.execute()
        pipe.execute()
        return n

    def get(self, entity_id: int | str) -> dict[str, float] | None:
        raw = self.client.hgetall(_key(entity_id, self.view))
        if not raw:
            return None
        return {k: (v if k.startswith("_") else float(v)) for k, v in raw.items()}

    def get_many(self, entity_ids: Iterable[int | str]) -> dict[str, dict | None]:
        ids = list(entity_ids)
        pipe = self.client.pipeline(transaction=False)
        for e in ids:
            pipe.hgetall(_key(e, self.view))
        out = {}
        for e, raw in zip(ids, pipe.execute()):
            out[str(e)] = {k: (v if k.startswith("_") else float(v)) for k, v in raw.items()} if raw else None
        return out
