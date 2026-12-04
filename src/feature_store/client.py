"""Python API of the feature store (read side)."""
from __future__ import annotations

import pandas as pd
from sqlalchemy.engine import Engine

from src.db import get_engine
from src.feature_store import offline
from src.feature_store.online import OnlineFeatureStore


class FeatureStoreClient:
    """Unified reader: online (Redis, low latency) with offline (PostgreSQL) fallback."""

    def __init__(self, engine: Engine | None = None, online: OnlineFeatureStore | None = None):
        self._engine = engine
        self.online = online or OnlineFeatureStore()

    @property
    def engine(self) -> Engine:
        if self._engine is None:
            self._engine = get_engine()
        return self._engine

    def get_online_features(self, entity_id: int) -> dict | None:
        feats = self.online.get(entity_id)
        if feats is not None:
            feats["_source"] = "redis"
            return feats
        df = offline.latest_features(self.engine, [int(entity_id)])
        if df.empty:
            return None
        row = df.iloc[0].to_dict()
        row.pop("entity_id")
        row["_event_ts"] = str(row.pop("event_ts"))
        row["_source"] = "postgres"
        return row

    def get_historical_features(self, entity_df: pd.DataFrame) -> pd.DataFrame:
        return offline.get_historical_features(self.engine, entity_df)
