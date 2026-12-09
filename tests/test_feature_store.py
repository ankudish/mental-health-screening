import fakeredis
import pandas as pd

from src.feature_store.client import FeatureStoreClient
from src.feature_store.online import OnlineFeatureStore


def _store():
    return OnlineFeatureStore(client=fakeredis.FakeRedis(decode_responses=True))


def test_write_and_get():
    st = _store()
    assert st.ping()
    st.write(1, {"a": 1, "b": 2.5}, event_ts="2024-01-01")
    assert st.get(1) == {"a": 1.0, "b": 2.5, "_event_ts": "2024-01-01"}
    assert st.get(999) is None


def test_write_batch_and_get_many():
    st = _store()
    rows = [{"entity_id": i, "event_ts": "2024-02-01", "x": i / 10} for i in range(2500)]
    assert st.write_batch(rows, batch_size=1000) == 2500
    got = st.get_many([1, 2, 99999])
    assert got["1"]["x"] == 0.1 and got["99999"] is None


def test_client_prefers_online_and_falls_back(monkeypatch):
    st = _store()
    st.write(5, {"x": 1.0})
    client = FeatureStoreClient(engine=object(), online=st)
    assert client.get_online_features(5)["_source"] == "redis"

    from src.feature_store import offline
    monkeypatch.setattr(offline, "latest_features", lambda engine, ids: pd.DataFrame(
        [{"entity_id": 6, "event_ts": "2024-03-01", "x": 2.0}]))
    assert client.get_online_features(6)["_source"] == "postgres"
    monkeypatch.setattr(offline, "latest_features", lambda engine, ids: pd.DataFrame())
    assert client.get_online_features(7) is None


def test_store_holds_every_numeric_feature_of_the_model():
    from src.feature_store.offline import FEATURE_COLUMNS
    from src.features.build import MODEL_NUMERIC_FEATURES
    assert FEATURE_COLUMNS == list(MODEL_NUMERIC_FEATURES) and len(FEATURE_COLUMNS) == 13
