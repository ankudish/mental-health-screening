"""Integration tests: need `docker compose up -d postgres redis kafka kafka-init` and the ETL run."""
import time

import pandas as pd
import pytest
from sqlalchemy import text

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def engine(pg_available):
    from src.db import get_engine
    eng = get_engine()
    with eng.connect() as c:
        if not c.execute(text("SELECT to_regclass('features.post_features')")).scalar():
            pytest.skip("schema not created - run the ETL first")
    return eng


def test_layers_are_populated_and_consistent(engine):
    with engine.connect() as c:
        counts = dict(c.execute(text("SELECT layer, n FROM monitoring.v_layer_counts")).fetchall())
        assert counts["raw"] >= counts["cleaned"] == counts["enriched"] == counts["features"] > 0
        assert c.execute(text("SELECT count(DISTINCT split) FROM features.post_features")).scalar() == 4
        # no text of the external hold-out leaks into train/val/test
        leak = c.execute(text("""SELECT count(*) FROM cleaned.posts a JOIN cleaned.posts b
                                 ON md5(a.text_clean) = md5(b.text_clean)
                                 WHERE a.dataset = 'combined_test' AND b.dataset <> 'combined_test'""")).scalar()
        assert leak == 0


def test_feature_store_backfill_and_point_in_time(engine):
    from src.feature_store import offline
    with engine.begin() as c:
        n = c.execute(text("SELECT feature_store.backfill_text_features('2024-03-01', '2024-04-01')")).scalar()
    assert n > 0
    one = pd.read_sql("SELECT entity_id, event_ts FROM feature_store.text_features_offline LIMIT 1", engine)
    eid, ts = int(one.entity_id[0]), one.event_ts[0]
    hist = offline.get_historical_features(engine, pd.DataFrame(
        {"entity_id": [eid, eid], "as_of": [ts - pd.Timedelta(days=1), ts + pd.Timedelta(days=1)]}))
    assert hist["event_ts"].isna().iloc[0] and hist["event_ts"].notna().iloc[1]


def test_online_materialization_roundtrip(engine):
    from src.feature_store import offline
    from src.feature_store.client import FeatureStoreClient
    from src.feature_store.online import OnlineFeatureStore
    store = OnlineFeatureStore()
    if not store.ping():
        pytest.skip("Redis is not running")
    eid = int(pd.read_sql("SELECT entity_id FROM feature_store.text_features_offline LIMIT 1", engine).entity_id[0])
    row = offline.latest_features(engine, [eid])
    row["event_ts"] = row["event_ts"].astype(str)
    store.write_batch(row.to_dict("records"))
    feats = FeatureStoreClient(engine, store).get_online_features(eid)
    assert feats["_source"] == "redis" and set(offline.FEATURE_COLUMNS) <= set(feats)


def test_prediction_writer_is_idempotent(engine):
    from src.monitoring.prediction_store import PredictionWriter
    key = f"it-test-{time.time()}"
    row = {"message_key": key, "source": "test", "model_version": "t", "disorder_proba": 0.5,
           "is_disorder_pred": 1, "features": {"a": 1}}
    w = PredictionWriter(engine)
    w.write_many([row]); w.write_many([row])
    with engine.begin() as c:
        assert c.execute(text("SELECT count(*) FROM ml.predictions WHERE message_key = :k"), {"k": key}).scalar() == 1
        c.execute(text("DELETE FROM ml.predictions WHERE message_key = :k"), {"k": key})


def test_kafka_end_to_end(engine, kafka_available, predictor):
    """producer -> Kafka -> consumer group -> PostgreSQL, offsets committed after the DB write."""
    import uuid

    from confluent_kafka import Consumer

    from src.config import get_settings
    from src.monitoring.prediction_store import PredictionWriter
    from streaming.common import make_message
    from streaming.consumer import consumer_config, process_batch
    from streaming.producer import AnamnesisProducer

    s = get_settings()
    p = AnamnesisProducer()
    tag = uuid.uuid4().hex[:8]
    msgs = [make_message(900000 + i, f"integration {tag} I feel hopeless and tired {i}") for i in range(5)]
    for m in msgs:
        p.send(m)
    assert p.flush() == 0 and p.stats.ok == 5

    cfg = consumer_config(s.kafka_bootstrap, f"it-group-{tag}")
    c = Consumer(cfg)
    c.subscribe([s.topic_priority, s.topic_standard])
    got, deadline = [], time.time() + 30
    while time.time() < deadline and len([m for m in got if tag.encode() in (m.value() or b"")]) < 5:
        got += [m for m in c.consume(50, timeout=1.0) if not m.error()]
    mine = [m for m in got if tag.encode() in m.value()]
    assert len(mine) == 5
    res = process_batch(mine, predictor, PredictionWriter(engine), "it")
    c.commit(asynchronous=False)
    committed = c.committed([__import__("confluent_kafka").TopicPartition(mine[0].topic(), mine[0].partition())])
    c.close()
    assert res["written"] == 5 and committed[0].offset > mine[0].offset()
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM ml.predictions WHERE consumer_id = 'it' AND entity_id >= 900000"))
