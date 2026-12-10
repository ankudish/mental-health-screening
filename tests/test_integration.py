"""Integration tests: need `docker compose up -d postgres redis kafka kafka-init` and the ETL run."""
import json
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


@pytest.fixture
def kafka_sandbox(settings, kafka_available):
    """Throw-away topics and consumer group for one test run.

    The test must not touch the production topics: messages sent there would also be scored by the running
    consumer group and land in ml.predictions as if they were real. Topics, group and rows are removed after."""
    import dataclasses
    import uuid
    from types import SimpleNamespace

    from confluent_kafka.admin import AdminClient, NewTopic

    tag = uuid.uuid4().hex[:8]
    topics = [f"it.{tag}.priority", f"it.{tag}.standard"]
    group = f"it-group-{tag}"
    admin = AdminClient({"bootstrap.servers": settings.kafka_bootstrap})
    for fut in admin.create_topics([NewTopic(t, num_partitions=1, replication_factor=1) for t in topics]).values():
        fut.result(15)
    sandbox = SimpleNamespace(tag=tag, group=group, topics=topics, admin=admin, settings=dataclasses.replace(
        settings, topic_priority=topics[0], topic_standard=topics[1], consumer_group=group))
    try:
        yield sandbox
    finally:
        for fut in admin.delete_consumer_groups([group], request_timeout=15).values():
            try:
                fut.result(15)
            except Exception:  # the group was never created if the test failed before committing
                pass
        for fut in admin.delete_topics(topics, operation_timeout=15).values():
            fut.result(15)


def test_kafka_end_to_end(engine, kafka_sandbox, predictor):
    """producer (model routing) -> Kafka -> consumer group -> PostgreSQL, offsets committed after the DB write.
    Runs on its own temporary topics and group (kafka_sandbox) and cleans up after itself."""
    from confluent_kafka import Consumer, TopicPartition

    from src.monitoring.prediction_store import PredictionWriter
    from streaming.common import make_message
    from streaming.consumer import consumer_config, process_batch
    from streaming.producer import AnamnesisProducer

    s, tag = kafka_sandbox.settings, kafka_sandbox.tag
    p = AnamnesisProducer(settings=s, predictor=predictor)
    msgs = [make_message(900000 + i, f"integration {tag} I feel hopeless and tired {i}") for i in range(5)]
    for m in msgs:
        assert p.send(m) in kafka_sandbox.topics
    assert p.flush() == 0 and p.stats.ok == 5

    c = Consumer(consumer_config(s.kafka_bootstrap, kafka_sandbox.group))
    c.subscribe(kafka_sandbox.topics)
    got, deadline = [], time.time() + 30
    while time.time() < deadline and len(got) < 5:
        got += [m for m in c.consume(50, timeout=1.0) if not m.error()]
    try:
        assert len(got) == 5 and all(tag.encode() in m.value() for m in got)
        assert all(json.loads(m.value())["routing"]["method"] == "model" for m in got)
        res = process_batch(got, predictor, PredictionWriter(engine), "it")
        c.commit(asynchronous=False)
        committed = c.committed([TopicPartition(got[0].topic(), got[0].partition())])
        assert res["written"] == 5 and committed[0].offset > got[0].offset()
    finally:
        c.close()
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM ml.predictions WHERE message_key LIKE :p"), {"p": f"it.{tag}.%"})
