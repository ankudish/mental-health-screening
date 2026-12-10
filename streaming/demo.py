"""End-to-end streaming check against running infrastructure (used for the report).

1. clears previous Kafka-sourced predictions, 2. produces N labelled texts from the external split,
3. waits until the consumer group (docker compose `consumer`, 2 replicas) has written them,
4. stores stats in reports/streaming_run.json (rows, per-consumer split, duplicates, live recall/FPR, lag).

Run:  python -m streaming.demo --limit 500"""
from __future__ import annotations

import argparse
import json
import time

from sqlalchemy import text

from src.config import REPORTS_DIR, get_settings
from src.db import get_engine
from streaming.producer import AnamnesisProducer, load_messages, load_predictor


def consumer_lag(settings) -> int:
    from confluent_kafka import Consumer, TopicPartition
    c = Consumer({"bootstrap.servers": settings.kafka_bootstrap, "group.id": settings.consumer_group,
                  "enable.auto.commit": False})
    lag = 0
    for topic in (settings.topic_priority, settings.topic_standard):
        md = c.list_topics(topic, timeout=10).topics[topic]
        parts = [TopicPartition(topic, p) for p in md.partitions]
        for tp in c.committed(parts, timeout=10):
            lo, hi = c.get_watermark_offsets(tp, timeout=10)
            committed = tp.offset if tp.offset >= 0 else lo
            lag += max(0, hi - committed)
    c.close()
    return lag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--timeout", type=int, default=180)
    a = ap.parse_args()
    s, eng = get_settings(), get_engine()
    with eng.begin() as c:
        c.execute(text("DELETE FROM ml.predictions WHERE source = 'kafka'"))
    msgs = load_messages("external", a.limit)
    t0 = time.time()
    p = AnamnesisProducer(predictor=load_predictor(s))
    for m in msgs:
        p.send(m)
    p.flush()
    produced = {"sent": p.stats.ok, "failed": p.stats.failed, "by_topic": p.stats.by_topic}
    deadline = time.time() + a.timeout
    n = 0
    while time.time() < deadline:
        with eng.connect() as c:
            n = c.execute(text("SELECT count(*) FROM ml.predictions WHERE source = 'kafka'")).scalar()
        if n >= produced["sent"]:
            break
        time.sleep(1)
    elapsed = time.time() - t0
    with eng.connect() as c:
        by_consumer = dict(c.execute(text("SELECT consumer_id, count(*) FROM ml.predictions WHERE source='kafka' "
                                          "GROUP BY 1 ORDER BY 1")).fetchall())
        dup = c.execute(text("SELECT count(*) - count(DISTINCT (kafka_topic, kafka_partition, kafka_offset)) "
                             "FROM ml.predictions WHERE source='kafka'")).scalar()
        q = c.execute(text("""SELECT
            sum((is_disorder_pred=1 AND true_label<>'Normal')::int)::float / NULLIF(sum((true_label<>'Normal')::int),0),
            sum((is_disorder_pred=1 AND true_label='Normal')::int)::float / NULLIF(sum((true_label='Normal')::int),0),
            percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)
            FROM ml.predictions WHERE source='kafka'""")).fetchone()
    res = {"produced": produced, "end_to_end_seconds": round(elapsed, 1),
           "db": {"rows": n, "by_consumer": by_consumer, "duplicates": dup, "recall": q[0], "fpr": q[1],
                  "p95_model_latency_ms": q[2]},
           "lag": consumer_lag(s)}
    (REPORTS_DIR / "streaming_run.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
