"""Kafka consumer group: scores anamnesis texts and stores predictions in PostgreSQL.

* distributed consumers   - every instance joins group `KAFKA_CONSUMER_GROUP`; partitions of both
                            topics are balanced between instances (docker compose runs 2 replicas)
* at-least-once + atomic  - enable.auto.commit = false; a batch is written to PostgreSQL in ONE
                            transaction and only *after* the commit succeeds are offsets committed
                            (synchronously). If the DB write fails, the consumer seeks back to the
                            first offset of the batch and retries -> nothing is lost.
* idempotent sink         - ml.predictions.message_key is UNIQUE (topic:partition:offset), re-delivery
                            after a crash between DB commit and offset commit creates no duplicates
* poison messages         - undecodable messages go to the DLQ topic and are skipped.

Run:  python -m streaming.consumer [--max-messages N]"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import socket
import time

from src.config import get_settings
from src.monitoring.prediction_store import pseudonymize
from streaming.common import DLQ_TOPIC, decode

log = logging.getLogger("consumer")


def consumer_config(bootstrap: str, group: str) -> dict:
    return {
        "bootstrap.servers": bootstrap,
        "group.id": group,
        "client.id": f"{socket.gethostname()}-{os.getpid()}",
        "enable.auto.commit": False,
        "auto.offset.reset": "earliest",
        "partition.assignment.strategy": "cooperative-sticky",
        "max.poll.interval.ms": 300000,
    }


def process_batch(messages, predictor, writer, consumer_id: str, dlq_send=None) -> dict:
    """Score a batch and write it atomically. Raises if the DB write fails (offsets must not be committed)."""
    rows, bad = [], 0
    for m in messages:
        if m.error():
            log.warning("kafka error: %s", m.error())
            continue
        try:
            payload = decode(m.value())
            pred = predictor.predict(payload["text"])
        except Exception as exc:  # poison message -> DLQ
            bad += 1
            if dlq_send:
                dlq_send(m, str(exc))
            continue
        rows.append({
            "message_key": f"{m.topic()}:{m.partition()}:{m.offset()}",
            "entity_id": pseudonymize(payload.get("entity_id")),  # never store the real patient id
            "source": "kafka", "model_version": pred.model_version,
            "disorder_proba": pred.disorder_probability, "is_disorder_pred": int(pred.is_disorder),
            "predicted_label": pred.suspected_condition, "true_label": payload.get("true_label"),
            "latency_ms": pred.latency_ms, "kafka_topic": m.topic(), "kafka_partition": m.partition(),
            "kafka_offset": m.offset(), "consumer_id": consumer_id, "features": pred.features,
        })
    written = writer.write_many(rows)  # single transaction; raises on failure
    return {"written": written, "dead_lettered": bad}


def rewind(consumer, messages) -> None:
    """Seek every partition back to the first offset of the failed batch."""
    from confluent_kafka import TopicPartition
    first: dict[tuple, int] = {}
    for m in messages:
        if not m.error():
            k = (m.topic(), m.partition())
            first[k] = min(first.get(k, m.offset()), m.offset())
    for (topic, part), off in first.items():
        consumer.seek(TopicPartition(topic, part, off))


class GracefulExit:
    def __init__(self):
        self.stop = False
        signal.signal(signal.SIGTERM, self._handler)
        signal.signal(signal.SIGINT, self._handler)

    def _handler(self, *_):
        self.stop = True


def run(max_messages: int | None = None, batch_size: int = 100, idle_exit_sec: float | None = None) -> dict:
    from confluent_kafka import Consumer, Producer

    from src.db import get_engine
    from src.models.predictor import Predictor
    from src.monitoring.prediction_store import PredictionWriter

    s = get_settings()
    cfg = consumer_config(s.kafka_bootstrap, s.consumer_group)
    consumer = Consumer(cfg)
    dlq = Producer({"bootstrap.servers": s.kafka_bootstrap, "acks": "all"})
    predictor = Predictor.load(s.model_dir)
    writer = PredictionWriter(get_engine())
    consumer.subscribe([s.topic_priority, s.topic_standard],
                       on_assign=lambda c, p: log.info("assigned: %s", [(x.topic, x.partition) for x in p]))
    exit_flag = GracefulExit()
    totals = {"written": 0, "dead_lettered": 0, "db_retries": 0}
    last_msg = time.time()

    def dlq_send(m, reason):
        dlq.produce(DLQ_TOPIC, key=m.key(), value=m.value(), headers={"error": reason[:200]})
        dlq.poll(0)

    log.info("consumer %s started (group=%s)", cfg["client.id"], s.consumer_group)
    try:
        while not exit_flag.stop:
            msgs = consumer.consume(num_messages=batch_size, timeout=1.0)
            if not msgs:
                if idle_exit_sec and time.time() - last_msg > idle_exit_sec:
                    break
                continue
            last_msg = time.time()
            try:
                res = process_batch(msgs, predictor, writer, cfg["client.id"], dlq_send)
            except Exception as exc:
                totals["db_retries"] += 1
                log.error("batch failed, rewinding (offsets NOT committed): %s", exc)
                rewind(consumer, msgs)
                time.sleep(min(30, 2 ** min(totals["db_retries"], 5)))
                continue
            consumer.commit(asynchronous=False)  # commit offsets only after the DB transaction
            totals["written"] += res["written"]
            totals["dead_lettered"] += res["dead_lettered"]
            log.info("batch ok: %s (total %s)", res, totals["written"])
            if max_messages and totals["written"] + totals["dead_lettered"] >= max_messages:
                break
    finally:
        dlq.flush(5)
        consumer.close()
    return totals


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-messages", type=int, default=None)
    ap.add_argument("--idle-exit-sec", type=float, default=None)
    a = ap.parse_args()
    print(run(a.max_messages, idle_exit_sec=a.idle_exit_sec))
