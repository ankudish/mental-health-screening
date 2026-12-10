"""Kafka producer: replays anamnesis texts from PostgreSQL into Kafka.

* routing   - the model decides the topic (priority if P(Suicidal) is high, see src.models.routing; keyword
              fallback without a model) + key = entity_id (partitioning)
* retries   - idempotent producer (acks=all, enable.idempotence) with broker-level retries and
              exponential back-off; app-level retry when the local queue is full (BufferError)
* async     - produce() is non-blocking, delivery reports arrive via callbacks; an asyncio wrapper
              (AsyncKafkaProducer.send -> awaitable) is provided as well.

Run:  python -m streaming.producer --split external --limit 500 [--asyncio]"""
from __future__ import annotations

import argparse
import asyncio
import logging
import time

import pandas as pd
from sqlalchemy import text

from src.config import get_settings
from streaming.common import encode, make_message, route

log = logging.getLogger("producer")


def producer_config(bootstrap: str) -> dict:
    return {
        "bootstrap.servers": bootstrap,
        "client.id": "anamnesis-producer",
        "acks": "all",
        "enable.idempotence": True,          # no duplicates on retry, ordering per partition kept
        "retries": 10,
        "retry.backoff.ms": 200,
        "retry.backoff.max.ms": 5000,
        "delivery.timeout.ms": 60000,
        "linger.ms": 20,                     # small batching window
        "compression.type": "lz4",
    }


class DeliveryStats:
    def __init__(self):
        self.ok = 0
        self.failed = 0
        self.by_topic: dict[str, int] = {}

    def callback(self, err, msg) -> None:
        if err is not None:
            self.failed += 1
            log.error("delivery failed for key=%s: %s", msg.key(), err)
        else:
            self.ok += 1
            self.by_topic[msg.topic()] = self.by_topic.get(msg.topic(), 0) + 1


def load_predictor(settings=None):
    """Model used for priority routing; None (keyword fallback) if it cannot be loaded."""
    from src.models.predictor import Predictor
    settings = settings or get_settings()
    try:
        return Predictor.load(settings.model_dir)
    except Exception as exc:
        log.warning("model not available, routing by keywords: %s", exc)
        return None


def _routing_meta(decision: dict) -> dict:
    return {k: decision[k] for k in ("method", "p_suicidal", "threshold", "model_version") if k in decision}


class AnamnesisProducer:
    def __init__(self, producer=None, settings=None, max_local_retries: int = 5, predictor=None):
        self.settings = settings or get_settings()
        self.predictor = predictor  # None -> keyword routing
        if producer is None:
            from confluent_kafka import Producer
            producer = Producer(producer_config(self.settings.kafka_bootstrap))
        self.producer = producer
        self.stats = DeliveryStats()
        self.max_local_retries = max_local_retries

    def send(self, msg: dict) -> str:
        decision = route(msg["text"], self.settings, self.predictor)
        topic, msg = decision["topic"], {**msg, "routing": _routing_meta(decision)}
        for attempt in range(self.max_local_retries + 1):
            try:
                self.producer.produce(topic, key=str(msg["entity_id"]).encode(), value=encode(msg),
                                      on_delivery=self.stats.callback)
                break
            except BufferError:  # local queue full -> serve callbacks and retry with back-off
                if attempt == self.max_local_retries:
                    raise
                self.producer.poll(0.1 * 2 ** attempt)
        self.producer.poll(0)
        return topic

    def send_and_wait(self, msg: dict, timeout: float = 10.0) -> dict:
        """Send one message and block until the broker acknowledges it (used by POST /anamnesis).
        Returns topic / partition / offset and the routing decision; raises if Kafka did not confirm the write."""
        decision = route(msg["text"], self.settings, self.predictor)
        topic, msg = decision["topic"], {**msg, "routing": _routing_meta(decision)}
        result: dict = {}

        def on_delivery(err, m):
            self.stats.callback(err, m)
            result["err"] = err
            if err is None:
                result.update(topic=m.topic(), partition=m.partition(), offset=m.offset())

        self.producer.produce(topic, key=str(msg["entity_id"]).encode(), value=encode(msg), on_delivery=on_delivery)
        self.producer.flush(timeout)
        if "err" not in result:
            raise TimeoutError(f"Kafka did not acknowledge the message within {timeout} s")
        if result["err"] is not None:
            raise RuntimeError(f"Kafka delivery failed: {result['err']}")
        return {**{k: result[k] for k in ("topic", "partition", "offset")}, "routing": _routing_meta(decision)}

    def flush(self, timeout: float = 30) -> int:
        return self.producer.flush(timeout)


class AsyncKafkaProducer:
    """asyncio facade: `await producer.send(topic, key, value)` resolves when the broker acks."""

    def __init__(self, config: dict):
        from confluent_kafka import Producer
        self._producer = Producer(config)
        self._loop = asyncio.get_event_loop()
        self._closed = False
        self._poller = self._loop.run_in_executor(None, self._poll_loop)

    def _poll_loop(self):
        while not self._closed:
            self._producer.poll(0.1)

    async def send(self, topic: str, key: bytes, value: bytes):
        fut = self._loop.create_future()

        def ack(err, msg):
            if err:
                self._loop.call_soon_threadsafe(fut.set_exception, RuntimeError(str(err)))
            else:
                self._loop.call_soon_threadsafe(fut.set_result, (msg.topic(), msg.partition(), msg.offset()))

        self._producer.produce(topic, key=key, value=value, on_delivery=ack)
        return await fut

    async def close(self):
        self._producer.flush(30)
        self._closed = True
        await self._poller


def load_messages(split: str, limit: int) -> list[dict]:
    from src.db import get_engine
    df = pd.read_sql(text("""SELECT c.post_id, c.text, c.label FROM features.post_features f
                             JOIN cleaned.posts c USING (post_id) WHERE f.split = :s
                             ORDER BY md5(c.post_id::text) LIMIT :n"""),
                     get_engine(), params={"s": split, "n": limit})
    return [make_message(r.post_id, r.text, source=f"replay:{split}", true_label=r.label) for r in df.itertuples()]


async def send_async(messages: list[dict], predictor=None) -> dict:
    settings = get_settings()
    prod = AsyncKafkaProducer(producer_config(settings.kafka_bootstrap))
    sends = []
    for m in messages:
        decision = route(m["text"], settings, predictor)
        sends.append(prod.send(decision["topic"], str(m["entity_id"]).encode(),
                               encode({**m, "routing": _routing_meta(decision)})))
    results = await asyncio.gather(*sends, return_exceptions=True)
    await prod.close()
    ok = [r for r in results if not isinstance(r, Exception)]
    by_topic: dict[str, int] = {}
    for topic, _, _ in ok:
        by_topic[topic] = by_topic.get(topic, 0) + 1
    return {"sent": len(ok), "failed": len(results) - len(ok), "by_topic": by_topic}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="external")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--asyncio", action="store_true", help="use the asyncio producer")
    a = ap.parse_args()
    messages = load_messages(a.split, a.limit)
    predictor = load_predictor()
    t0 = time.time()
    if a.asyncio:
        res = asyncio.run(send_async(messages, predictor))
    else:
        p = AnamnesisProducer(predictor=predictor)
        for m in messages:
            p.send(m)
        remaining = p.flush()
        res = {"sent": p.stats.ok, "failed": p.stats.failed + remaining, "by_topic": p.stats.by_topic}
    res["routing"] = "model" if predictor is not None else "keywords"
    res["seconds"] = round(time.time() - t0, 2)
    log.info("producer finished: %s", res)
    print(res)


if __name__ == "__main__":
    main()
