import json
from types import SimpleNamespace

import pytest

from src.config import Settings
from streaming import common
from streaming.consumer import consumer_config, process_batch
from streaming.producer import AnamnesisProducer, DeliveryStats, producer_config


class FakeMsg:
    def __init__(self, value, topic="anamnesis.incoming.standard", partition=0, offset=0, key=b"1", err=None):
        self._v, self._t, self._p, self._o, self._k, self._e = value, topic, partition, offset, key, err

    def value(self): return self._v
    def topic(self): return self._t
    def partition(self): return self._p
    def offset(self): return self._o
    def key(self): return self._k
    def error(self): return self._e


class FakePredictor:
    def predict(self, text):
        if "boom" in text:
            raise ValueError("bad text")
        return SimpleNamespace(model_version="t", disorder_probability=0.9, is_disorder=True,
                               suspected_condition="Depression", latency_ms=1.0, features={"a": 1.0})


class FakeWriter:
    def __init__(self, fail=False):
        self.rows, self.fail = [], fail

    def write_many(self, rows):
        if self.fail:
            raise RuntimeError("db down")
        self.rows.extend(rows)
        return len(rows)


def test_message_roundtrip():
    m = common.make_message(5, "hello there", true_label="Normal")
    assert common.decode(common.encode(m))["entity_id"] == 5
    with pytest.raises(ValueError):
        common.decode(json.dumps({"text": "  "}).encode())


def test_routing_falls_back_to_keywords_without_model():
    s = Settings()
    assert common.route_topic("I want to kill myself", s) == s.topic_priority
    assert common.route_topic("nice weather today", s) == s.topic_standard
    assert common.route("nice weather today", s)["method"] == "keywords"


class RoutingPredictor:
    """Stands in for Predictor.priority: urgent when the text mentions 'urgent'."""
    def __init__(self, fail=False):
        self.fail = fail

    def priority(self, text):
        if self.fail:
            raise RuntimeError("model down")
        p = 0.8 if "urgent" in text else 0.05
        return {"priority": p >= 0.3, "method": "model", "p_suicidal": p, "threshold": 0.3}


def test_routing_by_model_overrides_keywords():
    s = Settings()
    # the model decides: no key phrase but high P(Suicidal) -> priority; key phrase but low -> standard
    d = common.route("everyone would be better without me, urgent", s, RoutingPredictor())
    assert d["topic"] == s.topic_priority and d["method"] == "model" and d["p_suicidal"] == 0.8
    assert common.route_topic("I would die for a pizza", s, RoutingPredictor()) == s.topic_standard


def test_routing_survives_model_failure():
    s = Settings()
    d = common.route("I want to kill myself", s, RoutingPredictor(fail=True))
    assert d["method"] == "keywords" and d["topic"] == s.topic_priority


def test_process_batch_writes_and_dead_letters():
    good = FakeMsg(common.encode(common.make_message(7, "I feel sad")), offset=3)
    poison = FakeMsg(b"not json", offset=4)
    bad_text = FakeMsg(common.encode(common.make_message(8, "boom")), offset=5)
    errored = FakeMsg(b"", err="partition eof")
    dlq, writer = [], FakeWriter()
    res = process_batch([good, poison, bad_text, errored], FakePredictor(), writer, "c1",
                        dlq_send=lambda m, r: dlq.append(r))
    assert res == {"written": 1, "dead_lettered": 2}
    assert writer.rows[0]["message_key"] == "anamnesis.incoming.standard:0:3"
    from src.monitoring.prediction_store import pseudonymize
    assert writer.rows[0]["entity_id"] == pseudonymize(7) != 7 and len(dlq) == 2  # real id never stored


def test_process_batch_propagates_db_failure():
    msg = FakeMsg(common.encode(common.make_message(1, "I feel sad")))
    with pytest.raises(RuntimeError):
        process_batch([msg], FakePredictor(), FakeWriter(fail=True), "c1")


def test_configs():
    c = consumer_config("k:9092", "g")
    assert c["enable.auto.commit"] is False and c["group.id"] == "g"
    p = producer_config("k:9092")
    assert p["enable.idempotence"] is True and p["acks"] == "all"


class FakeProducer:
    def __init__(self, fail_times=0):
        self.sent, self.fail_times = [], fail_times

    def produce(self, topic, key, value, on_delivery):
        if self.fail_times:
            self.fail_times -= 1
            raise BufferError()
        self.sent.append((topic, key))
        on_delivery(None, SimpleNamespace(topic=lambda: topic, key=lambda: key))

    def poll(self, t):
        return 0

    def flush(self, t=None):
        return 0


def test_producer_routes_and_retries_on_full_queue():
    fp = FakeProducer(fail_times=2)
    p = AnamnesisProducer(producer=fp, settings=Settings())
    topic = p.send(common.make_message(1, "I want to die"))
    p.send(common.make_message(2, "lovely day"))
    assert topic == Settings().topic_priority
    assert [t for t, _ in fp.sent] == [Settings().topic_priority, Settings().topic_standard]
    assert p.stats.ok == 2 and p.flush() == 0


def test_producer_routes_with_model_and_records_decision():
    fp = FakeProducer()
    p = AnamnesisProducer(producer=fp, settings=Settings(), predictor=RoutingPredictor())
    assert p.send(common.make_message(1, "urgent: nobody would miss me")) == Settings().topic_priority
    assert p.send(common.make_message(2, "I want to die laughing at this")) == Settings().topic_standard


def test_producer_gives_up_after_retries():
    p = AnamnesisProducer(producer=FakeProducer(fail_times=99), settings=Settings(), max_local_retries=1)
    with pytest.raises(BufferError):
        p.send(common.make_message(1, "text here"))


def test_delivery_stats_failure():
    st = DeliveryStats()
    st.callback("err", SimpleNamespace(key=lambda: b"1"))
    assert st.failed == 1
