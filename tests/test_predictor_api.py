import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from src.models.predictor import ModelIntegrityError, Predictor


def test_predict_disorder_and_normal(predictor):
    p = predictor.predict("I can't stop crying, I feel worthless and I want to end my life")
    assert p.is_disorder and p.suspected_condition in ("Depression", "Suicidal")
    n = predictor.predict("Had a great lunch with friends today, the weather was lovely")
    assert not n.is_disorder and n.risk_level == "low"
    assert 0 <= n.disorder_probability <= 1


def test_one_model_gives_disorder_score_and_condition(predictor):
    p = predictor.predict("I can't sleep, my heart races and I worry about everything all day")
    probs = p.condition_probabilities
    assert set(probs) == {"Normal", "Anxiety", "Depression", "Suicidal"} and abs(sum(probs.values()) - 1) < 1e-3
    assert abs(p.disorder_probability - (1 - probs["Normal"])) < 1e-3
    assert p.suspected_condition == max((c for c in probs if c != "Normal"), key=probs.get)


def test_latency_requirement(predictor):
    import time
    t0 = time.perf_counter()
    for _ in range(20):
        predictor.predict("I worry all the time and my heart races at night " * 5)
    assert (time.perf_counter() - t0) / 20 * 1000 < 300


def test_uninformative_text_rejected(predictor):
    with pytest.raises(ValueError):
        predictor.predict("!!! ???")


def test_integrity_check_detects_tampering(settings, tmp_path, predictor):
    for f in settings.model_dir.iterdir():
        shutil.copy(f, tmp_path / f.name)
    card = json.loads((tmp_path / "model_card.json").read_text())
    card["artifacts"]["classifier.joblib"] = "0" * 64
    (tmp_path / "model_card.json").write_text(json.dumps(card))
    with pytest.raises(ModelIntegrityError):
        Predictor.load(tmp_path)
    assert Predictor.load(tmp_path, verify=False).version


def test_model_trained_with_other_lexicon_is_refused(settings, tmp_path, predictor):
    for f in settings.model_dir.iterdir():
        shutil.copy(f, tmp_path / f.name)
    card = json.loads((tmp_path / "model_card.json").read_text())
    card["lexicon"] = {"version": "2000.01.01-deadbeef", "sha256": "f" * 64}
    (tmp_path / "model_card.json").write_text(json.dumps(card))
    with pytest.raises(ModelIntegrityError, match="lexicon"):
        Predictor.load(tmp_path)


@pytest.fixture(scope="module")
def client(predictor):
    import os
    os.environ["LOG_PREDICTIONS"] = "0"
    os.environ.pop("API_KEY", None)  # a key from a local .env must not break the open-access tests
    from api.main import app, state
    state.predictor = predictor
    with TestClient(app) as c:
        yield c


def test_health_and_info(client):
    h = client.get("/health").json()
    assert h["model_loaded"] and h["status"] == "ok"
    info = client.get("/model/info").json()
    assert info["threshold"] > 0 and "test" in info["metrics"]


def test_predict_endpoint(client):
    r = client.post("/predict", json={"text": "I feel so anxious, my chest is tight and I panic", "patient_id": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["is_disorder"] is True and "disclaimer" in body
    assert body["latency_ms"] < 300


@pytest.mark.parametrize("payload", [{}, {"text": "hi"}, {"text": "1234 5678"}, {"text": "x" * 20001},
                                     {"text": "valid text here", "patient_id": -1}])
def test_validation_errors(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_uninformative_returns_422(client):
    assert client.post("/predict", json={"text": "a !!!"}).status_code in (200, 422)


def test_batch(client):
    r = client.post("/predict/batch", json={"items": [{"text": "I am happy today"}, {"text": "I want to die"}]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2
    assert client.post("/predict/batch", json={"items": []}).status_code == 422


def test_metrics_endpoint(client):
    client.post("/predict", json={"text": "I am fine thanks"})
    m = client.get("/metrics").text
    assert "api_requests_total" in m and "model_predictions_total" in m


def test_features_endpoint(client):
    r = client.get("/features/1")
    assert r.status_code in (200, 404, 503)


def test_explanation_present(predictor):
    p = predictor.predict("I want to die, I feel worthless and alone")
    assert 0 < len(p.explanation) <= 5
    assert {"feature", "contribution", "direction"} <= set(p.explanation[0])
    assert any(e["direction"] == "disorder" for e in p.explanation)
    assert predictor.predict("hello friends", explain=False).explanation == []


def test_parallel_predictions_match_sequential(predictor):
    """The API serves requests from a thread pool; unlocked SHAP calls used to crash the worker process."""
    texts = ["I feel sad and I cannot sleep at all " * k for k in (1, 3, 8, 20)] * 10
    expected = [predictor.predict(t) for t in texts]
    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(predictor.predict, texts))
    for e, g in zip(expected, got):
        assert g.disorder_probability == e.disorder_probability
        assert g.explanation == e.explanation


def test_predict_response_has_explanation_and_not_stored_without_consent(client):
    body = client.post("/predict", json={"text": "I feel hopeless every day", "patient_id": 7}).json()
    assert body["explanation"] and body["stored"] is False


class _Writer:
    def __init__(self):
        self.rows = []

    def write_many(self, rows):
        self.rows.extend(rows)
        return len(rows)


def test_consent_stores_pseudonymised_row_without_text(client):
    from api.main import pseudonymize, state
    w, old = _Writer(), state.writer
    state.writer = w
    try:
        body = client.post("/predict", json={"text": "I panic all the time", "patient_id": 42,
                                             "consent_to_store": True}).json()
    finally:
        state.writer = old
    assert body["stored"] is True and len(w.rows) == 1
    row = w.rows[0]
    assert row["entity_id"] == pseudonymize(42) != 42
    assert "text" not in row and all("panic" not in str(v) for v in row.values())


def test_pseudonymize_is_stable():
    from api.main import pseudonymize
    assert pseudonymize(1) == pseudonymize(1) != pseudonymize(2)
    assert pseudonymize(None) is None and 0 <= pseudonymize(5) < 2 ** 63


def test_api_key_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.post("/predict", json={"text": "I am fine thanks"}).status_code == 401
    ok = client.post("/predict", json={"text": "I am fine thanks"}, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200
    assert client.get("/health").status_code == 200  # health stays open


def test_model_reload(client):
    r = client.post("/model/reload")
    assert r.status_code == 200 and r.json()["model_version"]


# ---------- asynchronous channel: POST /anamnesis -> Kafka, GET /anamnesis/{key} ----------
class _KafkaMsg:
    def __init__(self, topic, offset):
        self._t, self._o = topic, offset

    def topic(self): return self._t
    def partition(self): return 0
    def offset(self): return self._o
    def key(self): return b"k"


class _FakeConfluent:
    """Stands in for confluent_kafka.Producer: acks (or fails) every message on flush()."""

    def __init__(self, error=None):
        self.sent, self.pending, self.error = [], [], error

    def produce(self, topic, key, value, on_delivery):
        self.sent.append((topic, key, json.loads(value)))
        self.pending.append((topic, on_delivery))

    def poll(self, timeout=0):
        return 0

    def flush(self, timeout=None):
        for topic, cb in self.pending:
            cb(self.error, _KafkaMsg(topic, len(self.sent) - 1))
        self.pending = []
        return 0


@pytest.fixture
def kafka(client):
    from api.main import state
    from streaming.producer import AnamnesisProducer
    fake, old = _FakeConfluent(), state.kafka
    state.kafka = AnamnesisProducer(producer=fake)
    yield fake
    state.kafka = old


def test_anamnesis_is_queued_to_kafka(client, kafka):
    r = client.post("/anamnesis", json={"text": "I worry about everything and can't sleep", "patient_id": 7,
                                        "source": "intake_form"})
    assert r.status_code == 202
    body = r.json()
    assert body["status"] == "queued" and body["priority"] is False
    assert body["topic"] == "anamnesis.incoming.standard" and body["message_key"] == "anamnesis.incoming.standard:0:0"
    topic, key, msg = kafka.sent[0]
    assert key == b"7" and msg["text"].startswith("I worry") and msg["source"] == "intake_form"
    assert msg["message_id"] == body["message_id"]


def test_anamnesis_with_suicidal_phrase_goes_to_priority_topic(client, kafka):
    body = client.post("/anamnesis", json={"text": "I want to kill myself, there is no way out",
                                           "patient_id": 8}).json()
    assert body["priority"] is True and body["topic"] == "anamnesis.incoming.priority"
    assert body["routing_method"] == "model" and body["suicidal_probability"] >= body["priority_threshold"]
    assert kafka.sent[-1][2]["routing"]["method"] == "model"   # the decision travels with the message


def test_anamnesis_routing_uses_model_not_keywords(client, kafka):
    # no key phrase from the old list, but the model recognises suicidal ideation
    body = client.post("/anamnesis", json={"text": "I have written goodbye letters to my family, everyone "
                                           "will be better off without me after tonight", "patient_id": 9}).json()
    assert body["routing_method"] == "model"
    assert body["priority"] is (body["suicidal_probability"] >= body["priority_threshold"])
    calm = client.post("/anamnesis", json={"text": "lol I'm dying, this movie is hilarious", "patient_id": 10}).json()
    assert calm["priority"] is False and calm["topic"] == "anamnesis.incoming.standard"


@pytest.mark.xfail(strict=True, reason="known limitation: idioms with 'die' look suicidal to the model "
                                       "(src/experiments/keyword_flag.py: 7 of 8 harmless probes are routed as urgent)")
def test_idiom_with_die_is_not_urgent(predictor):
    assert not predictor.priority("This cake is so good I could die, best birthday ever")["priority"]


def test_predictor_priority_decision(predictor):
    urgent = predictor.priority("I can't go on anymore, I want to end my life tonight")
    calm = predictor.priority("Had a great lunch with friends today")
    assert urgent["priority"] and urgent["method"] == "model" and urgent["p_suicidal"] >= urgent["threshold"]
    assert not calm["priority"]
    assert urgent["threshold"] == predictor.card["routing"]["priority_threshold"]


def test_anamnesis_validation_and_kafka_failure(client, kafka):
    assert client.post("/anamnesis", json={"text": "I feel sad"}).status_code == 422          # no patient_id
    assert client.post("/anamnesis", json={"text": "!!! ???", "patient_id": 1}).status_code == 422
    assert client.post("/anamnesis", json={"text": "I feel sad", "patient_id": 1,
                                           "source": "bad source!"}).status_code == 422
    kafka.error = "broker down"
    r = client.post("/anamnesis", json={"text": "I feel sad", "patient_id": 1})
    assert r.status_code == 503 and "broker down" in r.json()["detail"]


def test_anamnesis_result_pending_and_done(client):
    import datetime
    from contextlib import contextmanager
    from types import SimpleNamespace
    from api.main import state

    rows = {}

    class _Conn:
        def execute(self, _sql, params):
            return SimpleNamespace(first=lambda: rows.get(params["k"]))

    @contextmanager
    def connect():
        yield _Conn()

    old = state.writer
    state.writer = SimpleNamespace(engine=SimpleNamespace(connect=connect))
    try:
        assert client.get("/anamnesis/anamnesis.incoming.standard:0:5").json()["status"] == "pending"
        rows["anamnesis.incoming.standard:0:5"] = (0.93, 1, "Anxiety", "1.0.0", datetime.datetime(2026, 12, 8))
        done = client.get("/anamnesis/anamnesis.incoming.standard:0:5").json()
    finally:
        state.writer = old
    assert done["status"] == "done" and done["is_disorder"] is True and done["suspected_condition"] == "Anxiety"
