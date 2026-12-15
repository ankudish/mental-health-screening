"""REST API for the mental-health screening model (FastAPI).

Endpoints: GET /health, GET /model/info, POST /predict, POST /predict/batch,
           GET /features/{entity_id} (online feature store), POST /model/reload, GET /metrics (Prometheus).

Data protection: if API_KEY is set, every data endpoint requires the X-API-Key header; texts are never
stored; results are persisted only with consent_to_store=true and patient ids are pseudonymised
(HMAC-SHA256 with PSEUDONYM_SALT) before they reach the database."""
from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager

import secrets

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest, multiprocess

from api.schemas import (AnamnesisAccepted, AnamnesisRequest, AnamnesisResult, BatchPredictRequest, BatchPredictResponse, HealthResponse, ModelInfo,
                         PredictRequest, PredictResponse, ReloadResponse)
from api.worker_sync import WorkerSync
from src.config import get_settings
from src.models.predictor import Predictor
from src.monitoring.prediction_store import pseudonymize  # noqa: F401  (re-exported for tests)

log = logging.getLogger("api")

REQUESTS = Counter("api_requests_total", "HTTP requests", ["endpoint", "status"])
LATENCY = Histogram("api_request_latency_seconds", "End-to-end request latency", ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2))
PREDICTIONS = Counter("model_predictions_total", "Predictions by outcome", ["is_disorder", "condition"])
PROBA = Histogram("model_disorder_probability", "Distribution of predicted probabilities",
                  buckets=[i / 10 for i in range(11)])


class AppState:
    predictor: Predictor | None = None
    feature_client = None
    writer = None
    kafka = None        # AnamnesisProducer, created on first POST /anamnesis
    sync: WorkerSync | None = None   # tells the other workers about /model/reload


state = AppState()
_reload_lock = threading.Lock()   # one /model/reload at a time


def _load_model() -> None:
    """Load and verify first, swap after: if the new model is broken, the old one keeps serving."""
    state.predictor = Predictor.load(get_settings().model_dir)


def _init_optional_backends() -> None:
    """Redis feature store and prediction logging are optional: the API works without them."""
    try:
        from src.feature_store.client import FeatureStoreClient
        state.feature_client = FeatureStoreClient()
    except Exception as exc:  # pragma: no cover
        log.warning("feature store unavailable: %s", exc)
    if os.getenv("LOG_PREDICTIONS", "1") == "1":
        try:
            from src.db import get_engine
            from src.monitoring.prediction_store import PredictionWriter
            state.writer = PredictionWriter(get_engine())
        except Exception as exc:  # pragma: no cover
            log.warning("prediction logging disabled: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("WORKER_SYNC_DIR"):
        state.sync = WorkerSync(os.environ["WORKER_SYNC_DIR"], _load_model)
    if state.predictor is None:
        _load_model()
    if state.sync:
        state.sync.start()
    _init_optional_backends()
    yield
    if state.sync:
        state.sync.stop()


app = FastAPI(title="Mental Health Screening API", version="1.0.0", lifespan=lifespan,
              description="Detects signs of anxiety / depression / suicidal ideation in anamnesis texts.")


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    path = request.scope.get("route").path if request.scope.get("route") else request.url.path
    LATENCY.labels(path).observe(time.perf_counter() - t0)
    REQUESTS.labels(path, str(response.status_code)).inc()
    return response


def require_api_key(x_api_key: str | None = Header(None)) -> None:
    """Access control: enabled when the API_KEY environment variable is set."""
    expected = os.getenv("API_KEY")
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(401, "invalid or missing X-API-Key")


def _get_predictor() -> Predictor:
    if state.predictor is None:
        raise HTTPException(503, "model is not loaded")
    return state.predictor


def _log_prediction(rows: list[dict]) -> None:
    if state.writer is None:
        return
    try:
        state.writer.write_many(rows)
    except Exception as exc:  # logging must never break serving
        log.warning("could not log predictions: %s", exc)


def _predict_one(req: PredictRequest) -> tuple[PredictResponse, dict | None]:
    try:
        pred = _get_predictor().predict(req.text)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    PREDICTIONS.labels(str(pred.is_disorder).lower(), pred.suspected_condition).inc()
    PROBA.observe(pred.disorder_probability)
    store = req.consent_to_store and state.writer is not None
    row = None
    if store:  # only with consent; the text itself is never stored
        row = {"message_key": f"api:{uuid.uuid4()}", "entity_id": pseudonymize(req.patient_id), "source": "api",
               "model_version": pred.model_version, "disorder_proba": pred.disorder_probability,
               "is_disorder_pred": int(pred.is_disorder), "predicted_label": pred.suspected_condition,
               "latency_ms": pred.latency_ms, "features": pred.features}
    return PredictResponse(**pred.to_dict(), stored=store), row


@app.get("/health", response_model=HealthResponse)
def health():
    redis_ok = bool(state.feature_client and state.feature_client.online.ping())
    loaded = state.predictor is not None
    return HealthResponse(status="ok" if loaded else "degraded", model_loaded=loaded,
                          model_version=state.predictor.version if loaded else None, redis=redis_ok)


@app.get("/model/info", response_model=ModelInfo, dependencies=[Depends(require_api_key)])
def model_info():
    p = _get_predictor()
    return ModelInfo(model_version=p.version, algorithm=p.bundle.get("algorithm", "unknown"),
                     threshold=p.threshold, metrics=p.card.get("metrics", {}), latency_ms=p.card.get("latency_ms"))


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_api_key)])
def predict(req: PredictRequest, background: BackgroundTasks):
    resp, row = _predict_one(req)
    if row:
        background.add_task(_log_prediction, [row])
    return resp


@app.post("/predict/batch", response_model=BatchPredictResponse, dependencies=[Depends(require_api_key)])
def predict_batch(req: BatchPredictRequest, background: BackgroundTasks):
    t0 = time.perf_counter()
    results = [_predict_one(item) for item in req.items]
    rows = [r for _, r in results if r]
    if rows:
        background.add_task(_log_prediction, rows)
    return BatchPredictResponse(predictions=[p for p, _ in results],
                                total_latency_ms=round((time.perf_counter() - t0) * 1000, 2))


@app.post("/model/reload", response_model=ReloadResponse, dependencies=[Depends(require_api_key)])
def reload_model():
    """Hot swap after retraining: loads and verifies the artifacts in MODEL_DIR without a restart, then waits
    until every other worker has switched too."""
    with _reload_lock:
        previous = state.predictor.version if state.predictor else None
        try:
            _load_model()
        except Exception as exc:  # keep serving the old model if the new one is broken
            raise HTTPException(500, f"reload failed, previous model kept: {exc}") from exc
        new = state.predictor
        updated, total = state.sync.announce() if state.sync else (1, 1)
    if updated < total:
        raise HTTPException(500, f"model {new.version} is loaded in {updated} of {total} workers: "
                                 "restart the API so that all of them serve the same model")
    return ReloadResponse(previous_version=previous, model_version=new.version, threshold=new.threshold,
                          workers_updated=updated)


def _get_kafka():
    if state.kafka is None:
        try:
            from streaming.producer import AnamnesisProducer
            state.kafka = AnamnesisProducer()
        except Exception as exc:
            raise HTTPException(503, f"Kafka is not available: {exc}") from exc
    return state.kafka


@app.post("/anamnesis", response_model=AnamnesisAccepted, status_code=202, dependencies=[Depends(require_api_key)])
def submit_anamnesis(req: AnamnesisRequest):
    """Asynchronous channel: put a new anamnesis into Kafka and return immediately (HTTP 202).
    The loaded model decides the topic: priority if it sees a disorder signal and P(Suicidal) is above the
    routing threshold from the model card (keyword rule only as a fallback). A consumer scores the text and
    writes the result (without the text, patient id pseudonymised) to ml.predictions - this is the
    specialist's work queue. Poll the result with GET /anamnesis/{message_key}."""
    from streaming.common import make_message
    msg = make_message(req.patient_id, req.text, source=req.source)
    kafka = _get_kafka()
    kafka.predictor = state.predictor  # always route with the currently served model (survives /model/reload)
    try:
        ack = kafka.send_and_wait(msg)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, f"could not enqueue the message: {exc}") from exc
    key = f"{ack['topic']}:{ack['partition']}:{ack['offset']}"
    routing = ack.get("routing", {})
    return AnamnesisAccepted(message_id=msg["message_id"], message_key=key, topic=ack["topic"],
                             priority=ack["topic"] == get_settings().topic_priority,
                             routing_method=routing.get("method", "keywords"),
                             suicidal_probability=routing.get("p_suicidal"),
                             priority_threshold=routing.get("threshold"))


@app.get("/anamnesis/{message_key}", response_model=AnamnesisResult, dependencies=[Depends(require_api_key)])
def anamnesis_result(message_key: str):
    """Result of an asynchronously scored anamnesis: 'pending' until a consumer has processed it."""
    if state.writer is None:
        raise HTTPException(503, "prediction store is not available")
    from sqlalchemy import text as sql
    try:
        with state.writer.engine.connect() as conn:
            row = conn.execute(sql("""SELECT disorder_proba, is_disorder_pred, predicted_label, model_version, created_at
                                      FROM ml.predictions WHERE message_key = :k"""), {"k": message_key}).first()
    except Exception as exc:
        raise HTTPException(503, f"prediction store error: {exc}") from exc
    if row is None:
        return AnamnesisResult(status="pending", message_key=message_key)
    return AnamnesisResult(status="done", message_key=message_key, disorder_probability=round(float(row[0]), 4),
                           is_disorder=bool(row[1]), suspected_condition=row[2], model_version=row[3],
                           processed_at=row[4].isoformat())


@app.get("/features/{entity_id}", dependencies=[Depends(require_api_key)])
def features(entity_id: int):
    if state.feature_client is None:
        raise HTTPException(503, "feature store is not available")
    try:
        feats = state.feature_client.get_online_features(entity_id)
    except Exception as exc:
        raise HTTPException(503, f"feature store error: {exc}") from exc
    if feats is None:
        raise HTTPException(404, f"no features for entity {entity_id}")
    return {"entity_id": entity_id, "features": feats}


@app.get("/metrics")
def metrics():
    """Every uvicorn worker has its own counters. With PROMETHEUS_MULTIPROC_DIR set they are kept in shared
    files and summed here; otherwise Prometheus would see a different worker's numbers on each scrape."""
    if os.getenv("PROMETHEUS_MULTIPROC_DIR"):
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
