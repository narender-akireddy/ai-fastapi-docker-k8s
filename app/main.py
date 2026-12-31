"""Sentiment inference service: FastAPI app + Prometheus metrics."""
from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.model import MODEL_VERSION, SentimentModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("inference")

# A client-supplied request id ends up in every log line and back out in a
# response header, so only echo ids that look like ids. Anything else
# (very long, spaces, punctuation soup) gets replaced with a fresh uuid
# rather than polluting the logs.
_REQUEST_ID_OK = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

# The method label has the same cardinality problem the endpoint label
# had: servers accept extension methods, so a scanner could mint a new
# http_requests_total series per invented method. Anything outside the
# standard set collapses to "other" in metrics (logs keep the real one).
_KNOWN_METHODS = frozenset(
    {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
)


def _log_path(path: str) -> str:
    # The decoded path can carry spaces and control characters from
    # percent-encoding (%20, %09, ...). Logged raw, a space breaks the
    # key=value shape of the log line and control characters can forge
    # or garble lines in log viewers. Percent-encode for the log only;
    # routing still sees the real path.
    return quote(path, safe="/")[:200]

model = SentimentModel()

SERVICE_VERSION = "1.0.0"
_started_at = time.time()

REQUEST_COUNT = Counter(
    "http_requests_total", "Total HTTP requests", ["method", "endpoint", "status"]
)
HTTP_DURATION = Histogram(
    "http_request_duration_seconds", "HTTP request duration in seconds",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
PREDICT_LATENCY = Histogram(
    "predict_latency_seconds", "Latency of /predict in seconds",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
PREDICTIONS_TOTAL = Counter(
    "predictions_total", "Predictions served, by predicted label", ["label"]
)
PREDICT_CONFIDENCE = Histogram(
    "predict_confidence", "Prediction confidence by label", ["label"],
    buckets=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)
PREDICT_BATCH_SIZE = Histogram(
    "predict_batch_size", "Items per /predict/batch request",
    buckets=(1, 2, 5, 10, 25, 50, 100),
)
PREDICT_TEXT_LENGTH = Histogram(
    "predict_text_length_chars", "Input text length in characters, per prediction",
    buckets=(10, 25, 50, 100, 250, 500, 1000, 2000),
)
MODEL_READY = Gauge(
    "model_ready", "1 when the model is loaded and predictions will succeed, else 0"
)
INFLIGHT_REQUESTS = Gauge(
    "inflight_requests", "Requests currently being served"
)
PREDICT_ERRORS = Counter(
    "predict_errors_total",
    "Prediction requests rejected or failed during inference, by endpoint",
    ["endpoint"],
)


def _record_prediction(
    label: str, confidence: float, latency_seconds: float, text: str
) -> None:
    # One place for the per-prediction metrics. The three predict
    # endpoints used to each carry their own copy of this block, and
    # the copies kept drifting apart (explain missing the latency
    # histogram, that kind of thing).
    PREDICT_LATENCY.observe(latency_seconds)
    PREDICT_TEXT_LENGTH.observe(len(text))
    PREDICTIONS_TOTAL.labels(label=label).inc()
    PREDICT_CONFIDENCE.labels(label=label).observe(confidence)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model.load()
    MODEL_READY.set(1 if model.ready else 0)
    yield


app = FastAPI(
    title="ai-inference-service",
    description="Containerized sentiment-classification inference service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a request id, count the request, and log one line per call."""
    incoming_id = request.headers.get("X-Request-ID", "")
    request_id = incoming_id if _REQUEST_ID_OK.match(incoming_id) else uuid.uuid4().hex
    method_label = request.method if request.method in _KNOWN_METHODS else "other"
    started = time.perf_counter()
    # in-flight depth separates "slow model" from "too many callers"
    INFLIGHT_REQUESTS.inc()
    try:
        response = await call_next(request)
    except Exception:
        # Build the 500 here instead of re-raising: Starlette's outer
        # error handler would answer without the X-Request-ID header,
        # which is exactly the response a caller needs it on to match
        # their report to the log line below.
        route = request.scope.get("route")
        endpoint = route.path if route is not None else "unmatched"
        REQUEST_COUNT.labels(
            method=method_label, endpoint=endpoint, status="500"
        ).inc()
        HTTP_DURATION.labels(endpoint=endpoint).observe(
            time.perf_counter() - started
        )
        logger.exception(
            "request_id=%s method=%s path=%s unhandled handler error",
            request_id, request.method, _log_path(request.url.path),
        )
        response = JSONResponse(
            status_code=500, content={"detail": "Internal Server Error"}
        )
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        INFLIGHT_REQUESTS.dec()
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    # label by route template, not raw path — raw paths blow up
    # Prometheus cardinality; unmatched requests collapse to one series
    route = request.scope.get("route")
    endpoint = route.path if route is not None else "unmatched"
    REQUEST_COUNT.labels(
        method=method_label,
        endpoint=endpoint,
        status=str(response.status_code),
    ).inc()
    # per-route latency for every endpoint, not just inference
    HTTP_DURATION.labels(endpoint=endpoint).observe(
        (time.perf_counter() - started)
    )
    logger.info(
        "request_id=%s method=%s path=%s status=%s latency_ms=%s",
        request_id, request.method, _log_path(request.url.path),
        response.status_code, latency_ms,
    )
    return response


# The TF-IDF vectorizer's default token pattern only keeps runs of two
# or more word characters, so text without one ("!!!", "a", "a b c")
# tokenizes to nothing and would score a coin-flip 0.5 off the
# intercept. That is a client error, not a prediction. Unknown *words*
# still pass: they are content the model just doesn't know.
_SCORABLE_TOKEN = re.compile(r"\b\w\w+\b")


def _check_scorable(value: str, what: str) -> None:
    if not value.strip():
        raise ValueError(f"{what} must not be blank")
    if not _SCORABLE_TOKEN.search(value):
        raise ValueError(
            f"{what} must contain at least one word of two or more characters"
        )


class PredictRequest(BaseModel):
    # no optional fields exist, so an unknown key is always a client
    # typo; ignoring it would answer a request the caller didn't send
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=2000, description="Text to classify")

    @field_validator("text")
    @classmethod
    def text_must_be_scorable(cls, value: str) -> str:
        # min_length=1 alone lets whitespace-only strings through
        _check_scorable(value, "text")
        return value


class PredictResponse(BaseModel):
    label: str
    confidence: float
    model_version: str
    latency_ms: float


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    texts: list[str] = Field(..., min_length=1, max_length=100)

    @field_validator("texts")
    @classmethod
    def items_must_be_valid(cls, values: list[str]) -> list[str]:
        # same per-item rules as single /predict
        for value in values:
            _check_scorable(value, "batch items")
            if len(value) > 2000:
                raise ValueError("batch items must be at most 2000 characters")
        return values


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]
    # summary so callers don't have to tally the results themselves
    count: int
    label_counts: dict[str, int]
    total_latency_ms: float


class ExplainResponse(BaseModel):
    label: str
    confidence: float
    top_tokens: list[dict]
    model_version: str
    latency_ms: float


class ModelInfoResponse(BaseModel):
    model_version: str
    ready: bool
    labels: list[str]
    train_samples: int
    train_seconds: float
    vocabulary_size: int
    classifier: str


@app.get("/")
def root():
    return {
        "service": "ai-inference-service",
        "model": MODEL_VERSION,
        "model_ready": model.ready,
        "endpoints": ["/health", "/ready", "/version", "/model/info", "/predict", "/predict/batch", "/predict/explain", "/metrics"],
    }


@app.get("/version")
def version():
    """Service/model version + uptime, for rollout checks."""
    return {
        "service": "ai-inference-service",
        "service_version": SERVICE_VERSION,
        "model_version": MODEL_VERSION,
        "model_ready": model.ready,
        "uptime_seconds": round(time.time() - _started_at, 1),
    }


@app.get("/health")
def health():
    """Liveness probe: the process is up. Does not check the model."""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Readiness probe: the model is loaded and predictions will succeed."""
    if not model.ready:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ready", "model": MODEL_VERSION}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, response: Response):
    if not model.ready:
        PREDICT_ERRORS.labels(endpoint="/predict").inc()
        raise HTTPException(status_code=503, detail="model not loaded")
    response.headers["X-Model-Version"] = MODEL_VERSION
    started = time.perf_counter()
    try:
        label, confidence = model.predict(req.text)
    except Exception:
        # the middleware counts the 500; this counter is the
        # predict-specific signal an alert would watch, so it has to
        # see inference failures too, not just not-ready rejections
        PREDICT_ERRORS.labels(endpoint="/predict").inc()
        raise
    latency = time.perf_counter() - started
    _record_prediction(label, confidence, latency, req.text)
    return PredictResponse(
        label=label,
        confidence=round(confidence, 4),
        model_version=MODEL_VERSION,
        latency_ms=round(latency * 1000, 2),
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest, response: Response):
    if not model.ready:
        PREDICT_ERRORS.labels(endpoint="/predict/batch").inc()
        raise HTTPException(status_code=503, detail="model not loaded")
    response.headers["X-Model-Version"] = MODEL_VERSION
    PREDICT_BATCH_SIZE.observe(len(req.texts))
    batch_started = time.perf_counter()
    try:
        predictions = model.predict_batch(req.texts)
    except Exception:
        # one error count per failed request; the batch scores in a
        # single model call, so a failure counts nothing in
        # predictions_total rather than a partial tally
        PREDICT_ERRORS.labels(endpoint="/predict/batch").inc()
        raise
    batch_latency = time.perf_counter() - batch_started
    # per-item latency is the batch time split evenly — items are
    # scored together now, so there is no honest per-item timing
    item_latency = batch_latency / len(req.texts)
    results = []
    for text, (label, confidence) in zip(req.texts, predictions):
        _record_prediction(label, confidence, item_latency, text)
        results.append(
            PredictResponse(
                label=label,
                confidence=round(confidence, 4),
                model_version=MODEL_VERSION,
                latency_ms=round(item_latency * 1000, 2),
            )
        )
    label_counts: dict[str, int] = {}
    for item in results:
        label_counts[item.label] = label_counts.get(item.label, 0) + 1
    return BatchPredictResponse(
        results=results,
        count=len(results),
        # sorted keys keep the output shape deterministic
        label_counts=dict(sorted(label_counts.items())),
        total_latency_ms=round((time.perf_counter() - batch_started) * 1000, 2),
    )


@app.post("/predict/explain", response_model=ExplainResponse)
def predict_explain(
    req: PredictRequest,
    response: Response,
    top_k: int = Query(5, ge=1, le=20, description="How many top tokens to return"),
):
    """Like /predict, plus the tokens that drove the decision."""
    if not model.ready:
        PREDICT_ERRORS.labels(endpoint="/predict/explain").inc()
        raise HTTPException(status_code=503, detail="model not loaded")
    response.headers["X-Model-Version"] = MODEL_VERSION
    started = time.perf_counter()
    try:
        label, confidence, tokens = model.explain(req.text, top_k=top_k)
    except Exception:
        PREDICT_ERRORS.labels(endpoint="/predict/explain").inc()
        raise
    latency = time.perf_counter() - started
    _record_prediction(label, confidence, latency, req.text)
    return ExplainResponse(
        label=label,
        confidence=round(confidence, 4),
        top_tokens=tokens,
        model_version=MODEL_VERSION,
        latency_ms=round(latency * 1000, 2),
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    """Model metadata: version, labels, training stats, vocabulary size."""
    return ModelInfoResponse(**model.info())


@app.get("/metrics")
def metrics():
    # refresh at scrape time so the gauge can't drift from model state
    MODEL_READY.set(1 if model.ready else 0)
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
