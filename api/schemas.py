"""Request / response models with validation."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_TEXT_CHARS = 20_000


class PredictRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "text": "I can't sleep, I feel empty and nothing makes sense anymore.", "patient_id": 12345,
        "consent_to_store": False}})

    text: str = Field(..., min_length=3, max_length=MAX_TEXT_CHARS, description="Anamnesis / patient statement")
    patient_id: int | None = Field(None, ge=0, description="Optional entity id (feature store key)")
    consent_to_store: bool = Field(False, description="Store the (pseudonymised, text-free) result for later "
                                                      "analysis. Without consent nothing is persisted.")

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not any(ch.isalpha() for ch in v):
            raise ValueError("text must contain letters")
        return v


class BatchPredictRequest(BaseModel):
    items: list[PredictRequest] = Field(..., min_length=1, max_length=100)


class PredictResponse(BaseModel):
    disorder_probability: float = Field(..., ge=0, le=1)
    is_disorder: bool
    risk_level: Literal["low", "medium", "high"]
    suspected_condition: Literal["Normal", "Anxiety", "Depression", "Suicidal"]
    condition_probabilities: dict[str, float]
    model_version: str
    threshold: float
    latency_ms: float
    features: dict[str, float]
    explanation: list[dict] = Field(default_factory=list,
                                    description="Top features that drove this prediction (TreeSHAP, log-odds)")
    stored: bool = False
    disclaimer: str = "Screening support tool, not a medical diagnosis. Positive results require clinician review."


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    total_latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None
    redis: bool


class ReloadResponse(BaseModel):
    previous_version: str | None
    model_version: str
    threshold: float


class ModelInfo(BaseModel):
    model_version: str
    algorithm: str
    threshold: float
    metrics: dict
    latency_ms: dict | None = None
