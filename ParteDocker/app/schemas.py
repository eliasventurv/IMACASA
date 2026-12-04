"""Esquemas de respuesta de la API.

El contrato de /predict sigue las indicaciones de la entrega final:
- detections solo en modos b y c
- label solo en modo c
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Detection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bbox: list[float] = Field(..., min_length=4, max_length=4)
    score: float = Field(..., ge=0.0, le=1.0)
    label: str | None = None


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["OK", "DEFECTO"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    mode: Literal["a", "b", "c"]
    detections: list[Detection] | None = None
    image_size: list[int] = Field(..., min_length=2, max_length=2)
    inference_ms: float = Field(..., ge=0.0)


class InfoResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    team: str
    station: str
    version: str
    mode: Literal["a", "b", "c"]
    model: str
    base_model: str
    data_version: str
    conf_threshold: float
    review_threshold: float
    trained_on: str | None = None
    timestamp: str


class FeedbackRequest(BaseModel):
    """Decisión de QA sobre una pieza ya analizada (humano en el bucle)."""

    model_config = ConfigDict(extra="forbid")

    image_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    model_verdict: Literal["OK", "DEFECTO"]
    qa_decision: Literal["OK", "DEFECTO"]
    max_score: float | None = Field(default=None, ge=0.0, le=1.0)
    comment: str | None = Field(default=None, max_length=300)


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    agreement: bool


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
