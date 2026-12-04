"""Servicio de inferencia para la entrega final.

Endpoints requeridos:
- GET /health  (sin auth)
- GET /info    (con auth)
- POST /predict (con auth, multipart/form-data, campo file)

Extras de demo/monitoreo:
- GET /stats     (con auth)
- POST /feedback (con auth): QA confirma o corrige el veredicto
- GET /        (interfaz mínima)
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import UnidentifiedImageError

from app import monitoring
from app.auth import require_basic_auth
from app.config import settings
from app.inference.service import ModelService
from app.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    InfoResponse,
    PredictResponse,
)

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    service = ModelService(settings.model_path, settings.model_config_path)

    if service.mode != settings.model_mode:
        raise ValueError(
            "MODEL_MODE no coincide con model_config.json: "
            f"config={service.mode!r}, env={settings.model_mode!r}. "
            "El modelo v1 es modo b."
        )

    app.state.model_service = service
    logger.info(
        "Modelo cargado: version=%s base=%s mode=%s threshold=%s",
        service.metadata["model_version"],
        service.metadata["base_model"],
        service.metadata["mode"],
        service.metadata["conf_threshold"],
    )
    yield


app = FastAPI(
    title="IMACASA Inference API",
    version=settings.app_version,
    description="API de inferencia (YOLO11s-seg v1, modo b) para PC10.",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory="app/static"), name="static")
app.mount("/samples", StaticFiles(directory="samples"), name="samples")


def _service(request: Request) -> ModelService:
    return request.app.state.model_service


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse("app/static/index.html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/info", response_model=InfoResponse)
def info(
    request: Request,
    _: str = Depends(require_basic_auth),
) -> InfoResponse:
    service = _service(request)
    metadata = service.metadata
    return InfoResponse(
        team=settings.team_name,
        station=settings.station,
        version=settings.app_version,
        mode=metadata["mode"],
        model=metadata["model_version"],
        base_model=metadata["base_model"],
        data_version=metadata["data_version"],
        conf_threshold=metadata["conf_threshold"],
        review_threshold=settings.review_threshold,
        trained_on=metadata.get("trained_on"),
        timestamp=datetime.now(UTC).isoformat(),
    )


@app.post("/predict", response_model=PredictResponse, response_model_exclude_none=True)
async def predict(
    request: Request,
    file: UploadFile = File(...),
    _: str = Depends(require_basic_auth),
) -> dict:
    content = await file.read(settings.max_upload_bytes + 1)

    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Archivo vacío")
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                f"La imagen supera el límite de {settings.max_upload_bytes // (1024 * 1024)} MB"
            ),
        )

    service = _service(request)
    try:
        result = service.predict(content)
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Archivo de imagen inválido",
        ) from exc
    except Exception as exc:
        logger.exception("Fallo de inferencia")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Fallo de inferencia",
        ) from exc

    monitoring.log_prediction(
        result,
        service.metadata,
        settings.log_path,
        image_bytes=content,
        review_threshold=settings.review_threshold,
    )
    return result


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(
    request: Request,
    body: FeedbackRequest,
    _: str = Depends(require_basic_auth),
) -> FeedbackResponse:
    """QA confirma o corrige el veredicto: humano en el bucle y etiquetas para reentrenar."""
    try:
        agreement = monitoring.log_feedback(
            body.model_dump(), _service(request).metadata, settings.feedback_log_path
        )
    except OSError as exc:
        logger.exception("No se pudo guardar el feedback")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="No se pudo guardar la decisión de QA",
        ) from exc
    return FeedbackResponse(status="ok", agreement=agreement)


@app.get("/stats")
def stats(_: str = Depends(require_basic_auth)) -> dict:
    return {
        **monitoring.summary(settings.log_path),
        **monitoring.feedback_summary(settings.feedback_log_path),
    }
