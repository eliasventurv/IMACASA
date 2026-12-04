"""Configuración del servicio mediante variables de entorno."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _get_env(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _get_int(name: str, default: int) -> int:
    value = _get_env(name, str(default))
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} debe ser un entero") from exc


def _get_float(name: str, default: float) -> float:
    value = _get_env(name, str(default))
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} debe ser un número") from exc


@dataclass(frozen=True)
class Settings:
    # Autenticación HTTP Basic para /info, /predict y /stats
    auth_user: str = _get_env("AUTH_USER", "change_me")
    auth_pass: str = _get_env("AUTH_PASS", "change_me")

    # Metadatos expuestos por /info
    team_name: str = _get_env("TEAM_NAME", "Equipo PC10 - IMACASA Vision")
    station: str = _get_env("STATION", "PC10")
    app_version: str = _get_env("APP_VERSION", "1.0.0")

    # Modelo real (YOLO11s-seg, modo b). No cambiar el umbral ni imgsz:
    # ambos salen de la validación cruzada y viven en model_config.json.
    model_mode: str = _get_env("MODEL_MODE", "b").lower()
    model_path: str = _get_env("MODEL_PATH", "model/best.pt")
    model_config_path: str = _get_env("MODEL_CONFIG_PATH", "model/model_config.json")

    # Límite de subida: al menos 10 MB (fotos de celular de 1-3 MB).
    max_upload_bytes: int = _get_int("MAX_UPLOAD_BYTES", 10 * 1024 * 1024)

    # Log de predicciones para trazabilidad y monitoreo.
    log_path: str = _get_env("LOG_PATH", "logs/predictions.jsonl")
    # Decisiones de QA (confirmar/corregir): son las etiquetas del próximo reentrenamiento.
    feedback_log_path: str = _get_env("FEEDBACK_LOG_PATH", "logs/feedback.jsonl")

    # Zona gris: un OK con score máximo >= este valor se marca para revisión manual
    # en el log y en /stats (no cambia el veredicto ni el contrato de /predict).
    review_threshold: float = _get_float("REVIEW_THRESHOLD", 0.20)

    port: int = _get_int("PORT", 8000)

    def validate(self) -> None:
        if self.model_mode not in {"a", "b", "c"}:
            raise ValueError("MODEL_MODE debe ser 'a', 'b' o 'c'")
        if self.max_upload_bytes < 1:
            raise ValueError("MAX_UPLOAD_BYTES debe ser positivo")
        if not 0.0 <= self.review_threshold <= 1.0:
            raise ValueError("REVIEW_THRESHOLD debe estar entre 0 y 1")


settings = Settings()
settings.validate()
