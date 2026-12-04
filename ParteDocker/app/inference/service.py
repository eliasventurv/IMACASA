"""Servicio de inferencia real con el modelo YOLO11s-seg v1.

El modelo no es thread-safe: todas las llamadas a `predecir` se serializan
con un lock. El modelo se carga una sola vez al arrancar la aplicación.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from app.inference.inferencia import Detector


class ModelService:
    def __init__(self, model_path: str, config_path: str) -> None:
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo en {self.model_path}. "
                "Revisa MODEL_PATH o el volumen ./model:/app/model."
            )
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"No se encontró la configuración en {self.config_path}. Revisa MODEL_CONFIG_PATH."
            )

        self.config: dict[str, Any] = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.mode = str(self.config.get("mode", "b"))
        self.detector = Detector(str(self.model_path), str(self.config_path))
        self._lock = threading.Lock()

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model_version": self.config.get("model_version", "v1"),
            "base_model": self.config.get("base_model", "yolo11s-seg.pt"),
            "mode": self.mode,
            "conf_threshold": float(self.config.get("conf_threshold", 0.45)),
            "data_version": self.config.get("data_version", "desconocida"),
            "trained_on": self.config.get("trained_on"),
        }

    def predict(self, image_bytes: bytes) -> dict[str, Any]:
        with self._lock:
            return self.detector.predecir(image_bytes)
