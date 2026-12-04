"""Registro mínimo de predicciones para trazabilidad y monitoreo.

Cada predicción se agrega como una línea JSON con la versión de modelo y de
datos. Sirve para responder con qué versión se produjo un veredicto y para
detectar cambios en la distribución de confianza o en la tasa de defectos.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_lock = threading.Lock()


def log_prediction(result: dict[str, Any], metadata: dict[str, Any], log_path: str) -> None:
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "verdict": result.get("verdict"),
        "confidence": result.get("confidence"),
        "detections_count": len(result.get("detections") or []),
        "image_size": result.get("image_size"),
        "inference_ms": result.get("inference_ms"),
        "model_version": metadata.get("model_version"),
        "data_version": metadata.get("data_version"),
    }
    try:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        # El log no debe tumbar una predicción válida.
        return


def summary(log_path: str) -> dict[str, Any]:
    path = Path(log_path)
    if not path.exists():
        return {
            "total": 0,
            "ok": 0,
            "defecto": 0,
            "avg_confidence": None,
            "avg_inference_ms": None,
            "last_timestamp": None,
        }

    total = 0
    ok = 0
    defecto = 0
    confidence_sum = 0.0
    inference_sum = 0.0
    last_timestamp = None

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += 1
            if record.get("verdict") == "DEFECTO":
                defecto += 1
            else:
                ok += 1
            if isinstance(record.get("confidence"), (int, float)):
                confidence_sum += float(record["confidence"])
            if isinstance(record.get("inference_ms"), (int, float)):
                inference_sum += float(record["inference_ms"])
            last_timestamp = record.get("timestamp") or last_timestamp

    return {
        "total": total,
        "ok": ok,
        "defecto": defecto,
        "avg_confidence": round(confidence_sum / total, 4) if total else None,
        "avg_inference_ms": round(inference_sum / total, 2) if total else None,
        "last_timestamp": last_timestamp,
    }
