"""Registro mínimo de predicciones para trazabilidad y monitoreo.

Cada predicción se agrega como una línea JSON con la versión de modelo y de
datos. Sirve para responder con qué versión se produjo un veredicto y para
detectar cambios en la distribución de confianza o en la tasa de defectos.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_lock = threading.Lock()


def max_score(result: dict[str, Any]) -> float | None:
    """Score máximo de la foto: con DEFECTO es `confidence`; con OK es 1 - `confidence`."""
    confidence = result.get("confidence")
    if not isinstance(confidence, (int, float)):
        return None
    if result.get("verdict") == "DEFECTO":
        return float(confidence)
    return round(1.0 - float(confidence), 4)


def needs_manual_review(result: dict[str, Any], review_threshold: float) -> bool:
    """Zona gris: veredicto OK pero con un score entre `review_threshold` y el umbral.

    En validación cruzada las fotos OK nunca pasaron de 0.33 y los remaches detectados
    quedaron en 0.58 o más; lo que cae entre 0.20 y 0.45 lo revisa QA.
    """
    score = max_score(result)
    return result.get("verdict") == "OK" and score is not None and score >= review_threshold


def log_prediction(
    result: dict[str, Any],
    metadata: dict[str, Any],
    log_path: str,
    image_bytes: bytes | None = None,
    review_threshold: float = 0.20,
) -> None:
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "image_sha256": hashlib.sha256(image_bytes).hexdigest() if image_bytes else None,
        "verdict": result.get("verdict"),
        "confidence": result.get("confidence"),
        "max_score": max_score(result),
        "revision_manual": needs_manual_review(result, review_threshold),
        "detections_count": len(result.get("detections") or []),
        "image_size": result.get("image_size"),
        "inference_ms": result.get("inference_ms"),
        "model_version": metadata.get("model_version"),
        "data_version": metadata.get("data_version"),
        "conf_threshold": metadata.get("conf_threshold"),
    }
    try:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        # El log no debe tumbar una predicción válida.
        return


def _append(log_path: str, record: dict[str, Any]) -> None:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_feedback(feedback: dict[str, Any], metadata: dict[str, Any], log_path: str) -> bool:
    """Guarda la decisión de QA junto a la versión del modelo. Devuelve si coincidió."""
    agreement = feedback["model_verdict"] == feedback["qa_decision"]
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        **feedback,
        "agreement": agreement,
        "model_version": metadata.get("model_version"),
        "data_version": metadata.get("data_version"),
    }
    _append(log_path, record)
    return agreement


def feedback_summary(log_path: str) -> dict[str, int]:
    """Conteo de decisiones de QA: confirmaciones y los dos tipos de corrección."""
    counts = {"qa_confirmadas": 0, "qa_falsos_negativos": 0, "qa_falsos_positivos": 0}
    path = Path(log_path)
    if not path.exists():
        return counts
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("agreement"):
                counts["qa_confirmadas"] += 1
            elif record.get("model_verdict") == "OK":
                counts["qa_falsos_negativos"] += 1
            else:
                counts["qa_falsos_positivos"] += 1
    return counts


def summary(log_path: str) -> dict[str, Any]:
    path = Path(log_path)
    if not path.exists():
        return {
            "total": 0,
            "ok": 0,
            "defecto": 0,
            "revision_manual": 0,
            "avg_confidence": None,
            "avg_inference_ms": None,
            "last_timestamp": None,
        }

    total = 0
    ok = 0
    defecto = 0
    revision_manual = 0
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
            if record.get("revision_manual"):
                revision_manual += 1
            if isinstance(record.get("confidence"), (int, float)):
                confidence_sum += float(record["confidence"])
            if isinstance(record.get("inference_ms"), (int, float)):
                inference_sum += float(record["inference_ms"])
            last_timestamp = record.get("timestamp") or last_timestamp

    return {
        "total": total,
        "ok": ok,
        "defecto": defecto,
        "revision_manual": revision_manual,
        "avg_confidence": round(confidence_sum / total, 4) if total else None,
        "avg_inference_ms": round(inference_sum / total, 2) if total else None,
        "last_timestamp": last_timestamp,
    }
