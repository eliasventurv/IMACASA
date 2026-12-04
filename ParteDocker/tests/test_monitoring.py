"""Trazabilidad y zona gris del log de predicciones."""

from __future__ import annotations

import hashlib
import json

import pytest

from app import monitoring

META = {"model_version": "v1", "data_version": "MachetIA 2 v3", "conf_threshold": 0.45}


@pytest.mark.parametrize(
    ("verdict", "confidence", "esperado"),
    [
        ("OK", 1.0, False),  # score 0.00: OK limpio
        ("OK", 0.85, False),  # score 0.15: por debajo de la zona gris
        ("OK", 0.70, True),  # score 0.30: zona gris, revisión manual
        ("DEFECTO", 0.83, False),  # DEFECTO ya va a QA, no es zona gris
    ],
)
def test_zona_gris(verdict, confidence, esperado):
    result = {"verdict": verdict, "confidence": confidence}
    assert monitoring.needs_manual_review(result, 0.20) is esperado


def test_log_registra_version_hash_y_revision(tmp_path):
    log = tmp_path / "pred.jsonl"
    imagen = b"bytes de una foto"
    result = {
        "verdict": "OK",
        "confidence": 0.7,
        "detections": [],
        "image_size": [10, 10],
        "inference_ms": 5.0,
    }

    monitoring.log_prediction(result, META, str(log), image_bytes=imagen, review_threshold=0.2)
    record = json.loads(log.read_text(encoding="utf-8").strip())

    assert record["model_version"] == "v1"
    assert record["data_version"] == "MachetIA 2 v3"
    assert record["image_sha256"] == hashlib.sha256(imagen).hexdigest()
    assert record["max_score"] == pytest.approx(0.3)
    assert record["revision_manual"] is True

    resumen = monitoring.summary(str(log))
    assert resumen["total"] == 1
    assert resumen["revision_manual"] == 1
