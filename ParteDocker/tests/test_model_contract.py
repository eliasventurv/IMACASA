"""Pruebas de regresión del modelo contra los samples de la entrega.

Se comparan verdict y número de detecciones (lo que pide la hoja de
indicaciones). inference_ms y las coordenadas exactas varían por máquina.
"""

from __future__ import annotations

import json

import pytest


@pytest.fixture(scope="module")
def expected(samples_dir):
    return json.loads((samples_dir / "resultados_esperados.json").read_text("utf-8"))


def test_los_tres_samples_existen(samples_dir, expected):
    for name in expected:
        assert (samples_dir / name).is_file(), f"Falta el sample {name}"


@pytest.mark.parametrize(
    "name",
    [
        "defecto_remache_mal_prensado.jpg",
        "ok_machete_sin_defecto.jpg",
        "falla_abertura_mango_plastico.jpg",
    ],
)
def test_contrato_por_sample(client, auth, samples_dir, expected, name):
    referencia = expected[name]
    image = (samples_dir / name).read_bytes()

    response = client.post(
        "/predict",
        files={"file": (name, image, "image/jpeg")},
        auth=auth,
    )
    assert response.status_code == 200
    data = response.json()

    assert data["verdict"] == referencia["verdict"], name
    assert len(data["detections"]) == len(referencia["detections"]), name
    assert data["mode"] == referencia["mode"], name
    assert data["image_size"] == referencia["image_size"], name
    # La confianza puede variar unas centésimas entre versiones de torch.
    assert data["confidence"] == pytest.approx(referencia["confidence"], abs=0.02), name


def test_la_falla_conocida_sigue_siendo_ok(client, auth, samples_dir):
    image = (samples_dir / "falla_abertura_mango_plastico.jpg").read_bytes()
    response = client.post(
        "/predict",
        files={"file": ("falla.jpg", image, "image/jpeg")},
        auth=auth,
    )
    assert response.status_code == 200
    # Documentado: el modelo no detecta la abertura del mango plástico.
    assert response.json()["verdict"] == "OK"
    assert response.json()["detections"] == []
