"""Contrato HTTP de la API: /health, /info y /predict (modo b)."""

from __future__ import annotations

import io

import pytest
from PIL import Image


def _png_bytes(width: int = 32, height: int = 32) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (128, 128, 128)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_sin_auth(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_interfaz_minima_servida(client):
    index = client.get("/")
    assert index.status_code == 200
    assert "IMACASA" in index.text
    assert "/static/app.js" in index.text

    script = client.get("/static/app.js")
    assert script.status_code == 200
    assert "/predict" in script.text


def test_samples_estaticos_servidos(client):
    response = client.get("/samples/resultados_esperados.json")
    assert response.status_code == 200
    assert "defecto_remache_mal_prensado.jpg" in response.text


@pytest.mark.parametrize("path", ["/info", "/stats"])
def test_get_protegidos_sin_credenciales(client, path):
    response = client.get(path)
    assert response.status_code == 401
    assert response.headers.get("www-authenticate", "").lower().startswith("basic")


@pytest.mark.parametrize("path", ["/info", "/stats"])
def test_get_protegidos_con_credenciales_malas(client, path):
    response = client.get(path, auth=("nadie", "nada"))
    assert response.status_code == 401


def test_predict_sin_credenciales(client):
    response = client.post("/predict", files={"file": ("x.png", _png_bytes(), "image/png")})
    assert response.status_code == 401


def test_predict_con_credenciales_malas(client):
    response = client.post(
        "/predict",
        files={"file": ("x.png", _png_bytes(), "image/png")},
        auth=("nadie", "nada"),
    )
    assert response.status_code == 401


def test_info_devuelve_metadatos_del_modelo(client, auth):
    response = client.get("/info", auth=auth)
    assert response.status_code == 200
    data = response.json()

    assert data["mode"] == "b"
    assert data["model"] == "v1"
    assert data["base_model"] == "yolo11s-seg.pt"
    assert data["conf_threshold"] == 0.45
    assert data["station"] == "PC10"
    assert data["team"] == "Equipo Test"
    assert data["data_version"]
    assert data["timestamp"]


def test_predict_foto_de_defecto(client, auth, samples_dir):
    image = (samples_dir / "defecto_remache_mal_prensado.jpg").read_bytes()
    response = client.post(
        "/predict",
        files={"file": ("defecto.jpg", image, "image/jpeg")},
        auth=auth,
    )
    assert response.status_code == 200
    data = response.json()

    # Contrato modo b: sin "label" y con bbox x, y, w, h.
    assert data["verdict"] == "DEFECTO"
    assert data["mode"] == "b"
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["image_size"] == [4080, 2296]
    assert data["inference_ms"] > 0
    assert len(data["detections"]) == 2
    for detection in data["detections"]:
        assert set(detection) == {"bbox", "score"}
        assert len(detection["bbox"]) == 4
        assert all(isinstance(value, (int, float)) for value in detection["bbox"])
        assert 0.0 <= detection["score"] <= 1.0


def test_predict_foto_ok(client, auth, samples_dir):
    image = (samples_dir / "ok_machete_sin_defecto.jpg").read_bytes()
    response = client.post(
        "/predict",
        files={"file": ("ok.jpg", image, "image/jpeg")},
        auth=auth,
    )
    assert response.status_code == 200
    data = response.json()

    assert data["verdict"] == "OK"
    assert data["mode"] == "b"
    assert data["detections"] == []
    assert data["image_size"] == [2560, 1440]


def test_predict_imagen_invalida_400(client, auth):
    response = client.post(
        "/predict",
        files={"file": ("nota.txt", b"esto no es una imagen", "text/plain")},
        auth=auth,
    )
    assert response.status_code == 400
    assert "inv" in response.json()["detail"].lower()


def test_predict_archivo_vacio_400(client, auth):
    response = client.post(
        "/predict",
        files={"file": ("vacio.jpg", b"", "image/jpeg")},
        auth=auth,
    )
    assert response.status_code == 400


def test_predict_archivo_demasiado_grande_413(client, auth):
    payload = b"\xff" * (10 * 1024 * 1024 + 10)
    response = client.post(
        "/predict",
        files={"file": ("grande.jpg", payload, "image/jpeg")},
        auth=auth,
    )
    assert response.status_code == 413


def test_predict_sin_archivo_422(client, auth):
    response = client.post("/predict", auth=auth)
    assert response.status_code == 422


def test_stats_acumula_predicciones(client, auth):
    response = client.get("/stats", auth=auth)
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {
        "total",
        "ok",
        "defecto",
        "revision_manual",
        "avg_confidence",
        "avg_inference_ms",
        "last_timestamp",
        "qa_confirmadas",
        "qa_falsos_negativos",
        "qa_falsos_positivos",
    }
    assert data["total"] >= 2


def test_info_expone_umbral_de_revision(client, auth):
    data = client.get("/info", auth=auth).json()
    assert data["review_threshold"] == 0.2


def test_feedback_requiere_auth(client):
    body = {"model_verdict": "OK", "qa_decision": "OK"}
    assert client.post("/feedback", json=body).status_code == 401


def test_feedback_valida_el_cuerpo(client, auth):
    body = {"model_verdict": "QUIZAS", "qa_decision": "OK"}
    assert client.post("/feedback", json=body, auth=auth).status_code == 422


def test_feedback_cuenta_confirmaciones_y_correcciones(client, auth):
    antes = client.get("/stats", auth=auth).json()
    sha = "a" * 64
    respuestas = [
        client.post(
            "/feedback",
            json={"image_sha256": sha, "model_verdict": "DEFECTO", "qa_decision": "DEFECTO"},
            auth=auth,
        ),
        client.post(
            "/feedback",
            json={"model_verdict": "OK", "qa_decision": "DEFECTO", "max_score": 0.3},
            auth=auth,
        ),
    ]
    assert [r.status_code for r in respuestas] == [200, 200]
    assert [r.json()["agreement"] for r in respuestas] == [True, False]

    despues = client.get("/stats", auth=auth).json()
    assert despues["qa_confirmadas"] == antes["qa_confirmadas"] + 1
    assert despues["qa_falsos_negativos"] == antes["qa_falsos_negativos"] + 1
