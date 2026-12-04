"""Fixtures compartidas: arranca la app real una sola vez por sesión.

Cargar el modelo tarda unos segundos; por eso el TestClient es de sesión y
mantiene el lifespan abierto (el modelo se instancia una única vez).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "model" / "best.pt"
CONFIG_PATH = BASE_DIR / "model" / "model_config.json"
SAMPLES_DIR = BASE_DIR / "samples"

# Debe fijarse antes de importar app.config.
os.environ.update(
    {
        "AUTH_USER": "test_user",
        "AUTH_PASS": "test_pass",
        "TEAM_NAME": "Equipo Test",
        "STATION": "PC10",
        "APP_VERSION": "1.0.0-test",
        "MODEL_MODE": "b",
        "MODEL_PATH": str(MODEL_PATH),
        "MODEL_CONFIG_PATH": str(CONFIG_PATH),
        "LOG_PATH": str(BASE_DIR / "logs" / "test_predictions.jsonl"),
        "FEEDBACK_LOG_PATH": str(BASE_DIR / "logs" / "test_feedback.jsonl"),
    }
)

# Los mounts de StaticFiles usan rutas relativas a la raíz de ParteDocker.
os.chdir(BASE_DIR)

from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def auth() -> tuple[str, str]:
    return ("test_user", "test_pass")


@pytest.fixture(scope="session")
def samples_dir() -> Path:
    return SAMPLES_DIR
