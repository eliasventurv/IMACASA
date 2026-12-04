"""El registro de modelos debe coincidir con los artefactos que realmente se sirven.

Si alguien cambia best.pt, model_config.json o el manifiesto de datos sin actualizar
model/registry.json, CI falla: así cada veredicto sigue siendo rastreable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BASE_DIR.parent
REGISTRY = json.loads((BASE_DIR / "model" / "registry.json").read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _produccion() -> dict:
    return next(m for m in REGISTRY["models"] if m["model_version"] == REGISTRY["production"])


def test_una_sola_version_en_produccion():
    en_produccion = [m for m in REGISTRY["models"] if m["status"] == "production"]
    assert [m["model_version"] for m in en_produccion] == [REGISTRY["production"]]


def test_hashes_del_modelo_servido():
    modelo = _produccion()
    assert _sha256(BASE_DIR / "model" / "best.pt") == modelo["weights_sha256"]
    assert _sha256(BASE_DIR / "model" / "model_config.json") == modelo["config_sha256"]


def test_config_servido_coincide_con_registro():
    modelo = _produccion()
    config = json.loads((BASE_DIR / "model" / "model_config.json").read_text(encoding="utf-8"))
    assert config["model_version"] == modelo["model_version"]
    assert config["conf_threshold"] == modelo["conf_threshold"]
    assert config["imgsz"] == modelo["imgsz"]


@pytest.mark.parametrize("modelo", REGISTRY["models"], ids=lambda m: m["model_version"])
def test_manifiesto_de_datos(modelo):
    manifiesto = modelo.get("data_manifest")
    assert manifiesto, "cada versión debe apuntar a su manifiesto de datos"
    ruta = REPO_DIR / manifiesto["path"]
    if not ruta.exists():
        pytest.skip("manifiesto fuera del contexto (p. ej. build de Docker)")
    assert _sha256(ruta) == manifiesto["sha256"]
