from __future__ import annotations

import os
from pathlib import Path

import cv2
import pytest
import yaml

BACKEND_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = BACKEND_ROOT.parent / "data" / "arduino_uno_pcb"

# Must be set before app.db (and therefore app.main) is ever imported, so the
# API tests use an isolated SQLite file instead of the real visionqc.db.
TEST_DB_PATH = BACKEND_ROOT / "visionqc_test.db"
os.environ["VISIONQC_DB_PATH"] = str(TEST_DB_PATH)


@pytest.fixture(scope="session", autouse=True)
def _clean_test_db():
    TEST_DB_PATH.unlink(missing_ok=True)
    yield
    try:
        TEST_DB_PATH.unlink(missing_ok=True)
    except OSError:
        pass  # SQLite may still hold the file open briefly on Windows; harmless.


@pytest.fixture(scope="session")
def cfg() -> dict:
    return yaml.safe_load((BACKEND_ROOT / "config.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def library(cfg: dict):
    from app.core.products import ProductLibrary

    return ProductLibrary(BACKEND_ROOT / "products", cfg)


@pytest.fixture(scope="session")
def reference_gray():
    return cv2.imread(str(DATA_ROOT / "reference.png"), cv2.IMREAD_UNCHANGED)


@pytest.fixture()
def media_root(tmp_path: Path) -> Path:
    return tmp_path / "media"


@pytest.fixture(scope="session")
def client(_clean_test_db):
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client
