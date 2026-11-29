from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.core.anomaly.features import configure_torch_threads
from app.core.products import ProductLibrary
from app.db import init_db
from app.routers import dashboard, health, inspect, inspections, lots, metrics, products, review

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
PRODUCTS_DIR = ROOT / "products"
MEDIA_ROOT = ROOT / "media"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    configure_torch_threads(app.state.config.get("torch_threads", {}).get("api", 1))
    app.state.library = ProductLibrary(PRODUCTS_DIR, app.state.config)
    app.state.media_root = MEDIA_ROOT
    MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
    init_db()
    yield


app = FastAPI(title="VisionQC API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": {"code": status_code, "message": message}})


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return _error_response(exc.status_code, str(exc.detail))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return _error_response(422, "Invalid request.")


MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=MEDIA_ROOT), name="media")

API_PREFIX = "/api"
app.include_router(health.router, prefix=API_PREFIX)
app.include_router(products.router, prefix=API_PREFIX)
app.include_router(inspect.router, prefix=API_PREFIX)
app.include_router(inspections.router, prefix=API_PREFIX)
app.include_router(lots.router, prefix=API_PREFIX)
app.include_router(review.router, prefix=API_PREFIX)
app.include_router(dashboard.router, prefix=API_PREFIX)
app.include_router(metrics.router, prefix=API_PREFIX)
