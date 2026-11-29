"""FastAPI dependencies for app-wide state set up in main.py's lifespan."""
from __future__ import annotations

from pathlib import Path

from fastapi import Request

from app.core.products import ProductLibrary


def get_config(request: Request) -> dict:
    return request.app.state.config


def get_library(request: Request) -> ProductLibrary:
    return request.app.state.library


def get_media_root(request: Request) -> Path:
    return request.app.state.media_root
