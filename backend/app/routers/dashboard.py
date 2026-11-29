from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlmodel import Session

from app.core.products import ProductLibrary
from app.db import get_session
from app.deps import get_library
from app.services.dashboard_service import build_dashboard_stats

router = APIRouter(tags=["dashboard"])


@router.get("/dashboard")
def dashboard(session: Session = Depends(get_session), library: ProductLibrary = Depends(get_library)) -> dict:
    return build_dashboard_stats(session, library)
