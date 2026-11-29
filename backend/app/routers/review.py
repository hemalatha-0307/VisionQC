from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlmodel import Session

from app.db import get_session
from app.services.inspections_service import pending_defects

router = APIRouter(tags=["review"])


@router.get("/review/queue")
def review_queue(session: Session = Depends(get_session)) -> list[dict]:
    return pending_defects(session)


@router.get("/review-queue")  # alias matching frontend/src/api/review.ts's current mock-era path
def review_queue_alias(session: Session = Depends(get_session)) -> list[dict]:
    return pending_defects(session)
