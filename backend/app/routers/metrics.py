from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends
from sqlmodel import Session, select

from app.db import get_session
from app.models_db import DefectReview

router = APIRouter(tags=["metrics"])

METRICS_PATH = Path(__file__).resolve().parent.parent.parent / "metrics" / "metrics.json"


@router.get("/metrics")
def metrics(session: Session = Depends(get_session)) -> dict:
    datasets = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}

    reviews = session.exec(select(DefectReview)).all()
    reviewed = len(reviews)
    confirmed = sum(1 for r in reviews if r.verdict == "confirmed")
    false_alarm = sum(1 for r in reviews if r.verdict == "false_alarm")

    return {
        "datasets": datasets,
        "operator_stats": {
            "reviewed": reviewed,
            "confirmed_pct": round((confirmed / reviewed) * 100, 2) if reviewed else 0.0,
            "false_alarm_pct": round((false_alarm / reviewed) * 100, 2) if reviewed else 0.0,
        },
    }
