"""Shared persistence/query logic for inspections, kept out of the routers
so the route handlers stay thin."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone

from sqlmodel import Session, select

from app.models_db import DefectReview, Inspection
from app.schemas import InspectionResult


def persist_inspection(session: Session, result: InspectionResult) -> None:
    critical_count = result.summary.by_severity.get("critical", 0)
    row = Inspection(
        id=result.id,
        created_at=result.created_at,
        product_id=result.product.id if result.product else None,
        lot_id=result.lot_id,
        status=result.status,
        defect_count=result.summary.total,
        critical_count=critical_count,
        total_ms=result.timings_ms.total,
        result_json=result.model_dump_json(),
    )
    session.add(row)
    session.commit()


def get_reviews(session: Session, inspection_id: str) -> dict[int, str]:
    """Latest verdict per defect_id (last write wins)."""
    rows = session.exec(
        select(DefectReview).where(DefectReview.inspection_id == inspection_id).order_by(DefectReview.reviewed_at)
    ).all()
    return {r.defect_id: r.verdict for r in rows}


def merge_reviews(result_dict: dict, reviews: dict[int, str]) -> dict:
    for defect in result_dict.get("defects", []):
        verdict = reviews.get(defect["id"])
        if verdict:
            defect["review"] = verdict
    return result_dict


def load_result_dict(session: Session, inspection_id: str) -> dict | None:
    row = session.get(Inspection, inspection_id)
    if row is None:
        return None
    result_dict = json.loads(row.result_json)
    reviews = get_reviews(session, inspection_id)
    return merge_reviews(result_dict, reviews)


def record_review(session: Session, inspection_id: str, defect_id: int, verdict: str) -> None:
    session.add(
        DefectReview(
            inspection_id=inspection_id,
            defect_id=defect_id,
            verdict=verdict,
            reviewed_at=datetime.now(timezone.utc),
        )
    )
    session.commit()


def pending_defects(session: Session) -> list[dict]:
    """Every defect across every inspection that hasn't been reviewed yet,
    newest inspection first, as ReviewItem-shaped dicts."""
    rows = session.exec(select(Inspection).order_by(Inspection.created_at.desc())).all()
    items: list[dict] = []
    for row in rows:
        result_dict = json.loads(row.result_json)
        reviews = get_reviews(session, row.id)
        product = result_dict.get("product") or {}
        for defect in result_dict.get("defects", []):
            if reviews.get(defect["id"]):
                continue
            crop = result_dict.get("images", {}).get("crops", {}).get(str(defect["id"]))
            items.append(
                {
                    "inspection_id": row.id,
                    "defect_id": defect["id"],
                    "product": product.get("id", row.product_id),
                    "created_at": row.created_at,
                    "type": defect["type"],
                    "severity": defect["severity"],
                    "confidence": defect["confidence"],
                    "review": "pending",
                    "crop": crop or {"reference": "", "test": ""},
                }
            )
    return items


def defects_csv(result_dict: dict) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        ["id", "type", "severity", "x1", "y1", "x2", "y2", "center_mm_x", "center_mm_y", "area_mm2", "confidence", "review"]
    )
    for d in result_dict.get("defects", []):
        writer.writerow(
            [
                d["id"], d["type"], d["severity"],
                *d["box"], d["center_mm"][0], d["center_mm"][1], d["area_mm2"], d["confidence"], d["review"],
            ]
        )
    return buffer.getvalue()
