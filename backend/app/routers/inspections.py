from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel
from sqlmodel import Session, select

from app.db import get_session
from app.models_db import Inspection
from app.schemas import InspectionResult
from app.services.inspections_service import (
    defects_csv,
    load_result_dict,
    record_review,
)

router = APIRouter(prefix="/inspections", tags=["inspections"])


class ReviewRequest(BaseModel):
    verdict: str  # "confirmed" | "false_alarm"


@router.get("")
def list_inspections(
    status: str | None = None,
    product_id: str | None = None,
    lot_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
    session: Session = Depends(get_session),
) -> dict:
    query = select(Inspection)
    if status:
        query = query.where(Inspection.status == status)
    if product_id:
        query = query.where(Inspection.product_id == product_id)
    if lot_id:
        query = query.where(Inspection.lot_id == lot_id)

    all_rows = session.exec(query.order_by(Inspection.created_at.desc())).all()
    page = all_rows[offset : offset + limit]
    items = []
    for row in page:
        result_dict = load_result_dict(session, row.id)
        if result_dict is not None:
            items.append(result_dict)
    return {"total": len(all_rows), "limit": limit, "offset": offset, "items": items}


@router.get("/{inspection_id}", response_model=InspectionResult)
def get_inspection(inspection_id: str, session: Session = Depends(get_session)) -> dict:
    result_dict = load_result_dict(session, inspection_id)
    if result_dict is None:
        raise HTTPException(404, f"Inspection '{inspection_id}' not found.")
    return result_dict


@router.post("/{inspection_id}/defects/{defect_id}/review")
def review_defect(
    inspection_id: str, defect_id: int, body: ReviewRequest, session: Session = Depends(get_session)
) -> dict:
    if body.verdict not in ("confirmed", "false_alarm"):
        raise HTTPException(400, "verdict must be 'confirmed' or 'false_alarm'.")
    if session.get(Inspection, inspection_id) is None:
        raise HTTPException(404, f"Inspection '{inspection_id}' not found.")

    record_review(session, inspection_id, defect_id, body.verdict)
    return {"inspection_id": inspection_id, "defect_id": defect_id, "verdict": body.verdict}


@router.get("/{inspection_id}/report.csv")
def inspection_report_csv(inspection_id: str, session: Session = Depends(get_session)) -> Response:
    result_dict = load_result_dict(session, inspection_id)
    if result_dict is None:
        raise HTTPException(404, f"Inspection '{inspection_id}' not found.")
    csv_text = defects_csv(result_dict)
    return Response(
        content=csv_text, media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{inspection_id}.csv"'},
    )
