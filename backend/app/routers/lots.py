from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel
from sqlmodel import Session, select

from app.db import get_session
from app.models_db import Inspection, Lot
from app.services.inspections_service import load_result_dict
from app.services.lots_service import generate_lot_name, list_lot_summaries, summarize_lot

router = APIRouter(prefix="/lots", tags=["lots"])


class CreateLotRequest(BaseModel):
    product_id: str
    name: str | None = None


@router.post("", status_code=201)
def create_lot(body: CreateLotRequest, session: Session = Depends(get_session)) -> dict:
    name = body.name.strip() if body.name and body.name.strip() else generate_lot_name(session, body.product_id)
    lot = Lot(
        id=f"lot_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}",
        name=name,
        product_id=body.product_id,
        created_at=datetime.now(timezone.utc),
    )
    session.add(lot)
    session.commit()
    return summarize_lot(session, lot)


@router.get("")
def get_lots(session: Session = Depends(get_session)) -> list[dict]:
    return list_lot_summaries(session)


@router.get("/{lot_id}")
def get_lot(lot_id: str, session: Session = Depends(get_session)) -> dict:
    lot = session.get(Lot, lot_id)
    if lot is None:
        raise HTTPException(404, f"Lot '{lot_id}' not found.")
    rows = session.exec(select(Inspection).where(Inspection.lot_id == lot_id).order_by(Inspection.created_at)).all()
    inspections = [load_result_dict(session, r.id) for r in rows]
    return {"summary": summarize_lot(session, lot), "inspections": inspections}


@router.get("/{lot_id}/report.csv")
def lot_report_csv(lot_id: str, session: Session = Depends(get_session)) -> Response:
    lot = session.get(Lot, lot_id)
    if lot is None:
        raise HTTPException(404, f"Lot '{lot_id}' not found.")
    summary = summarize_lot(session, lot)
    header = "id,product,created_at,total,passed,rejected,errors,yield_pct"
    row = ",".join(
        str(summary[k]) for k in ("id", "product", "created_at", "total", "passed", "rejected", "errors", "yield_pct")
    )
    csv_text = f"{header}\n{row}\n"
    return Response(
        content=csv_text, media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{lot_id}.csv"'},
    )
