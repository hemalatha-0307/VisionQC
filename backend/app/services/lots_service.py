from __future__ import annotations

import re

from sqlmodel import Session, select

from app.models_db import Inspection, Lot


_SHORT_CODE_OVERRIDES = {
    "organic_honey_label": "HON",
    "bottle": "BOT",
}


def _product_short_code(product_id: str) -> str:
    """e.g. 'arduino_uno_pcb' -> 'UNO': strip a trailing line suffix, then
    take the last underscore-separated segment as the short product code.
    A few products need an explicit override to keep the code at 3 letters
    (e.g. 'organic_honey_label' would otherwise derive 'HONEY')."""
    if product_id in _SHORT_CODE_OVERRIDES:
        return _SHORT_CODE_OVERRIDES[product_id]
    stripped = re.sub(r"_(pcb|label|object)$", "", product_id)
    parts = [p for p in stripped.split("_") if p]
    code = parts[-1] if parts else product_id
    return code.upper()[:6] or "LOT"


def generate_lot_name(session: Session, product_id: str) -> str:
    code = _product_short_code(product_id)
    prefix = f"LOT-{code}-"
    existing = session.exec(select(Lot).where(Lot.name.like(f"{prefix}%"))).all()  # type: ignore[attr-defined]
    return f"{prefix}{len(existing) + 1:03d}"


def summarize_lot(session: Session, lot: Lot) -> dict:
    rows = session.exec(select(Inspection).where(Inspection.lot_id == lot.id)).all()
    total = len(rows)
    passed = sum(1 for r in rows if r.status == "PASS")
    rejected = sum(1 for r in rows if r.status == "REJECT")
    errors = sum(1 for r in rows if r.status == "ERROR")
    yield_pct = round((passed / total) * 100, 2) if total else 0.0
    return {
        "id": lot.id,
        "name": lot.name,
        "product": lot.product_id,
        "created_at": lot.created_at,
        "total": total,
        "passed": passed,
        "rejected": rejected,
        "errors": errors,
        "yield_pct": yield_pct,
    }


def list_lot_summaries(session: Session) -> list[dict]:
    lots = session.exec(select(Lot).order_by(Lot.created_at.desc())).all()
    return [summarize_lot(session, lot) for lot in lots]


def lot_names_by_id(session: Session, lot_ids: set[str]) -> dict[str, str]:
    if not lot_ids:
        return {}
    lots = session.exec(select(Lot).where(Lot.id.in_(lot_ids))).all()  # type: ignore[attr-defined]
    return {lot.id: lot.name for lot in lots}
