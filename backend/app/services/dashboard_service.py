"""Dashboard aggregation computed from SQLite + the in-memory product
library (for line lookups)."""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone

from sqlmodel import Session, select

from app.core.products import ProductLibrary
from app.models_db import Inspection
from app.services.inspections_service import pending_defects
from app.services.lots_service import lot_names_by_id

LINES = ("pcb", "label", "object")


def build_dashboard_stats(session: Session, library: ProductLibrary, *, recent_limit: int = 10) -> dict:
    rows = session.exec(select(Inspection)).all()
    today = datetime.now(timezone.utc).date()

    inspections_today = sum(1 for r in rows if r.created_at.date() == today)

    by_line: dict[str, list[Inspection]] = {line: [] for line in LINES}
    for row in rows:
        entry = library.get(row.product_id) if row.product_id else None
        if entry is not None and entry.line in by_line:
            by_line[entry.line].append(row)

    yield_by_line: dict[str, float] = {}
    for line, line_rows in by_line.items():
        total = len(line_rows)
        passed = sum(1 for r in line_rows if r.status == "PASS")
        yield_by_line[line] = round((passed / total) * 100, 2) if total else 0.0

    pareto_counter: Counter[str] = Counter()
    for row in rows:
        result_dict = json.loads(row.result_json) if row.result_json else {}
        for defect in result_dict.get("defects", []):
            pareto_counter[defect["type"]] += 1
    defect_pareto = [{"type": t, "count": c} for t, c in pareto_counter.most_common()]

    recent_rows = sorted(rows, key=lambda r: r.created_at, reverse=True)[:recent_limit]
    lot_names = lot_names_by_id(session, {r.lot_id for r in recent_rows if r.lot_id})
    recent = [
        {
            "id": r.id,
            "product": r.product_id or "",
            "created_at": r.created_at,
            "status": r.status,
            "lot_id": r.lot_id,
            "lot_name": lot_names.get(r.lot_id) if r.lot_id else None,
        }
        for r in recent_rows
    ]

    return {
        "inspections_today": inspections_today,
        "yield_by_line": yield_by_line,
        "defect_pareto": defect_pareto,
        "recent": recent,
        "pending_reviews": len(pending_defects(session)),
    }
