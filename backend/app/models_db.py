"""SQLModel table definitions. Full InspectionResult JSON is kept in
Inspection.result_json so GET /inspections/{id} can reconstruct the exact
API shape; the other columns are denormalized for cheap filtering/listing."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlmodel import Field, SQLModel


class Inspection(SQLModel, table=True):
    id: str = Field(primary_key=True)
    created_at: datetime
    product_id: str | None = Field(default=None, index=True)
    lot_id: str | None = Field(default=None, index=True)
    status: str = Field(index=True)
    defect_count: int = 0
    critical_count: int = 0
    total_ms: float = 0.0
    result_json: str = ""


class DefectReview(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    inspection_id: str = Field(index=True)
    defect_id: int
    verdict: str
    reviewed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Lot(SQLModel, table=True):
    id: str = Field(primary_key=True)
    name: str = Field(index=True)
    product_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
