"""Shared result format for VisionQC. See CLAUDE.md for the canonical spec."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

DEFECT_TYPE_IDS: dict[str, int] = {
    "open": 1,
    "short": 2,
    "mousebite": 3,
    "spur": 4,
    "spurious_copper": 5,
    "pin_hole": 6,
    "anomaly": 9,
    "missing_text": 10,
    "scratch": 11,
    "torn_corner": 12,
    "faded_print": 13,
    "smudge": 14,
    "stain": 15,
    # object (bottle/metal_nut MVTec defect classes; "scratch" is shared
    # with the label line on purpose — same word, same minor severity)
    "broken_large": 16,
    "broken_small": 17,
    "contamination": 18,
    "bent": 19,
    "flip": 20,
    "color": 21,
}

DEFECT_SEVERITY: dict[str, str] = {
    # pcb
    "open": "critical",
    "short": "critical",
    "spur": "major",
    "spurious_copper": "major",
    "mousebite": "minor",
    "pin_hole": "minor",
    # label
    "missing_text": "critical",
    "torn_corner": "critical",
    "faded_print": "major",
    "stain": "major",
    "smudge": "major",
    "scratch": "minor",
    # object (authoritative source is config.yaml's objects.severity section;
    # mirrored here as a safe fallback so DEFECT_SEVERITY[type] never KeyErrors)
    "anomaly": "major",
    "broken_large": "critical",
    "broken_small": "major",
    "contamination": "major",
    "bent": "critical",
    "flip": "critical",
    "color": "minor",
}

ProductLine = Literal["pcb", "label", "object"]
ProductMode = Literal["reference", "anomaly"]

DefectType = Literal[
    "open", "short", "mousebite", "spur", "spurious_copper", "pin_hole",
    "missing_text", "scratch", "torn_corner", "faded_print", "smudge", "stain",
    "anomaly", "broken_large", "broken_small", "contamination", "bent", "flip", "color",
]
Severity = Literal["critical", "major", "minor"]
ReviewState = Literal["pending", "confirmed", "false_alarm"]
Status = Literal["PASS", "REJECT", "ERROR"]
CopperState = Literal["missing", "extra"]


class ImageSize(BaseModel):
    width: int
    height: int


class TimingsMs(BaseModel):
    preprocess: float
    match: float
    align: float
    compare: float
    classify: float
    total: float


class ProductInfo(BaseModel):
    """Identifies the product a result was inspected against, plus match quality
    (reference mode only)."""

    id: str
    name: str
    line: ProductLine
    mode: ProductMode
    match_inliers: int | None = None
    match_confidence: float | None = None


class IdentifyResult(BaseModel):
    """Response for POST /api/inspect/identify: the real product-match result
    for an uploaded image, before running the full inspection — the same
    `match_auto` the inspect endpoint itself would use if no product_id is
    given, so the UI's "Detected: ..." banner is never a guess."""

    matched: bool
    product: ProductInfo | None = None


class AnomalyInfo(BaseModel):
    """Present only when product.mode == 'anomaly'."""

    score: float
    threshold: float
    heatmap_url: str


class Defect(BaseModel):
    id: int
    type: DefectType
    type_id: int
    severity: Severity
    box: tuple[int, int, int, int]
    box_ref: tuple[int, int, int, int]
    center_mm: tuple[float, float]
    area_mm2: float
    confidence: float
    copper: CopperState
    review: ReviewState = "pending"


class Summary(BaseModel):
    total: int
    by_type: dict[str, int]
    by_severity: dict[str, int]


class CropPair(BaseModel):
    reference: str
    test: str


class Images(BaseModel):
    original: str
    annotated: str
    copper_map: str
    aligned: str
    analysis: str
    crops: dict[int, CropPair]


class InspectionResult(BaseModel):
    id: str
    created_at: datetime
    lot_id: str | None = None
    status: Status
    message: str | None = None
    product: ProductInfo | None = None
    anomaly: AnomalyInfo | None = None
    image_size: ImageSize
    timings_ms: TimingsMs
    defects: list[Defect]
    summary: Summary
    images: Images


class Product(BaseModel):
    """A catalog entry for a product the station can inspect, mirroring a
    products/<id>/meta.json file."""

    id: str
    name: str
    line: ProductLine
    mode: ProductMode
    px_per_mm: float | None = None
    defect_types: list[str]
    thresholds: dict[str, float]
    reference: str | None = None
    model: str | None = None


class LotSummary(BaseModel):
    id: str
    name: str
    product: str
    created_at: datetime
    total: int
    passed: int
    rejected: int
    errors: int
    yield_pct: float


class RecentInspection(BaseModel):
    id: str
    product: str
    created_at: datetime
    status: Status
    lot_id: str | None = None
    lot_name: str | None = None


class DefectParetoEntry(BaseModel):
    type: str
    count: int


class DashboardStats(BaseModel):
    inspections_today: int
    yield_by_line: dict[str, float]
    defect_pareto: list[DefectParetoEntry]
    recent: list[RecentInspection]
    pending_reviews: int = 0


class ReviewItem(BaseModel):
    inspection_id: str
    defect_id: int
    product: str
    created_at: datetime
    type: DefectType
    severity: Severity
    confidence: float
    review: ReviewState
    crop: CropPair
