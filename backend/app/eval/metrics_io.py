"""Read/write backend/metrics/metrics.json, merging per-dataset sections so
grade_arduino.py, grade_deeppcb.py, robustness.py and tune.py can each
contribute without clobbering the others' results.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

METRICS_DIR = Path(__file__).resolve().parent.parent.parent / "metrics"
METRICS_PATH = METRICS_DIR / "metrics.json"


class PRF(BaseModel):
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


class RobustnessRow(BaseModel):
    condition: str
    f1: float


class HeldOutMetrics(BaseModel):
    board_ids: list[str] | None = None
    overall: PRF
    overall_type_aware: PRF
    per_type: dict[str, PRF]
    board_accuracy: float


class DatasetMetrics(BaseModel):
    available: bool = True
    overall: PRF | None = None
    overall_type_aware: PRF | None = None
    per_type: dict[str, PRF] | None = None
    confusion_labels: list[str] | None = None
    confusion_matrix: list[list[int]] | None = None
    board_accuracy: float | None = None
    product_match_accuracy: float | None = None
    avg_time_ms: float | None = None
    num_boards: int | None = None
    robustness: list[RobustnessRow] | None = None
    held_out: HeldOutMetrics | None = None
    unseen: HeldOutMetrics | None = None  # labels only: the never-tuned-on final check set
    per_product: dict[str, Any] | None = None  # multi-product datasets (labels): per-product breakdown
    config_used: dict[str, Any] | None = None
    generated_at: str | None = None
    note: str | None = None


class MetricsFile(BaseModel):
    """Validates the whole metrics.json: a mapping of dataset id -> DatasetMetrics."""

    datasets: dict[str, DatasetMetrics]


def load_raw() -> dict[str, Any]:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def merge_and_save(dataset_id: str, section: dict[str, Any]) -> None:
    """Merge `section` into the existing dataset_id entry (so e.g. robustness
    rows added later don't erase precision/recall written earlier) and
    validate the whole file before saving."""
    raw = load_raw()
    existing = raw.get(dataset_id, {})
    merged = {**existing, **section}
    merged["generated_at"] = datetime.now(timezone.utc).isoformat()
    raw[dataset_id] = merged

    MetricsFile.model_validate({"datasets": raw})  # raises if malformed

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(raw, indent=2), encoding="utf-8")


def validate_file() -> MetricsFile:
    raw = load_raw()
    return MetricsFile.model_validate({"datasets": raw})
