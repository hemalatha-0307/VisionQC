"""Validate every file in mock/ against its corresponding schemas.py model.

Usage: python scripts/validate_mocks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from pydantic import BaseModel, TypeAdapter  # noqa: E402

from app.schemas import (  # noqa: E402
    DashboardStats,
    InspectionResult,
    LotSummary,
    Product,
    ReviewItem,
)

MOCK_DIR = ROOT / "mock"

CHECKS: dict[str, Callable[[object], object]] = {
    "sample_result_pcb.json": InspectionResult.model_validate,
    "sample_result_label.json": InspectionResult.model_validate,
    "sample_result_object.json": InspectionResult.model_validate,
    "products.json": TypeAdapter(list[Product]).validate_python,
    "lots.json": TypeAdapter(list[LotSummary]).validate_python,
    "dashboard.json": DashboardStats.model_validate,
    "review_queue.json": TypeAdapter(list[ReviewItem]).validate_python,
}


def main() -> int:
    failures = 0
    for filename, validate in CHECKS.items():
        path = MOCK_DIR / filename
        if not path.exists():
            print(f"MISSING  {filename}")
            failures += 1
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            validate(data)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL     {filename}: {exc}")
            failures += 1
        else:
            print(f"OK       {filename}")

    if failures:
        print(f"\n{failures} file(s) failed validation")
        return 1
    print(f"\nAll {len(CHECKS)} mock files validate OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
