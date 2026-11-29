from __future__ import annotations

from pathlib import Path

import cv2

from app.core.copper_map import to_copper_map

DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "arduino_uno_pcb"


def test_copper_map_agrees_with_reference_on_golden_photo() -> None:
    reference = cv2.imread(str(DATA_ROOT / "reference.png"), cv2.IMREAD_UNCHANGED)
    golden_photo = cv2.imread(str(DATA_ROOT / "golden_board_photo.jpg"))

    reference_mask = to_copper_map(reference)
    golden_mask = to_copper_map(golden_photo)

    agreement = (reference_mask == golden_mask).mean()
    assert agreement >= 0.98
