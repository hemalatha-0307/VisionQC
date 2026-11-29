from __future__ import annotations

from pathlib import Path

import cv2

from app.core.copper_map import to_copper_map

DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "arduino_uno_pcb"


def test_test_01_matches_arduino_uno_pcb(library, cfg) -> None:
    img = cv2.imread(str(DATA_ROOT / "test_01.jpg"))
    test_copper = to_copper_map(img)

    match = library.match(test_copper * 255, line="pcb")

    assert match is not None
    assert match.product_id == "arduino_uno_pcb"
    assert match.inliers >= cfg["reference"]["match"]["min_inliers"]
