from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.core.pipeline import inspect

DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "arduino_uno_pcb"


def _encode(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 20) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 < bx1 - pad or bx2 < ax1 - pad or ay2 < by1 - pad or by2 < ay1 - pad)


def test_synthetic_cut_detected_as_open(reference_gray, library, cfg, media_root) -> None:
    img = reference_gray.copy()
    # Cuts clean through the narrow neck connecting two pads (a dumbbell-shaped
    # trace at this location), fully severing it into two components.
    img[520:559, 277:292] = 255

    result = inspect(_encode(img), library, cfg, media_root=media_root)

    assert result.status == "REJECT"
    hit = [d for d in result.defects if d.type == "open" and _overlaps(d.box_ref, (277, 520, 292, 559))]
    assert hit, f"no 'open' defect near the cut; got {[(d.type, d.box_ref) for d in result.defects]}"


def test_synthetic_isolated_blob_detected_as_spurious_copper(reference_gray, library, cfg, media_root) -> None:
    img = reference_gray.copy()
    img[430:446, 330:346] = 255  # clean background patch
    img[435:441, 335:341] = 0  # isolated copper island, not touching anything

    result = inspect(_encode(img), library, cfg, media_root=media_root)

    assert result.status == "REJECT"
    hit = [
        d
        for d in result.defects
        if d.type == "spurious_copper" and _overlaps(d.box_ref, (335, 435, 341, 441))
    ]
    assert hit, f"no 'spurious_copper' defect near the blob; got {[(d.type, d.box_ref) for d in result.defects]}"


def test_good_board_passes(library, cfg, media_root) -> None:
    img_bytes = (DATA_ROOT / "test_15.jpg").read_bytes()

    result = inspect(img_bytes, library, cfg, media_root=media_root)

    assert result.status == "PASS"
    assert result.summary.total == 0


def test_non_pcb_image_errors(library, cfg, media_root) -> None:
    rng = np.random.default_rng(0)
    noise = (rng.random((300, 300, 3)) * 255).astype(np.uint8)

    result = inspect(_encode(noise), library, cfg, media_root=media_root)

    assert result.status == "ERROR"
    assert result.message == "No matching product found"
