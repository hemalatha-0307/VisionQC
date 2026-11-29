from __future__ import annotations

from pathlib import Path

import cv2

from app.core.pipeline import inspect

DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "mvtec"
LABELS_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "labels"
PCB_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "arduino_uno_pcb"


def test_good_bottle_passes(cfg, library, media_root) -> None:
    # Verdict is image-score-vs-threshold only (see run_object_pipeline),
    # decoupled from per-region detection at the (independently calibrated)
    # pixel threshold — a PASS image can still carry a low-confidence region.
    image_bytes = (DATA_ROOT / "bottle" / "test" / "good" / "000.png").read_bytes()
    result = inspect(image_bytes, library, cfg, media_root=media_root, product_id="bottle")
    assert result.status == "PASS"


def test_defective_bottle_is_rejected(cfg, library, media_root) -> None:
    image_bytes = (DATA_ROOT / "bottle" / "test" / "broken_large" / "000.png").read_bytes()
    result = inspect(image_bytes, library, cfg, media_root=media_root, product_id="bottle")
    assert result.status == "REJECT"
    assert result.summary.total > 0


def test_good_metal_nut_passes(cfg, library, media_root) -> None:
    image_bytes = (DATA_ROOT / "metal_nut" / "test" / "good" / "000.png").read_bytes()
    result = inspect(image_bytes, library, cfg, media_root=media_root, product_id="metal_nut")
    assert result.status == "PASS"


def test_defective_metal_nut_is_rejected(cfg, library, media_root) -> None:
    image_bytes = (DATA_ROOT / "metal_nut" / "test" / "bent" / "000.png").read_bytes()
    result = inspect(image_bytes, library, cfg, media_root=media_root, product_id="metal_nut")
    assert result.status == "REJECT"
    assert result.summary.total > 0


def test_label_image_not_identified_as_object(cfg, library, media_root) -> None:
    image_bytes = (LABELS_ROOT / "herbal_tea" / "test_01.jpg").read_bytes()
    result = inspect(image_bytes, library, cfg, media_root=media_root)
    assert result.product is not None
    assert result.product.line != "object"
    assert result.product.id == "herbal_tea_label"


def test_pcb_image_not_identified_as_object(cfg, library, media_root) -> None:
    image_bytes = (PCB_ROOT / "test_01.jpg").read_bytes()
    result = inspect(image_bytes, library, cfg, media_root=media_root)
    assert result.product is not None
    assert result.product.line != "object"
    assert result.product.id == "arduino_uno_pcb"


def test_object_auto_detect_picks_right_product(cfg, library, media_root) -> None:
    bottle_bytes = (DATA_ROOT / "bottle" / "test" / "contamination" / "000.png").read_bytes()
    result = inspect(bottle_bytes, library, cfg, media_root=media_root)
    assert result.product is not None
    assert result.product.id == "bottle"

    nut_bytes = (DATA_ROOT / "metal_nut" / "test" / "scratch" / "000.png").read_bytes()
    result = inspect(nut_bytes, library, cfg, media_root=media_root)
    assert result.product is not None
    assert result.product.id == "metal_nut"
