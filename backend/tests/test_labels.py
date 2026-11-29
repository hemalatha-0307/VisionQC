from __future__ import annotations

from pathlib import Path

import cv2

from app.core.pipeline import inspect

DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "labels"


def _find_good_and_defective(product_dir: str) -> tuple[str, str]:
    """Pick one tune-set image with an empty answer file (good) and one with
    a non-empty answer file (defective) for a label product."""
    good = defective = None
    for i in range(1, 11):
        name = f"test_{i:02d}"
        txt = (DATA_ROOT / product_dir / f"{name}.txt").read_text(encoding="utf-8").strip()
        if not txt and good is None:
            good = name
        elif txt and defective is None:
            defective = name
        if good and defective:
            break
    assert good is not None and defective is not None, f"need both a good and defective tune image for {product_dir}"
    return good, defective


def test_good_herbal_tea_label_passes(cfg, library, media_root) -> None:
    good, _ = _find_good_and_defective("herbal_tea")
    image_bytes = (DATA_ROOT / "herbal_tea" / f"{good}.jpg").read_bytes()

    result = inspect(image_bytes, library, cfg, media_root=media_root, product_id="herbal_tea_label")

    assert result.status == "PASS"
    assert result.summary.total == 0


def test_defective_herbal_tea_label_is_caught(cfg, library, media_root) -> None:
    _, defective = _find_good_and_defective("herbal_tea")
    image_bytes = (DATA_ROOT / "herbal_tea" / f"{defective}.jpg").read_bytes()

    result = inspect(image_bytes, library, cfg, media_root=media_root, product_id="herbal_tea_label")

    assert result.status == "REJECT"
    assert result.summary.total > 0


def test_good_organic_honey_label_passes(cfg, library, media_root) -> None:
    good, _ = _find_good_and_defective("organic_honey")
    image_bytes = (DATA_ROOT / "organic_honey" / f"{good}.jpg").read_bytes()

    result = inspect(image_bytes, library, cfg, media_root=media_root, product_id="organic_honey_label")

    assert result.status == "PASS"
    assert result.summary.total == 0


def test_defective_organic_honey_label_is_caught(cfg, library, media_root) -> None:
    _, defective = _find_good_and_defective("organic_honey")
    image_bytes = (DATA_ROOT / "organic_honey" / f"{defective}.jpg").read_bytes()

    result = inspect(image_bytes, library, cfg, media_root=media_root, product_id="organic_honey_label")

    assert result.status == "REJECT"
    assert result.summary.total > 0


def test_product_match_distinguishes_tea_from_honey(cfg, library) -> None:
    tea_img = cv2.imread(str(DATA_ROOT / "herbal_tea" / "test_01.jpg"))
    honey_img = cv2.imread(str(DATA_ROOT / "organic_honey" / "test_01.jpg"))

    tea_gray = cv2.cvtColor(tea_img, cv2.COLOR_BGR2GRAY)
    honey_gray = cv2.cvtColor(honey_img, cv2.COLOR_BGR2GRAY)

    tea_match = library.match_label(tea_img, tea_gray)
    honey_match = library.match_label(honey_img, honey_gray)

    assert tea_match is not None and tea_match.product_id == "herbal_tea_label"
    assert honey_match is not None and honey_match.product_id == "organic_honey_label"
