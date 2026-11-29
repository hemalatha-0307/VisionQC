"""Re-run a handful of Arduino boards under controlled perturbations
(rotation, brightness, blur, JPEG compression) and report type-agnostic F1
per condition, to see how much the pipeline's accuracy degrades.

Usage: python -m app.eval.robustness
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from app.core.pipeline import inspect  # noqa: E402
from app.core.products import ProductLibrary  # noqa: E402
from app.eval.common import PRFAccumulator, read_annotations  # noqa: E402
from app.eval.matching import DEEPPCB_IOU_THRESHOLD, Detection, match_detections  # noqa: E402
from app.eval.matching import Box  # noqa: E402
from app.eval.metrics_io import merge_and_save  # noqa: E402

DATA_ROOT = ROOT.parent / "data" / "arduino_uno_pcb"
MEDIA_ROOT = ROOT / "media" / "eval_robustness"

# Five boards, fixed for reproducibility (not cherry-picked after seeing results).
BOARD_IDS = ["01", "02", "03", "04", "05"]


def _rotate_image(img: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    return rotated, matrix


def _rotate_box(box: Box, matrix: np.ndarray) -> Box:
    x1, y1, x2, y2 = box
    corners = np.float32([[x1, y1], [x2, y1], [x1, y2], [x2, y2]])
    ones = np.ones((4, 1), dtype=np.float32)
    homog = np.hstack([corners, ones])
    transformed = homog @ matrix.T
    nx1, ny1 = transformed[:, 0].min(), transformed[:, 1].min()
    nx2, ny2 = transformed[:, 0].max(), transformed[:, 1].max()
    return (nx1, ny1, nx2, ny2)


def _brightness(img: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def _jpeg_roundtrip(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


Condition = tuple[str, "callable"]  # (name, fn(img, gt) -> (transformed_img, transformed_gt))


def _make_conditions() -> list:
    def rotation(angle):
        def fn(img, gt):
            rotated, matrix = _rotate_image(img, angle)
            new_gt = [Detection(box=_rotate_box(g.box, matrix), type_id=g.type_id) for g in gt]
            return rotated, new_gt
        return fn

    def brightness(factor):
        def fn(img, gt):
            return _brightness(img, factor), gt
        return fn

    def blur(sigma):
        def fn(img, gt):
            return _blur(img, sigma), gt
        return fn

    def jpeg(quality):
        def fn(img, gt):
            return _jpeg_roundtrip(img, quality), gt
        return fn

    return [
        ("rotation_+5deg", rotation(5)),
        ("rotation_-5deg", rotation(-5)),
        ("rotation_+10deg", rotation(10)),
        ("rotation_-10deg", rotation(-10)),
        ("brightness_+30pct", brightness(1.3)),
        ("brightness_-30pct", brightness(0.7)),
        ("gaussian_blur_sigma1.5", blur(1.5)),
        ("jpeg_quality60", jpeg(60)),
    ]


def run(cfg: dict, library: ProductLibrary) -> list[dict]:
    boards = []
    for board_id in BOARD_IDS:
        name = f"test_{board_id}"
        img = cv2.imread(str(DATA_ROOT / f"{name}.jpg"))
        gt = read_annotations(DATA_ROOT / f"{name}.txt")
        boards.append((name, img, [Detection(box=g.box, type_id=g.type_id) for g in gt]))

    rows = []
    for cond_name, transform in _make_conditions():
        acc = PRFAccumulator()
        for name, img, gt in boards:
            transformed_img, transformed_gt = transform(img, gt)
            image_bytes = _encode_png(transformed_img)
            result = inspect(image_bytes, library, cfg, media_root=MEDIA_ROOT)
            pred = [Detection(box=tuple(d.box), type_id=d.type_id) for d in result.defects]
            outcome = match_detections(pred, transformed_gt, DEEPPCB_IOU_THRESHOLD, type_aware=False)
            acc.add(outcome)
        rows.append({"condition": cond_name, "f1": round(acc.f1, 4)})
        print(f"{cond_name:<24} F1={acc.f1:.3f}  (tp={acc.tp} fp={acc.fp} fn={acc.fn})")

    return rows


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    library = ProductLibrary(ROOT / "products", cfg)

    t0 = time.perf_counter()
    rows = run(cfg, library)
    print(f"\nRobustness sweep finished in {time.perf_counter() - t0:.1f}s")

    merge_and_save("arduino_uno", {"robustness": rows})
    print(f"Wrote robustness rows to {ROOT / 'metrics' / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
