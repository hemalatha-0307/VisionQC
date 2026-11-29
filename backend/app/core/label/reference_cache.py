"""Per-reference precomputation for the label pipeline, ported from the
working prototype at data/labels/label_reference_prototype.py (`Ref`): the
label mask, its bounding rect, an outer-edge "ignore band" (misregistration
is worst right at the label's edge), the ink mask, the Sobel gradient of the
blurred reference L channel (used for edge-aware diff thresholding), and
text-line boxes (dark ink grouped horizontally, one band per printed line).
All of this only depends on the golden reference image, so it is computed
once per product and cached on the ProductEntry (see products.py), not per
inspection.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

Box = tuple[int, int, int, int]

_DEFAULTS = {
    "blur_sigma": 2.0,
    "reference": {
        "chroma_threshold": 6.0,
        "bright_l_threshold": 215.0,
        "mask_close_px": 15,
        "edge_band_px": 9,
        "ink_l_drop": 40.0,
        "line_dilate_w": 25,
        "line_dilate_h": 5,
        "line_min_width": 60,
        "line_min_height": 12,
        "line_max_height": 60,
    },
}


@dataclass(frozen=True)
class LabelReferenceCache:
    label_mask: np.ndarray  # uint8, 1 = label pixel, 0 = table/background
    label_box: Box  # axis-aligned bounding rect of the label region
    corners: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]
    edge_band: np.ndarray  # bool, a thin band along the label's outer contour (ignored for defects)
    ink_mask: np.ndarray  # uint8, 1 = dark ("ink") pixel inside the label
    grad: np.ndarray  # float32, per-pixel L-channel gradient magnitude of the blurred reference
    text_line_boxes: list[Box]  # bands of horizontally-grouped ink, one per printed line
    lab_blurred: np.ndarray  # float32 HxWx3, reference LAB blurred by `blur_sigma`


def _segment_label(
    ref_bgr: np.ndarray, *, chroma_threshold: float, bright_l_threshold: float, close_px: int
) -> np.ndarray:
    """The label is either clearly saturated in colour (chroma above
    threshold) or near-white (L above threshold) relative to the grey table
    background; the largest connected blob of either is the label."""
    lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    seed = ((chroma > chroma_threshold) | (lab[..., 0] > bright_l_threshold)).astype(np.uint8)
    num, cc, stats, _ = cv2.connectedComponentsWithStats(seed)
    if num <= 1:
        return np.zeros(ref_bgr.shape[:2], np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (cc == largest).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))


def _edge_band(label_mask: np.ndarray, band_px: int) -> np.ndarray:
    contours, _ = cv2.findContours(label_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    band = np.zeros_like(label_mask)
    cv2.drawContours(band, contours, -1, 1, band_px)
    return band > 0


def _text_line_boxes(
    ink_mask: np.ndarray, *, dilate_w: int, dilate_h: int, min_width: int, min_height: int, max_height: int
) -> list[Box]:
    lines = cv2.dilate(ink_mask, np.ones((dilate_h, dilate_w), np.uint8))
    num, cc, stats, _ = cv2.connectedComponentsWithStats(lines)
    boxes: list[Box] = []
    for i in range(1, num):
        x, y, w, h = (int(v) for v in stats[i, :4])
        if w > min_width and min_height < h < max_height:
            boxes.append((x, y, x + w, y + h))
    return boxes


def _get(cfg: dict, *path: str, default):
    node = cfg
    for key in path[:-1]:
        node = node.get(key, {}) if isinstance(node, dict) else {}
    return node.get(path[-1], default) if isinstance(node, dict) else default


def prepare_label_reference(ref_bgr: np.ndarray, cfg: dict | None = None) -> LabelReferenceCache:
    cfg = cfg or {}
    r = _DEFAULTS["reference"]
    chroma_threshold = _get(cfg, "reference", "chroma_threshold", default=r["chroma_threshold"])
    bright_l_threshold = _get(cfg, "reference", "bright_l_threshold", default=r["bright_l_threshold"])
    close_px = _get(cfg, "reference", "mask_close_px", default=r["mask_close_px"])
    edge_band_px = _get(cfg, "reference", "edge_band_px", default=r["edge_band_px"])
    ink_l_drop = _get(cfg, "reference", "ink_l_drop", default=r["ink_l_drop"])
    blur_sigma = cfg.get("blur_sigma", _DEFAULTS["blur_sigma"])
    dilate_w = _get(cfg, "reference", "line_dilate_w", default=r["line_dilate_w"])
    dilate_h = _get(cfg, "reference", "line_dilate_h", default=r["line_dilate_h"])
    min_width = _get(cfg, "reference", "line_min_width", default=r["line_min_width"])
    min_height = _get(cfg, "reference", "line_min_height", default=r["line_min_height"])
    max_height = _get(cfg, "reference", "line_max_height", default=r["line_max_height"])

    label_mask = _segment_label(
        ref_bgr, chroma_threshold=chroma_threshold, bright_l_threshold=bright_l_threshold, close_px=close_px
    )
    x, y, w, h = cv2.boundingRect(label_mask)
    box: Box = (x, y, x + w - 1, y + h - 1)
    corners = ((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3]))
    edge_band = _edge_band(label_mask, edge_band_px)

    lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_blurred = cv2.GaussianBlur(lab, (0, 0), blur_sigma)
    L = lab[..., 0]
    bg_l = float(np.median(L[label_mask > 0])) if label_mask.any() else 255.0
    ink_mask = ((L < bg_l - ink_l_drop) & (label_mask > 0)).astype(np.uint8)

    gx = cv2.Sobel(lab_blurred[..., 0], cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(lab_blurred[..., 0], cv2.CV_32F, 0, 1)
    grad = np.hypot(gx, gy) / 8.0

    text_line_boxes = _text_line_boxes(
        ink_mask, dilate_w=dilate_w, dilate_h=dilate_h, min_width=min_width, min_height=min_height, max_height=max_height
    )

    return LabelReferenceCache(
        label_mask=label_mask,
        label_box=box,
        corners=corners,
        edge_band=edge_band,
        ink_mask=ink_mask,
        grad=grad,
        text_line_boxes=text_line_boxes,
        lab_blurred=lab_blurred,
    )
