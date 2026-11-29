"""Rule-based defect classification. Syllabus: connected-component analysis,
contour hierarchy (hole detection).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.core.compare import Region

PcbDefectType = str  # "open" | "short" | "mousebite" | "spur" | "spurious_copper" | "pin_hole"


@dataclass(frozen=True)
class Classification:
    type: PcbDefectType
    confidence: float
    reason: str


def _count_components(window: np.ndarray) -> int:
    num_labels, _ = cv2.connectedComponents(window.astype(np.uint8), connectivity=8)
    return num_labels - 1  # exclude the background label


def _count_holes(window: np.ndarray) -> int:
    contours, hierarchy = cv2.findContours(
        (window.astype(np.uint8) * 255), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None or len(contours) == 0:
        return 0
    return int(sum(1 for h in hierarchy[0] if h[3] != -1))


def _confidence_from_area(area_px: int) -> float:
    # Larger, cleaner regions are classified with more confidence; small
    # slivers near the min-area cutoff are inherently more ambiguous.
    scaled = 1.0 - np.exp(-area_px / 40.0)
    return float(np.clip(0.55 + 0.4 * scaled, 0.5, 0.99))


def classify(
    ref_copper: np.ndarray,
    test_copper: np.ndarray,
    region: Region,
    *,
    pad: int = 12,
) -> Classification:
    """Classify a missing/extra copper region using local connectivity cues.

    missing: more fragments in test than ref -> open; an interior hole that
    doesn't touch the board/background -> pin_hole; otherwise -> mousebite.
    extra: fewer fragments in test than ref (two features bridged) -> short;
    doesn't touch any reference copper -> spurious_copper; otherwise -> spur.
    """
    h, w = ref_copper.shape
    x1, y1, x2, y2 = region.box
    wx1, wy1 = max(0, x1 - pad), max(0, y1 - pad)
    wx2, wy2 = min(w, x2 + pad), min(h, y2 + pad)

    ref_win = ref_copper[wy1:wy2, wx1:wx2].astype(np.uint8)
    test_win = test_copper[wy1:wy2, wx1:wx2].astype(np.uint8)

    ref_components = _count_components(ref_win)
    test_components = _count_components(test_win)
    ref_holes = _count_holes(ref_win)
    test_holes = _count_holes(test_win)

    region_mask = np.zeros_like(ref_win)
    rx1, ry1 = x1 - wx1, y1 - wy1
    rx2, ry2 = x2 - wx1, y2 - wy1
    region_mask[ry1:ry2, rx1:rx2] = 1
    # Dilate generously enough to bridge the thin edge-tolerance band that
    # compare_tile excludes around reference copper edges, so a region that
    # is visually touching a trace isn't misread as floating just because a
    # few boundary pixels were stripped out before it was detected.
    dilated = cv2.dilate(region_mask, np.ones((7, 7), np.uint8))

    touches_background = bool(np.any(dilated.astype(bool) & ~ref_win.astype(bool)))
    touches_ref_copper = bool(np.any(dilated.astype(bool) & ref_win.astype(bool)))

    if region.copper == "missing":
        if test_components > ref_components:
            dtype = "open"
            reason = "the test board has more disconnected copper fragments here than the reference"
        elif test_holes > ref_holes and not touches_background:
            dtype = "pin_hole"
            reason = "a small gap appeared inside copper, away from any trace edge"
        else:
            dtype = "mousebite"
            reason = "copper is missing along the edge of a trace or pad"
    else:
        if test_components < ref_components:
            dtype = "short"
            reason = "extra copper bridges features that should stay separate"
        elif not touches_ref_copper:
            dtype = "spurious_copper"
            reason = "an isolated island of copper exists where none should be"
        else:
            dtype = "spur"
            reason = "a stray sliver of copper projects from an existing trace or pad"

    return Classification(type=dtype, confidence=_confidence_from_area(region.area_px), reason=reason)
