"""Tile-level reference/test comparison. Syllabus: set/boolean operations on
binary masks, morphological opening, connected-component labelling.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from skimage import measure

CopperSign = Literal["missing", "extra"]


@dataclass(frozen=True)
class Region:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in reference-image coordinates
    area_px: int
    copper: CopperSign


def compare_tile(
    ref: np.ndarray,
    test: np.ndarray,
    valid: np.ndarray,
    *,
    edge_tolerance_px: int,
    open_kernel: int,
    min_area_px: int,
    offset: tuple[int, int],
) -> list[Region]:
    """Compare a reference copper tile against an aligned test copper tile.

    missing = ref copper that the test lacks; extra = test copper the
    reference doesn't have. A thin band around reference copper edges is
    ignored (registration/anti-aliasing noise), then each sign is opened and
    small components are dropped. `Region.box` is the tight pixel-diff
    bounding box — classification and merging reason about this box exactly;
    any reporting padding is applied later, only to the box handed back to
    callers (see pipeline.pad_box)."""
    ref_b = ref.astype(bool)
    valid_b = valid.astype(bool)
    test_b = test.astype(bool) & valid_b

    # Outside the warped test image's coverage there is no real test data, so
    # a pixel can never be reported "missing" there (only inside valid).
    missing = ref_b & ~test_b & valid_b
    extra = test_b & ~ref_b

    if edge_tolerance_px > 0:
        k = 2 * edge_tolerance_px + 1
        edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        edge_band = cv2.morphologyEx(ref_b.astype(np.uint8) * 255, cv2.MORPH_GRADIENT, edge_kernel) > 0
        missing &= ~edge_band
        extra &= ~edge_band

    open_kernel_mat = None
    if open_kernel > 0:
        open_kernel_mat = cv2.getStructuringElement(cv2.MORPH_RECT, (open_kernel, open_kernel))

    ox, oy = offset
    regions: list[Region] = []
    for sign, mask in (("missing", missing), ("extra", extra)):
        m = mask.astype(np.uint8) * 255
        if open_kernel_mat is not None:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, open_kernel_mat)
        labeled = measure.label(m > 0, connectivity=2)
        for prop in measure.regionprops(labeled):
            if prop.area < min_area_px:
                continue
            min_row, min_col, max_row, max_col = prop.bbox
            regions.append(
                Region(
                    box=(min_col + ox, min_row + oy, max_col + ox, max_row + oy),
                    area_px=int(prop.area),
                    copper=sign,  # type: ignore[arg-type]
                )
            )
    return regions
