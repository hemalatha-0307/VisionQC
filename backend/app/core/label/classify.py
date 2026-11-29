"""Rule-based label defect classification, ported from the working
prototype's `classify()`. Uses the per-reference cache (label rect, ink
mask) plus the region's own shape and its median L/colour shift versus the
reference."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.core.label.diff import LabelRegion, chroma
from app.core.label.reference_cache import LabelReferenceCache

LabelDefectType = str


@dataclass(frozen=True)
class Classification:
    type: LabelDefectType
    confidence: float
    reason: str
    median_dl: float  # median L diff over the region; callers use this to drop too-faint stain/smudge calls


def _confidence_from_area(area_px: int) -> float:
    scaled = 1.0 - np.exp(-area_px / 60.0)
    return float(np.clip(0.55 + 0.4 * scaled, 0.5, 0.99))


def classify_label(
    region: LabelRegion,
    ref_cache: LabelReferenceCache,
    ref_lab_blurred: np.ndarray,
    test_lab_corrected: np.ndarray,
    dL: np.ndarray,
    dab: np.ndarray,
    *,
    corner_margin_px: float,
    torn_corner_chroma_max: float,
    missing_text_resid: float,
    stain_ab_threshold: float,
    scratch_min_length: float,
    scratch_fill_max: float,
    scratch_aspect_min: float,
) -> Classification:
    x1, y1, x2, y2 = region.box
    m = region.mask
    area = region.area_px

    mL = float(np.median(dL[m]))
    mab = float(np.median(dab[m]))
    lighter = float((dL[m] > 0).mean())

    cnt = np.argwhere(m)[:, ::-1].astype(np.float32)
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    length, width = max(rw, rh), max(1.0, min(rw, rh))
    fill = area / max(1.0, rw * rh)

    lx1, ly1, lx2, ly2 = ref_cache.label_box
    near_corner = (
        min(abs(x1 - lx1), abs(x2 - lx2)) < corner_margin_px
        and min(abs(y1 - ly1), abs(y2 - ly2)) < corner_margin_px
    )
    test_chroma = float(np.median(chroma(test_lab_corrected)[m]))

    if near_corner and lighter < 0.5 and test_chroma < torn_corner_chroma_max:
        return Classification(
            "torn_corner", _confidence_from_area(area),
            "at a label corner and reads as low-chroma table grey", mL,
        )

    if lighter >= 0.5:
        if length > scratch_min_length and fill < scratch_fill_max and (length / width) > scratch_aspect_min:
            return Classification("scratch", _confidence_from_area(area), "a thin, long, lightened mark", mL)

        ink_region = m & (ref_cache.ink_mask > 0)
        if ink_region.sum() > 10:
            bg_l = float(np.median(ref_lab_blurred[..., 0][ref_cache.label_mask > 0]))
            resid = float(np.median(
                (bg_l - test_lab_corrected[..., 0][ink_region]) / np.maximum(bg_l - ref_lab_blurred[..., 0][ink_region], 1)
            ))
            if resid > missing_text_resid:
                return Classification("faded_print", _confidence_from_area(area), "part of a text line is lighter, but still partly visible", mL)
            return Classification("missing_text", _confidence_from_area(area), "little ink contrast left where the reference had text", mL)
        return Classification("scratch", _confidence_from_area(area), "a thin, long, lightened mark", mL)

    if mab > stain_ab_threshold:
        return Classification("stain", _confidence_from_area(area), "an extra-ink blob with a clear colour shift", mL)
    return Classification("smudge", _confidence_from_area(area), "a soft, dark smear with little colour shift", mL)
