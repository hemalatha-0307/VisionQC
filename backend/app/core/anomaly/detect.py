"""Shared PASS/REJECT verdict + region filtering (the FIX 1 quality pass):
on PASS, no defect regions are reported at all (the heatmap still shows in
the Analysis tab); on REJECT, only regions whose peak anomaly score clears
the calibrated `region_threshold` are kept, with the single region
containing the image's highest-scoring pixel always forced in — a REJECT
can never come back with an empty box list. Used by both the live inspect
pipeline and grade_objects.py, so their behaviour can't drift apart.
"""
from __future__ import annotations

import numpy as np

from app.core.anomaly.model import PatchCoreModel
from app.core.anomaly.regions import extract_regions_all

Box = tuple[int, int, int, int]


def verdict_and_regions(
    heatmap: np.ndarray, image_score: float, model: PatchCoreModel, min_area_px: int
) -> tuple[str, list[tuple[Box, np.ndarray, float]]]:
    """Returns (status, [(box, mask, peak_score), ...]). Regions are empty
    whenever status is PASS."""
    status = "REJECT" if image_score >= model.image_threshold else "PASS"
    if status == "PASS":
        return status, []

    all_regions = extract_regions_all(heatmap, model.pixel_threshold)
    if not all_regions:
        return status, []

    max_y, max_x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    max_region = next((r for r in all_regions if r[1][max_y, max_x]), None)

    scored = [(box, mask, float(heatmap[mask].max())) for box, mask in all_regions]
    kept = [r for r in scored if int(r[1].sum()) >= min_area_px and r[2] >= model.region_threshold]

    if max_region is not None:
        _max_box, max_mask = max_region
        if not any(np.array_equal(r[1], max_mask) for r in kept):
            kept.append((max_region[0], max_mask, float(heatmap[max_mask].max())))

    return status, kept
