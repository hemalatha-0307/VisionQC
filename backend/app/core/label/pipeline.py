"""Label inspection pipeline, ported from the working prototype at
data/labels/label_reference_prototype.py (`inspect()`): align -> ECC refine
-> light-correct -> edge-aware LAB diff -> scratch detection -> group ->
classify -> merge same-line text defects -> map back to test-image
coordinates. All thresholds come from config.yaml's `labels` section.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from app.core.align import map_box_to_original, refine_homography_ecc, warp_colour_to_reference
from app.core.label.classify import Classification, classify_label
from app.core.label.diff import (
    LabelRegion,
    compute_edge_aware_diff,
    detect_scratches,
    fit_light,
    group_regions,
)
from app.core.label.reference_cache import LabelReferenceCache
from app.core.products import ProductEntry

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class LabelDetection:
    box_ref: Box  # reference-image coordinates
    box: Box  # original (test) image coordinates
    type: str
    copper: str  # "missing" | "extra" — kept for the shared result schema
    confidence: float
    reason: str
    area_px: int


@dataclass
class LabelPipelineResult:
    detections: list[LabelDetection]
    aligned_colour: np.ndarray
    missing_mask: np.ndarray
    extra_mask: np.ndarray
    refined_homography: np.ndarray
    align_ms: float
    compare_ms: float
    classify_ms: float


def _line_of(box: Box, text_line_boxes: list[Box]) -> int | None:
    cy = (box[1] + box[3]) / 2
    for i, (lx1, ly1, lx2, ly2) in enumerate(text_line_boxes):
        if ly1 - 4 <= cy <= ly2 + 4 and box[2] >= lx1 - 10 and box[0] <= lx2 + 10:
            return i
    return None


def run_label_pipeline(
    original_bgr: np.ndarray, entry: ProductEntry, homography: np.ndarray, cfg: dict, image_shape: tuple[int, int]
) -> LabelPipelineResult:
    assert entry.reference_image is not None and entry.label_cache is not None
    ref_bgr = entry.reference_image
    ref_cache: LabelReferenceCache = entry.label_cache
    ref_shape = ref_bgr.shape[:2]
    L = cfg["labels"]

    # --- align: ECC homography refinement on top of the SIFT+RANSAC match ---
    t0 = time.perf_counter()
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    test_gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    ecc_cfg = L["ecc"]
    refined_h = refine_homography_ecc(
        ref_gray, test_gray, homography,
        blur_sigma=ecc_cfg["blur_sigma"], max_iterations=ecc_cfg["max_iterations"], eps=ecc_cfg["eps"],
    )
    aligned_colour, cover = warp_colour_to_reference(original_bgr, refined_h, ref_shape)
    valid_kernel = np.ones((L["valid_erode_px"], L["valid_erode_px"]), np.uint8)
    valid = (cover > 0) & (cv2.erode(cover.astype(np.uint8), valid_kernel) > 0)
    align_ms = (time.perf_counter() - t0) * 1000

    # --- light correction + edge-aware diff ----------------------------------
    t0 = time.perf_counter()
    test_lab = cv2.GaussianBlur(cv2.cvtColor(aligned_colour, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), L["blur_sigma"])
    roi = cv2.dilate(ref_cache.label_mask, np.ones((L["roi_dilate_px"], L["roi_dilate_px"]), np.uint8)) > 0
    test_lab = fit_light(ref_cache.lab_blurred, test_lab, (ref_cache.label_mask > 0) & valid)

    dL, dab, edge, hit = compute_edge_aware_diff(
        ref_cache.lab_blurred, test_lab, ref_cache.grad, valid, roi,
        k_grad=L["k_grad"], light_tol=L["light_tol"], ab_tol=L["ab_tol"],
    )

    sc = L["scratch"]
    scratch_boxes, hit = detect_scratches(
        ref_cache.lab_blurred, test_lab, dL, edge, valid, ref_cache.label_mask, ref_cache.edge_band, hit,
        sc_l=sc["sc_l"], sc_c=sc["sc_c"], votes=sc["votes"], min_length=sc["min_length"], max_gap=sc["max_gap"],
        min_support=sc["min_support"], wide_blob_frac=sc["wide_blob_frac"],
    )

    regions = group_regions(hit, min_area=L["min_area_px"], group_px=L["group_px"], min_region=L["min_region_px"])

    classify_cfg = L["classify"]
    classifications: list[tuple[LabelRegion, Classification]] = []
    for region in regions:
        c = classify_label(
            region, ref_cache, ref_cache.lab_blurred, test_lab, dL, dab,
            corner_margin_px=classify_cfg["corner_margin_px"],
            torn_corner_chroma_max=classify_cfg["torn_corner_chroma_max"],
            missing_text_resid=classify_cfg["missing_text_resid"],
            stain_ab_threshold=classify_cfg["stain_ab_threshold"],
            scratch_min_length=classify_cfg["scratch_min_length"],
            scratch_fill_max=classify_cfg["scratch_fill_max"],
            scratch_aspect_min=classify_cfg["scratch_aspect_min"],
        )
        if c.type in ("smudge", "stain") and c.median_dl > -L["extra_min_dl"]:
            continue  # too faint to be a real smear/spill (edge/lighting residue)
        classifications.append((region, c))

    # merge missing_text/faded_print pieces that sit on the same printed
    # text line (a word-gap otherwise splits one defect into several)
    merged: dict[tuple[int, str], tuple[Box, Classification, int]] = {}
    singles: list[tuple[Box, Classification, int]] = []
    for region, c in classifications:
        li = _line_of(region.box, ref_cache.text_line_boxes) if c.type in ("missing_text", "faded_print") else None
        if li is None:
            singles.append((region.box, c, region.area_px))
            continue
        key = (li, c.type)
        if key in merged:
            b0, c0, a0 = merged[key]
            b = region.box
            merged[key] = (
                (min(b0[0], b[0]), min(b0[1], b[1]), max(b0[2], b[2]), max(b0[3], b[3])),
                c0 if c0.confidence >= c.confidence else c,
                a0 + region.area_px,
            )
        else:
            merged[key] = (region.box, c, region.area_px)

    final: list[tuple[Box, Classification, int]] = singles + list(merged.values())

    pad = sc["box_pad_px"]
    for x1, y1, x2, y2 in scratch_boxes:
        box = (x1 - pad, y1 - pad, x2 + pad, y2 + pad)
        area = max(1, (x2 - x1) * (y2 - y1))
        final.append((box, Classification("scratch", _confidence_from_len(x2 - x1, y2 - y1), "a Hough-detected thin light line", 0.0), area))
    compare_ms = (time.perf_counter() - t0) * 1000

    # --- map to original (test) image coordinates ---------------------------
    t0 = time.perf_counter()
    homography_inv = np.linalg.inv(refined_h)
    detections: list[LabelDetection] = []
    for box_ref, c, area in final:
        box = map_box_to_original(box_ref, homography_inv, (image_shape[1], image_shape[0]))
        copper = "missing" if c.type in ("missing_text", "scratch", "faded_print") else "extra"
        detections.append(LabelDetection(box_ref=box_ref, box=box, type=c.type, copper=copper, confidence=c.confidence, reason=c.reason, area_px=area))
    classify_ms = (time.perf_counter() - t0) * 1000

    missing_mask = hit & (dL > 0)
    extra_mask = hit & (dL <= 0)

    return LabelPipelineResult(
        detections=detections,
        aligned_colour=aligned_colour,
        missing_mask=missing_mask,
        extra_mask=extra_mask,
        refined_homography=refined_h,
        align_ms=align_ms,
        compare_ms=compare_ms,
        classify_ms=classify_ms,
    )


def _confidence_from_len(w: int, h: int) -> float:
    area = max(1, w * h)
    scaled = 1.0 - np.exp(-area / 400.0)
    return float(np.clip(0.6 + 0.35 * scaled, 0.55, 0.95))
