"""Light correction and edge-aware LAB diff for the label pipeline, ported
from the working prototype at data/labels/label_reference_prototype.py.
Syllabus: colour-space transforms, robust (outlier-rejecting) least-squares
surface fitting, Sobel gradients, Hough line detection, connected-component
grouping.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LabelRegion:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in reference-image coordinates (inclusive)
    area_px: int
    mask: np.ndarray  # bool, full reference-image shape, True at this region's pixels


def chroma(lab: np.ndarray) -> np.ndarray:
    return np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)


def fit_light(ref_lab: np.ndarray, test_lab: np.ndarray, mask: np.ndarray, *, sample_stride: int = 7, passes: int = 3) -> np.ndarray:
    """Model test = ref * g(x,y) + b per channel, g a smooth 2nd-order
    surface fit with iterative outlier rejection (so a defect's own pixels
    inside `mask` don't bias its own correction), then invert it to map the
    test image onto the reference's tone. Replaces a flat global gain with
    something that can follow a lighting gradient across the label."""
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = xx / w - 0.5
    yy = yy / h - 0.5
    xxr, yyr = xx.ravel(), yy.ravel()
    out = np.empty_like(test_lab)
    idx_all = np.flatnonzero(mask)[::sample_stride]

    for c in range(3):
        r = ref_lab[..., c].ravel()
        t = test_lab[..., c].ravel()

        def design(ii: np.ndarray) -> np.ndarray:
            return np.stack(
                [r[ii], r[ii] * xxr[ii], r[ii] * yyr[ii], r[ii] * xxr[ii] ** 2,
                 r[ii] * yyr[ii] ** 2, r[ii] * xxr[ii] * yyr[ii], np.ones(len(ii), dtype=np.float32)],
                axis=1,
            )

        ii = idx_all
        coef = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        for _ in range(passes):
            if len(ii) < 10:
                break
            A = design(ii)
            coef, *_ = np.linalg.lstsq(A, t[ii], rcond=None)
            res = t[ii] - A @ coef
            ii = ii[np.abs(res) < 2.5 * np.median(np.abs(res)) + 2]

        gsurf = coef[0] + coef[1] * xx + coef[2] * yy + coef[3] * xx**2 + coef[4] * yy**2 + coef[5] * xx * yy
        out[..., c] = (test_lab[..., c] - coef[6]) / np.maximum(gsurf, 0.3)
    return out


def compute_edge_aware_diff(
    ref_lab_blurred: np.ndarray,
    test_lab_corrected: np.ndarray,
    grad: np.ndarray,
    valid_mask: np.ndarray,
    roi_mask: np.ndarray,
    *,
    k_grad: float,
    light_tol: float,
    ab_tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A pixel is flagged as a difference only once it exceeds the
    reference's own local edge strength (Sobel gradient) scaled by
    `k_grad` — a sharp reference edge (text stroke) naturally produces a
    big diff value on any sub-pixel misalignment, and this tolerance band
    absorbs exactly that without needing a fixed-radius min/max window
    (which was found to erase thin scratches crossing thin text strokes)."""
    d = test_lab_corrected - ref_lab_blurred
    dL = d[..., 0]
    dab = np.hypot(d[..., 1], d[..., 2])
    edge = k_grad * grad
    sL = np.abs(dL) - edge
    hit = ((sL > light_tol) | (dab - 0.3 * edge > ab_tol)) & valid_mask & roi_mask
    hit = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return dL, dab, edge, hit


def _line_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 6) -> bool:
    ix = min(a[2], b[2]) - max(a[0], b[0]) + pad
    iy = min(a[3], b[3]) - max(a[1], b[1]) + pad
    if ix <= 0 or iy <= 0:
        return False
    small = min((a[2] - a[0] + 1) * (a[3] - a[1] + 1), (b[2] - b[0] + 1) * (b[3] - b[1] + 1))
    return ix * iy > 0.5 * small


def detect_scratches(
    ref_lab_blurred: np.ndarray,
    test_lab_corrected: np.ndarray,
    dL: np.ndarray,
    edge: np.ndarray,
    valid_mask: np.ndarray,
    label_mask: np.ndarray,
    edge_band: np.ndarray,
    hit: np.ndarray,
    *,
    sc_l: float,
    sc_c: float,
    votes: int,
    min_length: float,
    max_gap: float,
    min_support: float,
    wide_blob_frac: float,
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """A scratch is a thin, light line — too weak a signal on plain label
    background to threshold directly, but strong wherever it crosses ink.
    Build a low-threshold "lighter or less colourful" map and look for
    Hough line segments with enough pixel support along their own length,
    excluding segments that are really just the edge of a wide blob
    (smudge/stain). Returns scratch boxes and `hit` with each scratch's own
    (lighter) pixels removed, so it isn't double-reported as something else."""
    cref = chroma(ref_lab_blurred)
    ctest = chroma(test_lab_corrected)
    weak = (((dL - edge) > sc_l) | ((cref - ctest - 0.3 * edge) > sc_c)) & valid_mask & (label_mask > 0) & ~edge_band
    weak = (weak.astype(np.uint8)) * 255

    segs = cv2.HoughLinesP(weak, 1, np.pi / 180, votes, minLineLength=min_length, maxLineGap=max_gap)
    scratches: list[tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in ([] if segs is None else segs.reshape(-1, 4).tolist()):
        line = np.zeros_like(weak)
        cv2.line(line, (x1, y1), (x2, y2), 1, 3)
        support = (weak[line > 0] > 0).mean() if line.sum() > 0 else 0.0
        wide = (
            cv2.dilate(line, np.ones((15, 15), np.uint8))
            & (hit > 0)
            & ~(cv2.dilate(line, np.ones((5, 5), np.uint8)) > 0)
        )
        if support >= min_support and wide.sum() < wide_blob_frac * line.sum():
            scratches.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))

    merged: list[tuple[int, int, int, int]] = []
    for b in sorted(scratches, key=lambda b: -(b[2] - b[0] + b[3] - b[1])):
        if not any(_line_overlap(b, m) for m in merged):
            merged.append(b)

    smask = np.zeros_like(hit)
    for x1, y1, x2, y2 in merged:
        cv2.rectangle(smask, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), 1, -1)
    hit = hit.copy()
    hit[(smask > 0) & (dL > 0)] = 0
    return merged, hit


def group_regions(hit: np.ndarray, *, min_area: int, group_px: int, min_region: int) -> list[LabelRegion]:
    """Drop tiny specks, then dilate to group nearby pieces (a defect broken
    into fragments by crossing printed text) before measuring each group's
    area on the original, un-dilated pixels."""
    num, cc, stats, _ = cv2.connectedComponentsWithStats(hit)
    keep = np.zeros_like(hit)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= max(1, min_area // 3):
            keep[cc == i] = 1

    grouped = cv2.dilate(keep, np.ones((group_px, group_px), np.uint8))
    gnum, gcc, gstats, _ = cv2.connectedComponentsWithStats(grouped)

    regions: list[LabelRegion] = []
    for i in range(1, gnum):
        m = (gcc == i) & (keep > 0)
        area = int(m.sum())
        if area < min_region:
            continue
        ys, xs = np.nonzero(m)
        box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        regions.append(LabelRegion(box=box, area_px=area, mask=m))
    return regions
