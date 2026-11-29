"""Geometric alignment. Syllabus: perspective warping (homography), affine
translation refinement (ECC).
"""
from __future__ import annotations

import cv2
import numpy as np

_IDENTITY_2X3 = np.eye(2, 3, dtype=np.float32)


def warp_to_reference(
    test_img: np.ndarray,
    test_copper: np.ndarray,
    homography: np.ndarray,
    ref_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp the test photo and its copper mask into reference-image space.

    Returns (aligned_copper, aligned_colour, valid_mask); valid_mask marks
    pixels in the reference frame that are actually covered by the warped
    test image (vs. outside its boundary).
    """
    h, w = ref_shape
    aligned_copper = cv2.warpPerspective(
        test_copper.astype(np.uint8) * 255, homography, (w, h), flags=cv2.INTER_NEAREST
    )
    aligned_copper = (aligned_copper > 0).astype(np.uint8)

    aligned_colour = cv2.warpPerspective(test_img, homography, (w, h), flags=cv2.INTER_LINEAR)

    coverage = np.full(test_copper.shape, 255, dtype=np.uint8)
    valid = cv2.warpPerspective(coverage, homography, (w, h), flags=cv2.INTER_NEAREST)
    valid_mask = (valid > 0).astype(np.uint8)

    return aligned_copper, aligned_colour, valid_mask


def warp_colour_to_reference(
    test_img: np.ndarray,
    homography: np.ndarray,
    ref_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Like warp_to_reference, for products with no binary-mask concept (e.g.
    labels): just the warped colour image + valid-coverage mask."""
    h, w = ref_shape
    aligned_colour = cv2.warpPerspective(test_img, homography, (w, h), flags=cv2.INTER_LINEAR)
    coverage = np.full(test_img.shape[:2], 255, dtype=np.uint8)
    valid = cv2.warpPerspective(coverage, homography, (w, h), flags=cv2.INTER_NEAREST)
    valid_mask = (valid > 0).astype(np.uint8)
    return aligned_colour, valid_mask


_ECC_DOWNSCALE = 0.25  # ECC on full tiles is too slow for a <10s pipeline budget;
# translation estimated on a quarter-size tile is scaled back up below.


def refine_tile(ref_tile: np.ndarray, test_tile: np.ndarray) -> np.ndarray:
    """Estimate a small translation correction between a reference tile and
    its aligned test counterpart via ECC. Returns a 2x3 warp matrix; the
    identity on failure (e.g. a flat/empty tile with no gradient signal)."""
    if ref_tile.size == 0 or test_tile.size == 0:
        return _IDENTITY_2X3.copy()
    if ref_tile.shape[0] < 8 or ref_tile.shape[1] < 8:
        return _IDENTITY_2X3.copy()
    # A uniform tile (no copper edges in the reference) has no gradient
    # signal for ECC to register against; skip the costly call entirely.
    if ref_tile.max() == ref_tile.min():
        return _IDENTITY_2X3.copy()

    ref_f = (ref_tile.astype(np.float32)) * (255.0 if ref_tile.max() <= 1 else 1.0)
    test_f = (test_tile.astype(np.float32)) * (255.0 if test_tile.max() <= 1 else 1.0)

    small_size = (max(8, int(ref_f.shape[1] * _ECC_DOWNSCALE)), max(8, int(ref_f.shape[0] * _ECC_DOWNSCALE)))
    ref_small = cv2.resize(ref_f, small_size, interpolation=cv2.INTER_AREA)
    test_small = cv2.resize(test_f, small_size, interpolation=cv2.INTER_AREA)
    scale_x = ref_f.shape[1] / small_size[0]
    scale_y = ref_f.shape[0] / small_size[1]

    warp = _IDENTITY_2X3.copy()
    try:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-3)
        _, warp = cv2.findTransformECC(ref_small, test_small, warp, cv2.MOTION_TRANSLATION, criteria)
        warp[0, 2] *= scale_x
        warp[1, 2] *= scale_y
    except cv2.error:
        warp = _IDENTITY_2X3.copy()
    return warp


def refine_homography_ecc(
    ref_gray: np.ndarray,
    test_gray: np.ndarray,
    homography: np.ndarray,
    *,
    blur_sigma: float = 1.5,
    max_iterations: int = 60,
    eps: float = 1e-5,
) -> np.ndarray:
    """SIFT+RANSAC gets the label within a few px; ECC (full homography, not
    just translation) squeezes out the rest by directly maximising pixel
    correlation on blurred greyscale, which matters a lot for a diff-based
    pipeline where a 1-2px edge offset reads as a defect. `homography` maps
    test->ref (see MatchResult); ECC's own convention is the other way
    around (warpMatrix maps template->input), so it's inverted going in and
    back out. Falls back to the unrefined homography if ECC fails to
    converge (e.g. a near-featureless reference)."""
    try:
        ref_blur = cv2.GaussianBlur(ref_gray, (0, 0), blur_sigma).astype(np.float32)
        test_blur = cv2.GaussianBlur(test_gray, (0, 0), blur_sigma).astype(np.float32)
        warp = np.linalg.inv(homography).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iterations, eps)
        _, warp = cv2.findTransformECC(ref_blur, test_blur, warp, cv2.MOTION_HOMOGRAPHY, criteria, None, 3)
        return np.linalg.inv(warp).astype(np.float64)
    except cv2.error:
        return homography


def map_box_to_original(
    box_ref: tuple[int, int, int, int],
    homography_ref_to_test: np.ndarray,
    clip_shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Map a box in reference-image coordinates back to the original
    (uploaded) image using the reference->test homography, clamped to image
    bounds."""
    x1, y1, x2, y2 = box_ref
    corners = np.float32([[x1, y1], [x2, y1], [x1, y2], [x2, y2]]).reshape(-1, 1, 2)
    mapped = cv2.perspectiveTransform(corners, homography_ref_to_test).reshape(-1, 2)
    w, h = clip_shape
    mx1 = int(np.clip(mapped[:, 0].min(), 0, w - 1))
    my1 = int(np.clip(mapped[:, 1].min(), 0, h - 1))
    mx2 = int(np.clip(mapped[:, 0].max(), 0, w - 1))
    my2 = int(np.clip(mapped[:, 1].max(), 0, h - 1))
    return mx1, my1, max(mx2, mx1 + 1), max(my2, my1 + 1)
