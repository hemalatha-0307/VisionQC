"""Connected-component region extraction from an anomaly map, and mapping a
pixel-space mask (ground truth or a detected region) down onto the
patch-feature grid to get its mean feature vector — shared by training (GT
region -> type label) and inference (detected region -> predicted type).
"""
from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]


def mask_to_grid(mask_bool: np.ndarray, grid_size: int) -> np.ndarray:
    small = cv2.resize(mask_bool.astype(np.float32), (grid_size, grid_size), interpolation=cv2.INTER_AREA)
    return small > 0.5


def mean_patch_feature(patch_grid: np.ndarray, grid_mask: np.ndarray) -> np.ndarray | None:
    if not grid_mask.any():
        return None
    return patch_grid[grid_mask].mean(axis=0)


def extract_regions_all(distance_map: np.ndarray, pixel_threshold: float) -> list[tuple[Box, np.ndarray]]:
    """Every connected component at or above `pixel_threshold`, with no area
    filter — used when the caller needs to find a *specific* component (e.g.
    "whichever one contains the image's max-score pixel") regardless of
    size, before applying its own area/score filtering."""
    binary = (distance_map >= pixel_threshold).astype(np.uint8)
    num, cc, stats, _ = cv2.connectedComponentsWithStats(binary)
    regions: list[tuple[Box, np.ndarray]] = []
    for i in range(1, num):
        x, y, w, h = (int(v) for v in stats[i, :4])
        mask = cc == i
        regions.append(((x, y, x + w, y + h), mask))
    return regions


def extract_regions(distance_map: np.ndarray, pixel_threshold: float, min_area_px: int) -> list[tuple[Box, np.ndarray]]:
    """`distance_map` must already be at the resolution boxes should be
    reported in (original image pixels for inference). Returns
    [(box, bool_mask_at_that_resolution), ...], area-filtered."""
    return [
        (box, mask) for box, mask in extract_regions_all(distance_map, pixel_threshold) if int(mask.sum()) >= min_area_px
    ]


def gt_mask_components(mask_png: np.ndarray, min_area_px: int = 4) -> list[np.ndarray]:
    """A GT mask can contain more than one disconnected defect blob;
    split it into its connected components (bool masks, same resolution
    as the input mask)."""
    binary = (mask_png > 0).astype(np.uint8)
    num, cc, stats, _ = cv2.connectedComponentsWithStats(binary)
    out = []
    for i in range(1, num):
        if int(stats[i, cv2.CC_STAT_AREA]) < min_area_px:
            continue
        out.append(cc == i)
    return out
