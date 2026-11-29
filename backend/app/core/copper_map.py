"""Copper segmentation. Syllabus: colour-space transforms (LAB), Otsu thresholding,
morphological opening.
"""
from __future__ import annotations

import cv2
import numpy as np

# Format-detection epsilon, not a defect threshold: a grayscale/binary image
# replicated to 3 identical channels has ~0 std across channels per pixel;
# a real colour photo does not. Kept as a small constant rather than a
# config.yaml tunable because it detects input *format*, not inspection quality.
_CHANNEL_VARIANCE_EPS = 1.0


def to_copper_map(img: np.ndarray) -> np.ndarray:
    """Return a uint8 mask (1 = copper, 0 = board/background).

    Colour photo input: LAB a* channel (copper reads redder than the board),
    Gaussian blur 3x3, Otsu threshold, morphological open 3x3.
    Grayscale/binary input (reference.png, DeepPCB masks): Otsu threshold,
    copper = dark pixels. The two cases are told apart by cross-channel
    variance.
    """
    if img.ndim == 2:
        return _grayscale_copper_map(img)
    if img.shape[2] == 1:
        return _grayscale_copper_map(img[:, :, 0])

    channel_std = np.std(img.astype(np.float32), axis=2)
    if float(np.mean(channel_std)) <= _CHANNEL_VARIANCE_EPS:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return _grayscale_copper_map(gray)
    return _colour_copper_map(img)


def _grayscale_copper_map(gray: np.ndarray) -> np.ndarray:
    gray = gray.astype(np.uint8)
    thresh_val, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (gray <= thresh_val).astype(np.uint8)


def _colour_copper_map(img_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    a_channel = lab[:, :, 1]
    blurred = cv2.GaussianBlur(a_channel, (3, 3), 0)
    thresh_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (blurred > thresh_val).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return (opened > 0).astype(np.uint8)
