"""Hand-crafted region/image features for defect-type classification (the
FIX 2 quality pass): shape, intensity, and colour cues computed alongside
the existing deep mean-patch-feature, so the type classifier can learn from
more than raw appearance. All feature computation happens at the model's
own `image_size` (256x256) scale — the resolution PatchCore itself reasons
at, and the resolution the cached mean-good appearance/silhouette are
stored at.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FEATURE_NAMES = [
    "area_frac", "aspect_ratio", "fill_ratio", "mean_score", "peak_score",
    "color_shift", "anomaly_area_frac", "n_regions", "global_embed_dist", "shape_dissim",
]


def segment_foreground(img_bgr: np.ndarray) -> np.ndarray:
    """Otsu split on grayscale; which side is foreground is decided by
    comparing to the corner pixels (MVTec objects sit on a roughly uniform
    background, sampled from the four corners). Falls back to a simple
    brightness-distance-from-corner mask if Otsu's pick looks implausible
    (foreground covering almost everything or almost nothing)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    corner_mean = float(np.mean([gray[0, 0], gray[0, w - 1], gray[h - 1, 0], gray[h - 1, w - 1]]))
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    corner_is_high_bucket = binary[0, 0] > 0
    fg = (binary == 0) if corner_is_high_bucket else (binary > 0)
    if fg.mean() > 0.9 or fg.mean() < 0.02:
        fg = np.abs(gray.astype(np.float32) - corner_mean) > 15
    closed = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    num, cc, stats, _ = cv2.connectedComponentsWithStats(closed)
    if num <= 1:
        return np.ones_like(gray, dtype=bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return cc == largest


def compute_or_load_mean_good(good_image_paths: list[Path], image_size: int, model_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Returns (mean_good_bgr at image_size x image_size uint8, mean_good
    silhouette bool mask), cached under model_dir — a plain pixel-wise
    average + one segmentation call, not a retrain of the memory bank."""
    img_path = model_dir / "mean_good_image.npy"
    sil_path = model_dir / "mean_good_silhouette.npy"
    if img_path.exists() and sil_path.exists():
        return np.load(img_path), np.load(sil_path) > 0

    acc = np.zeros((image_size, image_size, 3), dtype=np.float64)
    for p in good_image_paths:
        img = cv2.imread(str(p))
        resized = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
        acc += resized.astype(np.float64)
    mean_img = (acc / len(good_image_paths)).astype(np.uint8)
    silhouette = segment_foreground(mean_img)

    model_dir.mkdir(parents=True, exist_ok=True)
    np.save(img_path, mean_img)
    np.save(sil_path, silhouette.astype(np.uint8))
    return mean_img, silhouette


@dataclass(frozen=True)
class ImageContext:
    """Shared across every region detected in the same image."""
    object_mask: np.ndarray  # bool, at image_size x image_size
    anomaly_area_frac: float
    n_regions: int
    global_embed_dist: float
    shape_dissim: float  # 1 - IoU(test silhouette, mean good silhouette)


def compute_image_context(
    img_at_size: np.ndarray,
    heatmap_at_size: np.ndarray,
    pixel_threshold: float,
    n_regions: int,
    global_embedding: np.ndarray,
    mean_good_embedding: np.ndarray,
    mean_good_silhouette: np.ndarray,
) -> ImageContext:
    object_mask = segment_foreground(img_at_size)
    object_area = max(1, int(object_mask.sum()))
    anomaly_mask = heatmap_at_size >= pixel_threshold
    anomaly_area_frac = float(np.logical_and(anomaly_mask, object_mask).sum()) / object_area
    embed_dist = float(np.linalg.norm(global_embedding - mean_good_embedding))
    inter = np.logical_and(object_mask, mean_good_silhouette).sum()
    union = np.logical_or(object_mask, mean_good_silhouette).sum()
    iou = (inter / union) if union > 0 else 1.0
    return ImageContext(
        object_mask=object_mask, anomaly_area_frac=anomaly_area_frac, n_regions=n_regions,
        global_embed_dist=embed_dist, shape_dissim=1.0 - float(iou),
    )


@dataclass(frozen=True)
class RegionContext:
    deep_feature: np.ndarray  # (C,) mean patch feature inside the region
    area_frac: float
    aspect_ratio: float
    fill_ratio: float
    mean_score: float
    peak_score: float
    color_shift: float
    image: ImageContext

    def handcrafted_vector(self) -> np.ndarray:
        return np.array(
            [
                self.area_frac, self.aspect_ratio, self.fill_ratio, self.mean_score, self.peak_score,
                self.color_shift, self.image.anomaly_area_frac, self.image.n_regions,
                self.image.global_embed_dist, self.image.shape_dissim,
            ],
            dtype=np.float32,
        )

    def combined_vector(self) -> np.ndarray:
        return np.concatenate([self.handcrafted_vector(), self.deep_feature.astype(np.float32)])


def _region_shape_stats(mask_at_size: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask_at_size)
    if len(xs) < 2:
        return 1.0, 1.0
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
    length, width = max(rw, rh), max(1.0, min(rw, rh))
    aspect_ratio = length / width
    fill_ratio = len(xs) / max(1.0, rw * rh)
    return float(aspect_ratio), float(fill_ratio)


def build_region_context(
    *,
    deep_feature: np.ndarray,
    mask_native: np.ndarray,
    heatmap_native: np.ndarray,
    img_at_size: np.ndarray,
    mean_good_image: np.ndarray,
    image_ctx: ImageContext,
) -> RegionContext:
    """`mask_native`/`heatmap_native` are at the native image resolution
    (where boxes are reported); resized down to image_ctx's scale
    (image_size x image_size) to compute shape/colour features consistently
    with the cached mean-good appearance."""
    size = img_at_size.shape[0]
    mask_small = cv2.resize(mask_native.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) > 0.3

    aspect_ratio, fill_ratio = _region_shape_stats(mask_small if mask_small.any() else mask_native)
    area_frac = float(mask_small.sum()) / max(1, image_ctx.object_mask.sum())
    mean_score = float(heatmap_native[mask_native].mean()) if mask_native.any() else 0.0
    peak_score = float(heatmap_native[mask_native].max()) if mask_native.any() else 0.0

    if mask_small.any():
        test_lab = cv2.cvtColor(img_at_size, cv2.COLOR_BGR2LAB).astype(np.float32)
        good_lab = cv2.cvtColor(mean_good_image, cv2.COLOR_BGR2LAB).astype(np.float32)
        color_shift = float(np.linalg.norm(test_lab[mask_small].mean(axis=0) - good_lab[mask_small].mean(axis=0)))
    else:
        color_shift = 0.0

    return RegionContext(
        deep_feature=deep_feature, area_frac=area_frac, aspect_ratio=aspect_ratio, fill_ratio=fill_ratio,
        mean_score=mean_score, peak_score=peak_score, color_shift=color_shift, image=image_ctx,
    )
