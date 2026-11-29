"""Object (anomaly-mode) inspection pipeline: PatchCore scoring -> verdict +
region filtering (detect.py) -> defect-type classification -> severity from
config. No geometric alignment step — PatchCore scores the whole image
directly at its own resolution, so detected boxes are already in
original-image coordinates (image_size resize has no centre crop, so
nothing is cropped out of frame).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.core.anomaly.detect import verdict_and_regions
from app.core.anomaly.features import get_shared_extractor
from app.core.anomaly.model import PatchCoreModel
from app.core.anomaly.region_features import build_region_context, compute_image_context, compute_or_load_mean_good
from app.core.anomaly.regions import mask_to_grid, mean_patch_feature
from app.core.anomaly.typeclassifier import TypeClassifier
from app.core.products import ProductEntry

Box = tuple[int, int, int, int]
DATA_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "mvtec"


@dataclass(frozen=True)
class ObjectDetection:
    box: Box  # original image coordinates
    type: str
    confidence: float
    area_px: int


@dataclass
class ObjectPipelineResult:
    detections: list[ObjectDetection]
    heatmap: np.ndarray  # float32, original image resolution — raw patch distance, upsampled+blurred
    image_score: float
    image_threshold: float
    status: str  # "PASS" | "REJECT"
    preprocess_ms: float
    match_ms: float
    compare_ms: float
    classify_ms: float


def _confidence_from_margin(value: float, threshold: float) -> float:
    """How far above the pixel threshold a region's mean score sits, mapped
    to a 0.5-0.99 confidence band (same shape as the other lines' area-based
    confidence helpers)."""
    margin = (value - threshold) / max(abs(threshold), 1e-6)
    scaled = 1.0 - np.exp(-max(0.0, margin) * 2.0)
    return float(np.clip(0.5 + 0.49 * scaled, 0.5, 0.99))


def _mean_good_paths(product_id: str) -> list[Path]:
    good_dir = DATA_ROOT / product_id / "train" / "good"
    return sorted(good_dir.glob("*.png"))


def run_object_pipeline(
    original_bgr: np.ndarray,
    entry: ProductEntry,
    model: PatchCoreModel,
    type_clf: TypeClassifier | None,
    cfg: dict,
    model_dir: Path,
) -> ObjectPipelineResult:
    obj_cfg = cfg["objects"]
    extractor = get_shared_extractor(image_size=obj_cfg["image_size"], pool_kernel=obj_cfg["pool_kernel"])

    t0 = time.perf_counter()
    h, w = original_bgr.shape[:2]
    heatmap, image_score, _raw_grid = model.anomaly_map(original_bgr, extractor, out_size=(h, w))
    compare_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    status, kept_regions = verdict_and_regions(heatmap, image_score, model, obj_cfg["min_area_px"])

    detections: list[ObjectDetection] = []
    if kept_regions:
        size = model.image_size
        img_at_size = cv2.resize(original_bgr, (size, size), interpolation=cv2.INTER_AREA)
        heatmap_at_size = cv2.resize(heatmap, (size, size), interpolation=cv2.INTER_AREA)
        patch_grid = extractor.extract(original_bgr)

        image_ctx = None
        mean_good_image = None
        if type_clf is not None:
            mean_good_image, mean_good_silhouette = compute_or_load_mean_good(
                _mean_good_paths(entry.id), size, model_dir
            )
            global_embedding = extractor.extract_global(original_bgr)
            image_ctx = compute_image_context(
                img_at_size, heatmap_at_size, model.pixel_threshold, len(kept_regions),
                global_embedding, model.mean_good_embedding, mean_good_silhouette,
            )

        for box, mask, _peak_score in kept_regions:
            region_mean = float(heatmap[mask].mean())
            confidence = _confidence_from_margin(region_mean, model.pixel_threshold)

            defect_type = "anomaly"
            if type_clf is not None and image_ctx is not None:
                grid_mask = mask_to_grid(mask, model.grid_size)
                deep_feat = mean_patch_feature(patch_grid, grid_mask)
                if deep_feat is not None:
                    ctx = build_region_context(
                        deep_feature=deep_feat, mask_native=mask, heatmap_native=heatmap,
                        img_at_size=img_at_size, mean_good_image=mean_good_image, image_ctx=image_ctx,
                    )
                    defect_type, _confidence_of_type = type_clf.predict(ctx)

            detections.append(ObjectDetection(box=box, type=defect_type, confidence=confidence, area_px=int(mask.sum())))
    classify_ms = (time.perf_counter() - t0) * 1000

    return ObjectPipelineResult(
        detections=detections,
        heatmap=heatmap,
        image_score=image_score,
        image_threshold=model.image_threshold,
        status=status,
        preprocess_ms=0.0,
        match_ms=0.0,
        compare_ms=compare_ms,
        classify_ms=classify_ms,
    )
