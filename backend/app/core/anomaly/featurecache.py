"""Disk cache for per-image patch-feature grids + global embeddings, keyed
by product/defect_type/image name. Training, threshold calibration, the
type-kNN fit, and grading all read from here instead of re-running the
resnet18 backbone on every pass — kept outside data/mvtec (which is
read-only) and outside backend/models (reserved for trained model
artifacts).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.core.anomaly.features import FeatureExtractor

CACHE_ROOT = Path(__file__).resolve().parent.parent.parent.parent / ".cache" / "mvtec_features"


def _cache_path(product: str, image_rel_path: str) -> Path:
    # image_rel_path like "test/broken_large/000.png"
    return CACHE_ROOT / product / (image_rel_path.replace("/", "__") + ".npz")


def get_or_compute(product: str, image_rel_path: str, image_path: Path, extractor: FeatureExtractor) -> tuple[np.ndarray, np.ndarray]:
    """Returns (patch_features (Hg, Wg, C), global_embedding (C3,))."""
    cache_path = _cache_path(product, image_rel_path)
    if cache_path.exists():
        data = np.load(cache_path)
        return data["patches"], data["global"]

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    patches = extractor.extract(img)
    glob = extractor.extract_global(img)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **{"patches": patches.astype(np.float32), "global": glob.astype(np.float32)})
    return patches, glob
