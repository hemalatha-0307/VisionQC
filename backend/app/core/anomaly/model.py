"""PatchCore anomaly model: memory-bank build (training, good images only)
and inference scoring (k=1 nearest-neighbour patch distance -> anomaly map
+ image score). Syllabus: memory-based anomaly detection, chunked k-NN
distance computation (torch.cdist) to keep peak RAM bounded.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from app.core.anomaly.coreset import greedy_coreset
from app.core.anomaly.features import FeatureExtractor

_CDIST_CHUNK = 2048  # patches per chunk when querying the memory bank, bounds peak RAM


@dataclass
class PatchCoreModel:
    product_id: str
    memory_bank: np.ndarray  # (M, C) float32, selected patch features from train/good
    grid_size: int  # Hg = Wg of the patch-feature grid (image_size / 8)
    image_size: int
    pool_kernel: int
    blur_sigma: float
    knn_k: int
    mean_good_embedding: np.ndarray  # (C3,) float32, for product identification
    image_threshold: float = 0.0
    pixel_threshold: float = 0.0
    region_threshold: float = 0.0  # min peak score for a region to be reported on REJECT (calibrate_objects.py)
    extra: dict = field(default_factory=dict)  # training provenance, metrics, etc.

    # --- persistence -------------------------------------------------------
    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        np.save(model_dir / "memory_bank.npy", self.memory_bank.astype(np.float32))
        np.save(model_dir / "mean_good_embedding.npy", self.mean_good_embedding.astype(np.float32))
        meta = {
            "product_id": self.product_id,
            "grid_size": self.grid_size,
            "image_size": self.image_size,
            "pool_kernel": self.pool_kernel,
            "blur_sigma": self.blur_sigma,
            "knn_k": self.knn_k,
            "image_threshold": self.image_threshold,
            "pixel_threshold": self.pixel_threshold,
            "region_threshold": self.region_threshold,
            "memory_bank_size": int(self.memory_bank.shape[0]),
            "memory_bank_dim": int(self.memory_bank.shape[1]),
            "extra": self.extra,
        }
        (model_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, model_dir: Path) -> "PatchCoreModel":
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        memory_bank = np.load(model_dir / "memory_bank.npy")
        mean_good_embedding = np.load(model_dir / "mean_good_embedding.npy")
        return cls(
            product_id=meta["product_id"],
            memory_bank=memory_bank,
            grid_size=meta["grid_size"],
            image_size=meta["image_size"],
            pool_kernel=meta["pool_kernel"],
            blur_sigma=meta["blur_sigma"],
            knn_k=meta["knn_k"],
            mean_good_embedding=mean_good_embedding,
            image_threshold=meta["image_threshold"],
            pixel_threshold=meta["pixel_threshold"],
            region_threshold=meta.get("region_threshold", meta["image_threshold"]),
            extra=meta.get("extra", {}),
        )

    # --- training ------------------------------------------------------------
    @classmethod
    def train(
        cls,
        product_id: str,
        good_image_paths: list[Path],
        extractor: FeatureExtractor,
        *,
        coreset_fraction: float,
        projection_dim: int,
        blur_sigma: float,
        knn_k: int,
    ) -> "PatchCoreModel":
        """Streams one train/good image at a time (extract -> discard the
        raw image) and writes straight into a preallocated array, so peak
        RAM never doubles the way a list-of-arrays + np.concatenate would."""
        n_images = len(good_image_paths)
        patches: np.ndarray | None = None
        global_sum: np.ndarray | None = None
        grid_size = extractor.image_size // 8
        offset = 0

        for path in good_image_paths:
            img = cv2.imread(str(path))
            if img is None:
                raise FileNotFoundError(f"Could not read image: {path}")
            fused = extractor.extract(img)  # (Hg, Wg, C)
            flat = fused.reshape(-1, fused.shape[-1])

            if patches is None:
                grid_size = fused.shape[0]
                feature_dim = fused.shape[-1]
                patches = np.empty((n_images * grid_size * grid_size, feature_dim), dtype=np.float32)

            patches[offset : offset + flat.shape[0]] = flat
            offset += flat.shape[0]

            glob = extractor.extract_global(img)
            global_sum = glob.copy() if global_sum is None else global_sum + glob
            del img, fused, flat

        assert patches is not None and global_sum is not None
        patches = patches[:offset]
        mean_good_embedding = (global_sum / n_images).astype(np.float32)

        memory_bank = greedy_coreset(patches, coreset_fraction, projection_dim)

        return cls(
            product_id=product_id,
            memory_bank=memory_bank,
            grid_size=grid_size,
            image_size=extractor.image_size,
            pool_kernel=extractor.pool_kernel,
            blur_sigma=blur_sigma,
            knn_k=knn_k,
            mean_good_embedding=mean_good_embedding,
            extra={"n_train_images": len(good_image_paths), "n_train_patches": int(patches.shape[0])},
        )

    # --- inference -----------------------------------------------------------
    def score_patches(self, patch_features: np.ndarray) -> np.ndarray:
        """Per-patch k=1 nearest-memory-bank distance. `patch_features` is
        (N, C). Chunked so peak RAM is bounded regardless of N."""
        query = torch.from_numpy(patch_features.astype(np.float32))
        bank = torch.from_numpy(self.memory_bank.astype(np.float32))
        distances = np.empty(query.shape[0], dtype=np.float32)
        for start in range(0, query.shape[0], _CDIST_CHUNK):
            chunk = query[start : start + _CDIST_CHUNK]
            d = torch.cdist(chunk, bank)  # (chunk, M)
            nearest = d.topk(self.knn_k, largest=False, dim=1).values
            distances[start : start + chunk.shape[0]] = nearest.mean(dim=1).numpy()
        return distances

    def anomaly_map_from_patches(self, patch_grid: np.ndarray, *, out_size: tuple[int, int]) -> tuple[np.ndarray, float, np.ndarray]:
        """Returns (blurred heatmap at `out_size` = (h, w), image_score, raw
        (Hg, Wg) distance grid). Takes an already-extracted patch grid, so
        calibration/evaluation/grading can reuse cached features instead of
        re-running the backbone."""
        hg, wg, c = patch_grid.shape
        distances = self.score_patches(patch_grid.reshape(-1, c)).reshape(hg, wg)

        upsampled = cv2.resize(distances, out_size[::-1], interpolation=cv2.INTER_CUBIC)
        k = max(1, int(self.blur_sigma * 3) | 1)  # odd kernel, ~3 sigma
        blurred = cv2.GaussianBlur(upsampled, (k, k), self.blur_sigma)
        image_score = float(distances.max())
        return blurred, image_score, distances

    def anomaly_map(self, img_bgr: np.ndarray, extractor: FeatureExtractor, *, out_size: tuple[int, int]) -> tuple[np.ndarray, float, np.ndarray]:
        """Same as `anomaly_map_from_patches`, extracting features fresh
        from a BGR image (the live inspect path)."""
        fused = extractor.extract(img_bgr)
        return self.anomaly_map_from_patches(fused, out_size=out_size)

    def identify_similarity(self, img_bgr: np.ndarray, extractor: FeatureExtractor) -> float:
        emb = extractor.extract_global(img_bgr)
        a, b = emb, self.mean_good_embedding
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-8
        return float(np.dot(a, b) / denom)
