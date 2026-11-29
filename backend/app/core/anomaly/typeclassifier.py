"""Defect-type classifier for detected object regions. Three interchangeable
kinds, fitted and compared on the CALIBRATION half by calibrate_objects.py
(cross-validated, best one kept — see that script for the comparison):

  - "knn": the original approach — k nearest neighbours in deep
    mean-patch-feature space, labelled by their CALIBRATION GT region's
    MVTec defect-type folder name; fewer than `min_agreement` of the k
    neighbours agreeing falls back to the generic "anomaly" type.
  - "handcrafted": sklearn LogisticRegression on hand-crafted region/image
    features only (region_features.py) — shape, score, colour-shift,
    silhouette-deviation cues.
  - "combined": LogisticRegression on hand-crafted + deep features
    concatenated.

For "handcrafted"/"combined", low predicted-probability on the winning
class (below `low_confidence_threshold`) falls back to "anomaly" the same
way `min_agreement` does for kNN.
"""
from __future__ import annotations

import pickle
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.core.anomaly.region_features import RegionContext

_FILE = "type_classifier.pkl"


@dataclass
class TypeClassifier:
    kind: str  # "knn" | "handcrafted" | "combined"
    labels: list[str]
    # knn
    knn_features: np.ndarray = field(default_factory=lambda: np.zeros((0, 1), dtype=np.float32))
    k: int = 3
    min_agreement: int = 2
    # handcrafted / combined
    sk_pipeline: object | None = None  # sklearn Pipeline(StandardScaler, LogisticRegression), picklable
    low_confidence_threshold: float = 0.5

    def predict(self, ctx: RegionContext) -> tuple[str, float]:
        """Returns (type, confidence) — confidence is the kNN agreement
        fraction (0-1) or the winning class's predicted probability."""
        if self.kind == "knn":
            return self._predict_knn(ctx.deep_feature)
        vec = ctx.handcrafted_vector() if self.kind == "handcrafted" else ctx.combined_vector()
        return self._predict_ml(vec)

    def _predict_knn(self, feature: np.ndarray) -> tuple[str, float]:
        if self.knn_features.shape[0] == 0:
            return "anomaly", 0.0
        dists = np.linalg.norm(self.knn_features - feature[None, :], axis=1)
        k = min(self.k, len(dists))
        idx = np.argsort(dists)[:k]
        neighbour_labels = [self.labels[i] for i in idx]
        label, count = Counter(neighbour_labels).most_common(1)[0]
        agreement = count / k
        if count < self.min_agreement:
            return "anomaly", agreement
        return label, agreement

    def _predict_ml(self, vec: np.ndarray) -> tuple[str, float]:
        if self.sk_pipeline is None:
            return "anomaly", 0.0
        proba = self.sk_pipeline.predict_proba(vec[None, :])[0]
        best_idx = int(np.argmax(proba))
        best_label = str(self.sk_pipeline.classes_[best_idx])
        confidence = float(proba[best_idx])
        if confidence < self.low_confidence_threshold:
            return "anomaly", confidence
        return best_label, confidence

    # --- persistence -----------------------------------------------------
    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        with open(model_dir / _FILE, "wb") as f:
            pickle.dump(self, f)
        # Clean up the old kNN-only on-disk format if present, so a loader
        # doesn't pick up a stale one by accident.
        old = model_dir / "type_knn.npz"
        if old.exists():
            old.unlink()

    @classmethod
    def load(cls, model_dir: Path) -> "TypeClassifier":
        with open(model_dir / _FILE, "rb") as f:
            return pickle.load(f)

    @classmethod
    def exists(cls, model_dir: Path) -> bool:
        return (model_dir / _FILE).exists()
