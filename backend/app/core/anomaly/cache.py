"""Lazy-load PatchCore models (and their defect-type classifiers) from
backend/models/<product_id>/, keeping at most 2 products in RAM at once
(the backbone itself is shared/stateless — see features.py)."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from app.core.anomaly.model import PatchCoreModel
from app.core.anomaly.typeclassifier import TypeClassifier

MAX_LOADED = 2


class AnomalyModelCache:
    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self._loaded: OrderedDict[str, tuple[PatchCoreModel, TypeClassifier | None]] = OrderedDict()

    def get(self, product_id: str) -> tuple[PatchCoreModel, TypeClassifier | None] | None:
        if product_id in self._loaded:
            self._loaded.move_to_end(product_id)
            return self._loaded[product_id]

        model_dir = self.models_dir / product_id
        if not (model_dir / "meta.json").exists():
            return None

        model = PatchCoreModel.load(model_dir)
        type_clf = TypeClassifier.load(model_dir) if TypeClassifier.exists(model_dir) else None

        self._loaded[product_id] = (model, type_clf)
        self._loaded.move_to_end(product_id)
        if len(self._loaded) > MAX_LOADED:
            self._loaded.popitem(last=False)
        return self._loaded[product_id]

    def has_model(self, product_id: str) -> bool:
        return (self.models_dir / product_id / "meta.json").exists()
