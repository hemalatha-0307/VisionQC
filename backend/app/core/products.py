"""Product library and golden-image matching. Syllabus: SIFT keypoints/
descriptors, FLANN matching, Lowe's ratio test, RANSAC homography estimation.
"""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from app.core.anomaly.cache import AnomalyModelCache
from app.core.anomaly.features import get_shared_extractor
from app.core.copper_map import to_copper_map
from app.core.label.reference_cache import LabelReferenceCache, prepare_label_reference

_FLANN_INDEX_KDTREE = 1


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "product"


@dataclass
class ProductEntry:
    id: str
    name: str
    line: str
    mode: str
    px_per_mm: float | None
    defect_types: list[str]
    thresholds: dict[str, float]
    active: bool = False
    reference_copper: np.ndarray | None = None  # pcb only: binary copper mask
    reference_image: np.ndarray | None = None  # label only: reference BGR image
    label_cache: LabelReferenceCache | None = None  # label only: precomputed mask/corners/text lines
    keypoints: list[cv2.KeyPoint] = field(default_factory=list)
    descriptors: np.ndarray | None = None


@dataclass(frozen=True)
class MatchResult:
    product_id: str
    homography: np.ndarray  # maps TEST(full-res) coords -> REFERENCE(full-res) coords
    inliers: int
    confidence: float


class ProductLibrary:
    def __init__(self, products_dir: str | Path, cfg: dict, models_dir: str | Path | None = None) -> None:
        self.products_dir = Path(products_dir)
        match_cfg = cfg["reference"]["match"]
        self.downscale: float = match_cfg["downscale"]
        self.ratio_test: float = match_cfg["ratio_test"]
        self.min_inliers: int = match_cfg["min_inliers"]
        self._labels_cfg: dict = cfg.get("labels", {})
        self._objects_cfg: dict = cfg.get("objects", {})
        self._sift = cv2.SIFT_create()
        self.entries: dict[str, ProductEntry] = {}
        self.models_dir = Path(models_dir) if models_dir is not None else self.products_dir.parent / "models"
        self.anomaly_cache = AnomalyModelCache(self.models_dir)
        self._load()

    def _load(self) -> None:
        if not self.products_dir.exists():
            return
        for folder in sorted(self.products_dir.iterdir()):
            if not folder.is_dir() or folder.name.startswith("_"):
                continue
            meta_path = folder / "meta.json"
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            entry = ProductEntry(
                id=meta["id"],
                name=meta["name"],
                line=meta["line"],
                mode=meta["mode"],
                px_per_mm=meta.get("px_per_mm"),
                defect_types=list(meta.get("defect_types", [])),
                thresholds=dict(meta.get("thresholds", {})),
            )
            ref_name = meta.get("reference")
            if entry.mode == "reference" and ref_name:
                ref_path = folder / ref_name
                if ref_path.exists():
                    self._prepare_reference(entry, ref_path)
                    entry.active = True
            elif entry.mode == "anomaly" and entry.line == "object":
                entry.active = self.anomaly_cache.has_model(entry.id)
            self.entries[entry.id] = entry

    def _prepare_reference(self, entry: ProductEntry, ref_path: Path) -> None:
        ref_img = cv2.imread(str(ref_path), cv2.IMREAD_UNCHANGED)
        if entry.line == "pcb":
            copper = to_copper_map(ref_img)
            entry.reference_copper = copper
            match_source = copper * 255
        elif entry.line == "label":
            if ref_img.ndim == 2:
                ref_bgr = cv2.cvtColor(ref_img, cv2.COLOR_GRAY2BGR)
            elif ref_img.shape[2] == 4:
                ref_bgr = cv2.cvtColor(ref_img, cv2.COLOR_BGRA2BGR)
            else:
                ref_bgr = ref_img
            entry.reference_image = ref_bgr
            entry.label_cache = prepare_label_reference(ref_bgr, self._labels_cfg)
            match_source = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        else:
            return
        self._prepare_match_source(entry, match_source)

    def _prepare_match_source(self, entry: ProductEntry, match_source_255: np.ndarray) -> None:
        """match_source_255 is an already-prepared uint8 image (0-255) in
        whatever domain-specific representation this product's line uses for
        SIFT (copper mask*255 for pcb, grayscale pixels for labels)."""
        small = cv2.resize(
            match_source_255.astype(np.uint8), None, fx=self.downscale, fy=self.downscale,
            interpolation=cv2.INTER_NEAREST,
        )
        keypoints, descriptors = self._sift.detectAndCompute(small, None)
        entry.keypoints = list(keypoints) if keypoints else []
        entry.descriptors = descriptors

    def get(self, product_id: str) -> ProductEntry | None:
        return self.entries.get(product_id)

    def list_entries(self) -> list[ProductEntry]:
        return list(self.entries.values())

    def register(
        self,
        *,
        name: str,
        line: str,
        mode: str,
        px_per_mm: float | None,
        reference_bytes: bytes | None,
        defect_types: list[str] | None = None,
        thresholds: dict[str, float] | None = None,
    ) -> ProductEntry:
        """Create a new product folder + meta.json on disk and register it in
        the library. Reference-mode PCB/label products get their SIFT
        descriptors prepared immediately, same as at startup."""
        base_id = _slugify(name)
        product_id = base_id
        suffix = 1
        while product_id in self.entries:
            suffix += 1
            product_id = f"{base_id}_{suffix}"

        folder = self.products_dir / product_id
        folder.mkdir(parents=True, exist_ok=True)

        entry = ProductEntry(
            id=product_id, name=name, line=line, mode=mode, px_per_mm=px_per_mm,
            defect_types=list(defect_types or []), thresholds=dict(thresholds or {}),
        )

        meta: dict = {
            "id": product_id, "name": name, "line": line, "mode": mode,
            "px_per_mm": px_per_mm, "defect_types": entry.defect_types, "thresholds": entry.thresholds,
        }

        if mode == "reference" and reference_bytes is not None:
            buffer = np.frombuffer(reference_bytes, dtype=np.uint8)
            ref_img = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
            if ref_img is None:
                shutil.rmtree(folder, ignore_errors=True)
                raise ValueError("Could not decode the uploaded reference image.")
            ref_path = folder / "reference.png"
            cv2.imwrite(str(ref_path), ref_img)
            meta["reference"] = "reference.png"
            if line in ("pcb", "label"):
                self._prepare_reference(entry, ref_path)
                entry.active = True

        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.entries[product_id] = entry
        return entry

    def remove(self, product_id: str) -> bool:
        if product_id not in self.entries:
            return False
        del self.entries[product_id]
        folder = self.products_dir / product_id
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        return True

    def active_pcb_products(self) -> list[ProductEntry]:
        return self.active_products("pcb")

    def active_label_products(self) -> list[ProductEntry]:
        return self.active_products("label")

    def active_products(self, line: str) -> list[ProductEntry]:
        return [e for e in self.entries.values() if e.active and e.line == line and e.mode == "reference"]

    def active_object_products(self) -> list[ProductEntry]:
        return [e for e in self.entries.values() if e.active and e.line == "object" and e.mode == "anomaly"]

    def match(self, test_source_255: np.ndarray, *, line: str) -> MatchResult | None:
        """Match a prepared (0-255) test image against every active
        reference-mode product of one line; return the best (most-inliers)
        match, or None if no product clears min_inliers."""
        best: MatchResult | None = None
        for entry in self.active_products(line):
            result = self.match_against(entry, test_source_255)
            if result is not None and (best is None or result.inliers > best.inliers):
                best = result
        return best

    def match_label(self, original_bgr: np.ndarray, test_gray: np.ndarray) -> MatchResult | None:
        """Match a label photo against the active label products. The two
        label layouts are near-identical geometrically, so when the top two
        SIFT matches are close, break the tie with a colour-histogram check
        on the warped test region vs each candidate's reference."""
        results: list[tuple[ProductEntry, MatchResult]] = []
        for entry in self.active_label_products():
            result = self.match_against(entry, test_gray)
            if result is not None:
                results.append((entry, result))
        if not results:
            return None
        results.sort(key=lambda er: er[1].inliers, reverse=True)
        if len(results) == 1 or results[0][1].inliers > results[1][1].inliers * 1.3:
            return results[0][1]

        best_entry, best_result, best_score = results[0][0], results[0][1], -1.0
        for entry, result in results[:2]:
            ref_img = entry.reference_image
            if ref_img is None:
                continue
            warped = cv2.warpPerspective(
                original_bgr, result.homography, (ref_img.shape[1], ref_img.shape[0])
            )
            score = _colour_hist_similarity(warped, ref_img)
            if score > best_score:
                best_score, best_entry, best_result = score, entry, result
        return best_result

    def match_object_against(self, entry: ProductEntry, original_bgr: np.ndarray) -> MatchResult | None:
        """Similarity-gated match against one specific object product (used
        both by auto-detection and when the caller already named a product
        via product_id, mirroring match_against's role for pcb/label)."""
        loaded = self.anomaly_cache.get(entry.id)
        if loaded is None:
            return None
        model, _type_clf = loaded
        extractor = get_shared_extractor(
            image_size=self._objects_cfg.get("image_size", 256), pool_kernel=self._objects_cfg.get("pool_kernel", 3)
        )
        threshold = self._objects_cfg.get("identify", {}).get("similarity_threshold", 0.75)
        sim = model.identify_similarity(original_bgr, extractor)
        if sim < threshold:
            return None
        return MatchResult(product_id=entry.id, homography=np.eye(3), inliers=0, confidence=sim)

    def match_object(self, original_bgr: np.ndarray) -> MatchResult | None:
        """Identify which object product (if any) an image shows: cosine
        similarity of its resnet18 global embedding to each product's mean
        good-image embedding (computed once at training time). No SIFT here
        — 3D objects don't have a single fixed appearance to match against,
        unlike a flat PCB or label."""
        best: MatchResult | None = None
        for entry in self.active_object_products():
            result = self.match_object_against(entry, original_bgr)
            if result is not None and (best is None or result.confidence > best.confidence):
                best = result
        return best

    def match_auto(self, original_bgr: np.ndarray, test_copper: np.ndarray) -> MatchResult | None:
        """Auto-detect across every active line (pcb + label + object): try
        each line's own representation and keep the overall best match.
        pcb-vs-label is compared by raw SIFT inlier count (same matching
        paradigm, so directly comparable); the object line uses a different
        scale (cosine similarity) so it's compared via the normalised
        `confidence` field instead, which both paradigms populate 0-1."""
        best = self.match(test_copper.astype(np.uint8) * 255, line="pcb")
        test_gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
        label_match = self.match_label(original_bgr, test_gray)
        if label_match is not None and (best is None or label_match.inliers > best.inliers):
            best = label_match
        object_match = self.match_object(original_bgr)
        if object_match is not None and (best is None or object_match.confidence > best.confidence):
            best = object_match
        return best

    def match_against(self, entry: ProductEntry, test_source_255: np.ndarray) -> MatchResult | None:
        if entry.descriptors is None or len(entry.keypoints) < 4:
            return None

        test_small = cv2.resize(
            test_source_255.astype(np.uint8),
            None,
            fx=self.downscale,
            fy=self.downscale,
            interpolation=cv2.INTER_NEAREST,
        )
        kp_test, des_test = self._sift.detectAndCompute(test_small, None)
        if des_test is None or len(kp_test) < 4:
            return None

        index_params = dict(algorithm=_FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        knn_matches = flann.knnMatch(des_test.astype(np.float32), entry.descriptors.astype(np.float32), k=2)

        good = []
        for pair in knn_matches:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.ratio_test * n.distance:
                good.append(m)
        if len(good) < 4:
            return None

        src_pts = np.float32([kp_test[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([entry.keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography_small, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if homography_small is None or inlier_mask is None:
            return None

        min_inliers = entry.thresholds.get("min_inliers", self.min_inliers)
        inliers = int(inlier_mask.sum())
        if inliers < min_inliers:
            return None

        scale = np.array([[self.downscale, 0, 0], [0, self.downscale, 0], [0, 0, 1]], dtype=np.float64)
        scale_inv = np.linalg.inv(scale)
        homography_full = scale_inv @ homography_small @ scale

        confidence = min(1.0, inliers / (3 * min_inliers))
        return MatchResult(product_id=entry.id, homography=homography_full, inliers=inliers, confidence=confidence)


def _colour_hist_similarity(warped_bgr: np.ndarray, ref_bgr: np.ndarray) -> float:
    """Correlation between HSV hue/saturation histograms of two same-sized
    images; used only to break near-ties between visually similar layouts."""
    a = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    b = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)
    hist_a = cv2.calcHist([a], [0, 1], None, [30, 32], [0, 180, 0, 256])
    hist_b = cv2.calcHist([b], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a)
    cv2.normalize(hist_b, hist_b)
    return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
