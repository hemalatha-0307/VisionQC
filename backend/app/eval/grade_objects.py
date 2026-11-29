"""Grade the object (PatchCore anomaly) pipeline for bottle + metal_nut.
Reports, per product, on the EVALUATION half (never tuned on) unless noted:
  - image AUROC, pixel AUROC (also on the FULL test set, for comparison with
    published PatchCore numbers)
  - at the calibrated threshold: image precision/recall/F1, accuracy,
    confusion matrix (good vs defective)
  - region-level: % of GT defect regions hit by a predicted region,
    false-alarm regions per good image (both post FIX 1's PASS-> zero
    regions / region_threshold filtering — see detect.py)
  - defect-type accuracy on hit regions, confusion matrix by type, and how
    often the low-confidence fallback to "anomaly" fires
  - avg time per image

Usage: python -m app.eval.grade_objects
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from app.core.anomaly.detect import verdict_and_regions  # noqa: E402
from app.core.anomaly.featurecache import get_or_compute  # noqa: E402
from app.core.anomaly.features import configure_torch_threads, get_shared_extractor  # noqa: E402
from app.core.anomaly.model import PatchCoreModel  # noqa: E402
from app.core.anomaly.region_features import build_region_context, compute_image_context, compute_or_load_mean_good  # noqa: E402
from app.core.anomaly.regions import gt_mask_components, mask_to_grid, mean_patch_feature  # noqa: E402
from app.core.anomaly.typeclassifier import TypeClassifier  # noqa: E402
from app.eval.metrics_io import merge_and_save  # noqa: E402

import yaml  # noqa: E402

DATA_ROOT = ROOT.parent / "data" / "mvtec"
SPLIT_PATH = ROOT / "metrics" / "mvtec_split.json"
MODELS_ROOT = ROOT / "models"
PRODUCTS = ["bottle", "metal_nut"]
PIXEL_AUROC_SAMPLE = 2_000_000
HIT_OVERLAP_FRAC = 0.10  # a GT region counts as "hit" once >=10% of its area is covered by a predicted region


def _mean_good_paths(product: str) -> list[Path]:
    return sorted((DATA_ROOT / product / "train" / "good").glob("*.png"))


def _load_items(product: str, items: list[dict], extractor, model: PatchCoreModel):
    """Yields (item, img, heatmap, image_score, elapsed_ms) for each item."""
    for item in items:
        image_path = DATA_ROOT / product / item["image"]
        t0 = time.perf_counter()
        patches, _glob = get_or_compute(product, item["image"], image_path, extractor)
        img = cv2.imread(str(image_path))
        h, w = img.shape[:2]
        heatmap, image_score, _raw = model.anomaly_map_from_patches(patches, out_size=(h, w))
        elapsed_ms = (time.perf_counter() - t0) * 1000
        yield item, img, patches, heatmap, image_score, elapsed_ms


def _image_level(product: str, items: list[dict], extractor, model: PatchCoreModel, min_area_px: int) -> dict:
    scores, labels, times_ms = [], [], []
    region_stats = {"gt_total": 0, "gt_hit": 0, "fa_regions": 0, "n_good": 0}
    type_hits, type_total, anomaly_fallbacks = 0, 0, 0
    type_confusion: dict[tuple[str, str], int] = {}

    type_clf = TypeClassifier.load(MODELS_ROOT / product) if TypeClassifier.exists(MODELS_ROOT / product) else None
    mean_good_image = mean_good_silhouette = None
    if type_clf is not None:
        mean_good_image, mean_good_silhouette = compute_or_load_mean_good(_mean_good_paths(product), model.image_size, MODELS_ROOT / product)

    for item, img, patches, heatmap, image_score, elapsed_ms in _load_items(product, items, extractor, model):
        defect_type = item["defect_type"]
        is_good = defect_type == "good"
        scores.append(image_score)
        labels.append(0 if is_good else 1)
        times_ms.append(elapsed_ms)

        status, kept_regions = verdict_and_regions(heatmap, image_score, model, min_area_px)

        if is_good:
            region_stats["n_good"] += 1
            region_stats["fa_regions"] += len(kept_regions)
            continue

        mask_path = DATA_ROOT / product / item["mask"]
        gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        gt_components = gt_mask_components(gt)
        region_stats["gt_total"] += len(gt_components)

        image_ctx = None
        if type_clf is not None and kept_regions:
            size = model.image_size
            img_at_size = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
            heatmap_at_size = cv2.resize(heatmap, (size, size), interpolation=cv2.INTER_AREA)
            global_embedding = extractor.extract_global(img)
            image_ctx = compute_image_context(
                img_at_size, heatmap_at_size, model.pixel_threshold, len(kept_regions),
                global_embedding, model.mean_good_embedding, mean_good_silhouette,
            )

        matched_gt: set[int] = set()
        for box, pred_mask, _peak in kept_regions:
            best_j, best_frac = -1, 0.0
            for j, gt_mask in enumerate(gt_components):
                if j in matched_gt:
                    continue
                frac = np.logical_and(pred_mask, gt_mask).sum() / max(1, int(gt_mask.sum()))
                if frac > best_frac:
                    best_frac, best_j = frac, j
            if best_frac >= HIT_OVERLAP_FRAC:
                matched_gt.add(best_j)
                region_stats["gt_hit"] += 1
                if type_clf is not None and image_ctx is not None:
                    grid_mask = mask_to_grid(pred_mask, model.grid_size)
                    deep_feat = mean_patch_feature(patches, grid_mask)
                    if deep_feat is not None:
                        ctx = build_region_context(
                            deep_feature=deep_feat, mask_native=pred_mask, heatmap_native=heatmap,
                            img_at_size=img_at_size, mean_good_image=mean_good_image, image_ctx=image_ctx,
                        )
                        pred_type, _conf = type_clf.predict(ctx)
                        type_total += 1
                        anomaly_fallbacks += int(pred_type == "anomaly")
                        if pred_type == defect_type:
                            type_hits += 1
                        type_confusion[(defect_type, pred_type)] = type_confusion.get((defect_type, pred_type), 0) + 1

    scores_arr = np.array(scores, dtype=np.float32)
    labels_arr = np.array(labels, dtype=np.uint8)
    image_auroc = float(roc_auc_score(labels_arr, scores_arr)) if len(set(labels)) > 1 else float("nan")

    preds = (scores_arr >= model.image_threshold).astype(np.uint8)
    tp = int(np.sum((preds == 1) & (labels_arr == 1)))
    fp = int(np.sum((preds == 1) & (labels_arr == 0)))
    fn = int(np.sum((preds == 0) & (labels_arr == 1)))
    tn = int(np.sum((preds == 0) & (labels_arr == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(labels_arr) if labels_arr.size else 0.0

    return {
        "image_auroc": round(image_auroc, 4),
        "image_precision": round(precision, 4),
        "image_recall": round(recall, 4),
        "image_f1": round(f1, 4),
        "image_accuracy": round(accuracy, 4),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "region_hit_rate": round(region_stats["gt_hit"] / region_stats["gt_total"], 4) if region_stats["gt_total"] else None,
        "gt_regions_total": region_stats["gt_total"],
        "gt_regions_hit": region_stats["gt_hit"],
        "false_alarms_per_good_image": round(region_stats["fa_regions"] / region_stats["n_good"], 4) if region_stats["n_good"] else None,
        "type_accuracy": round(type_hits / type_total, 4) if type_total else None,
        "type_confusion": {f"{a}->{b}": n for (a, b), n in type_confusion.items()},
        "anomaly_fallback_rate": round(anomaly_fallbacks / type_total, 4) if type_total else None,
        "avg_time_ms": round(float(np.mean(times_ms)), 2) if times_ms else None,
        "n_images": len(items),
    }


def _pixel_auroc(product: str, items: list[dict], extractor, model: PatchCoreModel) -> float:
    rng = np.random.default_rng(42)
    scores_parts, labels_parts = [], []
    for item, img, _patches, heatmap, _score, _ms in _load_items(product, items, extractor, model):
        h, w = img.shape[:2]
        if item["defect_type"] == "good":
            labels = np.zeros(h * w, dtype=np.uint8)
        else:
            gt = cv2.imread(str(DATA_ROOT / product / item["mask"]), cv2.IMREAD_GRAYSCALE)
            labels = (gt > 0).astype(np.uint8).ravel()
        scores_parts.append(heatmap.ravel())
        labels_parts.append(labels)

    scores = np.concatenate(scores_parts).astype(np.float32)
    labels = np.concatenate(labels_parts)
    if len(scores) > PIXEL_AUROC_SAMPLE:
        idx = rng.choice(len(scores), PIXEL_AUROC_SAMPLE, replace=False)
        scores, labels = scores[idx], labels[idx]
    if len(set(labels.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def grade_product(product: str, min_area_px: int) -> dict:
    model = PatchCoreModel.load(MODELS_ROOT / product)
    extractor = get_shared_extractor(image_size=model.image_size, pool_kernel=model.pool_kernel)
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["products"][product]
    evaluation = split["evaluation"]
    full_set = split["calibration"] + split["evaluation"]

    print(f"[{product}] evaluation half ({len(evaluation)} images)...", flush=True)
    eval_summary = _image_level(product, evaluation, extractor, model, min_area_px)
    eval_summary["pixel_auroc"] = round(_pixel_auroc(product, evaluation, extractor, model), 4)

    print(f"[{product}] full test set ({len(full_set)} images, for published-PatchCore comparison)...", flush=True)
    full_image_auroc = _image_level(product, full_set, extractor, model, min_area_px)["image_auroc"]

    return {
        "evaluation": eval_summary,
        "full_test_set_image_auroc": full_image_auroc,
        "n_full_test_set": len(full_set),
    }


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    configure_torch_threads(cfg.get("torch_threads", {}).get("eval", 1))
    min_area_px = cfg["objects"]["min_area_px"]

    results = {}
    for product in PRODUCTS:
        results[product] = grade_product(product, min_area_px)
        print(json.dumps(results[product], indent=2))

    merge_and_save("objects", {"per_product": results, "generated_from": "grade_objects.py"})
    print(f"\nWrote objects metrics to {ROOT / 'metrics' / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
