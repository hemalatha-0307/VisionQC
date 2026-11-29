"""Train (or retrain) a PatchCore anomaly model for one object product:
builds the memory bank from train/good, calibrates image/pixel thresholds
and fits the defect-type kNN on the CALIBRATION half of the test set, and
saves everything to backend/models/<product_id>/.

Usage: python -m app.anomaly_train --product bottle
       python -m app.anomaly_train --product metal_nut
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.anomaly.featurecache import get_or_compute  # noqa: E402
from app.core.anomaly.features import configure_torch_threads, get_shared_extractor  # noqa: E402
from app.core.anomaly.model import PatchCoreModel  # noqa: E402
from app.core.anomaly.regions import gt_mask_components, mask_to_grid, mean_patch_feature  # noqa: E402
from app.core.anomaly.typeclassifier import TypeClassifier  # noqa: E402

import yaml  # noqa: E402

DATA_ROOT = ROOT.parent / "data" / "mvtec"
MODELS_ROOT = ROOT / "models"
SPLIT_PATH = ROOT / "metrics" / "mvtec_split.json"


def _best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-8, None)
    f1 = f1[:-1]
    if len(f1) == 0 or len(thresholds) == 0:
        return float(np.median(scores))
    return float(thresholds[int(np.argmax(f1))])


def train_product(product_id: str, cfg: dict) -> dict:
    obj_cfg = cfg["objects"]
    t_start = time.perf_counter()

    extractor = get_shared_extractor(image_size=obj_cfg["image_size"], pool_kernel=obj_cfg["pool_kernel"])

    good_dir = DATA_ROOT / product_id / "train" / "good"
    good_paths = sorted(good_dir.glob("*.png"))
    print(f"[{product_id}] training memory bank from {len(good_paths)} good images...")
    t0 = time.perf_counter()
    model = PatchCoreModel.train(
        product_id, good_paths, extractor,
        coreset_fraction=obj_cfg["coreset_fraction"], projection_dim=obj_cfg["projection_dim"],
        blur_sigma=obj_cfg["blur_sigma"], knn_k=obj_cfg["knn_k"],
    )
    train_s = time.perf_counter() - t0
    print(f"[{product_id}] memory bank: {model.memory_bank.shape[0]} patches x {model.memory_bank.shape[1]}d ({train_s:.1f}s)")

    model_dir = MODELS_ROOT / product_id
    model_dir.mkdir(parents=True, exist_ok=True)
    # One representative good image, copied alongside the model so the
    # live "Reference" tab never needs to read data/mvtec/ (read-only,
    # and not guaranteed present on every machine running the app).
    ref_img = cv2.imread(str(good_paths[0]))
    cv2.imwrite(str(model_dir / "reference_good.jpg"), ref_img)

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["products"][product_id]
    calibration = split["calibration"]

    image_scores, image_labels = [], []
    pixel_scores_all, pixel_labels_all = [], []
    type_features, type_labels = [], []

    print(f"[{product_id}] scoring {len(calibration)} calibration images...")
    for item in calibration:
        image_rel = item["image"]
        defect_type = item["defect_type"]
        image_path = DATA_ROOT / product_id / image_rel
        patches, _glob = get_or_compute(product_id, image_rel, image_path, extractor)

        img = cv2.imread(str(image_path))
        h, w = img.shape[:2]
        heatmap, image_score, raw_grid = model.anomaly_map_from_patches(patches, out_size=(h, w))

        image_scores.append(image_score)
        image_labels.append(0 if defect_type == "good" else 1)

        if defect_type == "good":
            pixel_scores_all.append(heatmap.ravel())
            pixel_labels_all.append(np.zeros(h * w, dtype=np.uint8))
        else:
            mask_path = DATA_ROOT / product_id / item["mask"]
            gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            pixel_scores_all.append(heatmap.ravel())
            pixel_labels_all.append((gt > 0).astype(np.uint8).ravel())

            for comp_mask in gt_mask_components(gt):
                grid_mask = mask_to_grid(comp_mask, model.grid_size)
                feat = mean_patch_feature(patches, grid_mask)
                if feat is not None:
                    type_features.append(feat)
                    type_labels.append(defect_type)

    image_scores_arr = np.array(image_scores, dtype=np.float32)
    image_labels_arr = np.array(image_labels, dtype=np.uint8)
    model.image_threshold = _best_f1_threshold(image_labels_arr, image_scores_arr)

    pixel_scores_cat = np.concatenate(pixel_scores_all).astype(np.float32)
    pixel_labels_cat = np.concatenate(pixel_labels_all)
    # pixel threshold search is expensive over every pixel; subsample for speed,
    # it's still a direct best-F1 pick, not a hyperparameter sweep
    rng = np.random.default_rng(42)
    if len(pixel_scores_cat) > 2_000_000:
        idx = rng.choice(len(pixel_scores_cat), 2_000_000, replace=False)
        pixel_scores_sample, pixel_labels_sample = pixel_scores_cat[idx], pixel_labels_cat[idx]
    else:
        pixel_scores_sample, pixel_labels_sample = pixel_scores_cat, pixel_labels_cat
    model.pixel_threshold = _best_f1_threshold(pixel_labels_sample, pixel_scores_sample)
    model.region_threshold = model.image_threshold  # sane starting point; calibrate_objects.py refines it

    # A baseline kNN classifier — run `python -m app.eval.calibrate_objects`
    # afterward to also calibrate region_threshold and cross-validate it
    # against the hand-crafted/combined alternatives (see that script).
    type_clf = TypeClassifier(
        kind="knn",
        knn_features=np.array(type_features, dtype=np.float32) if type_features else np.zeros((0, model.memory_bank.shape[1]), dtype=np.float32),
        labels=type_labels, k=obj_cfg["type_knn"]["k"], min_agreement=obj_cfg["type_knn"]["min_agreement"],
    )

    model_dir = MODELS_ROOT / product_id
    model.save(model_dir)
    type_clf.save(model_dir)

    total_s = time.perf_counter() - t_start
    summary = {
        "product_id": product_id,
        "n_train_images": len(good_paths),
        "memory_bank_size": int(model.memory_bank.shape[0]),
        "memory_bank_dim": int(model.memory_bank.shape[1]),
        "train_seconds": round(train_s, 1),
        "total_seconds": round(total_s, 1),
        "image_threshold": round(model.image_threshold, 4),
        "pixel_threshold": round(model.pixel_threshold, 4),
        "n_type_regions": len(type_labels),
    }
    print(f"[{product_id}] done in {total_s:.1f}s — {json.dumps(summary, indent=2)}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--product", required=True, choices=["bottle", "metal_nut"])
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    configure_torch_threads(cfg.get("torch_threads", {}).get("eval", 1))
    train_product(args.product, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
