"""Grid-search the label diff thresholds (k_grad, light_tol, ab_tol) on
test_01..10 of each label product, then report held-out numbers on
test_11..20. Caches everything that doesn't depend on the swept thresholds
(alignment, light correction, the raw dL/dab diff) per image, so the grid
only re-runs the cheap threshold/scratch/group/classify steps.

Usage: python -m app.eval.tune_labels
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from app.core.align import map_box_to_original, refine_homography_ecc, warp_colour_to_reference  # noqa: E402
from app.core.label.classify import classify_label  # noqa: E402
from app.core.label.diff import compute_edge_aware_diff, detect_scratches, fit_light, group_regions  # noqa: E402
from app.core.label.pipeline import _line_of  # noqa: E402
from app.core.products import ProductLibrary  # noqa: E402
from app.eval.grade_labels import (  # noqa: E402
    HELD_OUT_IDS,
    PRODUCTS,
    TUNE_IDS,
    grade_product,
    print_report,
    read_label_annotations,
    summarize,
)
from app.eval.matching import DEEPPCB_IOU_THRESHOLD, Detection, match_detections  # noqa: E402
from app.eval.metrics_io import merge_and_save  # noqa: E402
from app.schemas import DEFECT_TYPE_IDS  # noqa: E402

DATA_ROOT = ROOT.parent / "data" / "labels"

K_GRAD_GRID = [0.35, 0.45, 0.55]
LIGHT_TOL_GRID = [9.0, 12.0, 15.0]
AB_TOL_GRID = [7.0, 9.0, 11.0]


class CachedLabel:
    def __init__(self, name: str, gt: list[Detection]):
        self.name = name
        self.gt = gt
        self.ref_cache = None
        self.test_lab_corrected: np.ndarray
        self.dL: np.ndarray
        self.dab: np.ndarray
        self.valid: np.ndarray
        self.roi: np.ndarray
        self.homography_inv: np.ndarray
        self.image_shape: tuple[int, int]


def build_cache(product_dir: str, product_id: str, image_ids: list[str], library: ProductLibrary, labels_cfg: dict) -> list[CachedLabel]:
    entry = library.get(product_id)
    cached = []
    for image_id in image_ids:
        name = f"test_{image_id}"
        img = cv2.imread(str(DATA_ROOT / product_dir / f"{name}.jpg"))
        gt = read_label_annotations(DATA_ROOT / product_dir / f"{name}.txt")

        test_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        match = library.match_against(entry, test_gray)
        if match is None:
            print(f"  WARNING: {product_dir}/{name} did not match during tuning; skipping")
            continue
        ref_gray = cv2.cvtColor(entry.reference_image, cv2.COLOR_BGR2GRAY)
        ecc = labels_cfg["ecc"]
        refined_h = refine_homography_ecc(ref_gray, test_gray, match.homography, blur_sigma=ecc["blur_sigma"], max_iterations=ecc["max_iterations"], eps=ecc["eps"])

        aligned, cover = warp_colour_to_reference(img, refined_h, entry.reference_image.shape[:2])
        kernel = np.ones((labels_cfg["valid_erode_px"],) * 2, np.uint8)
        valid = (cover > 0) & (cv2.erode(cover.astype(np.uint8), kernel) > 0)

        test_lab = cv2.GaussianBlur(cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), labels_cfg["blur_sigma"])
        roi = cv2.dilate(entry.label_cache.label_mask, np.ones((labels_cfg["roi_dilate_px"],) * 2, np.uint8)) > 0
        test_lab = fit_light(entry.label_cache.lab_blurred, test_lab, (entry.label_cache.label_mask > 0) & valid)

        d = test_lab - entry.label_cache.lab_blurred
        cb = CachedLabel(name, gt)
        cb.ref_cache = entry.label_cache
        cb.test_lab_corrected = test_lab
        cb.dL = d[..., 0]
        cb.dab = np.hypot(d[..., 1], d[..., 2])
        cb.valid = valid
        cb.roi = roi
        cb.homography_inv = np.linalg.inv(refined_h)
        cb.image_shape = (img.shape[0], img.shape[1])
        cached.append(cb)
    return cached


def evaluate_combo(cached: list[CachedLabel], labels_cfg: dict, *, k_grad: float, light_tol: float, ab_tol: float) -> float:
    acc_tp = acc_fp = acc_fn = 0
    sc = labels_cfg["scratch"]
    classify_cfg = labels_cfg["classify"]
    for cb in cached:
        edge = k_grad * cb.ref_cache.grad
        sL = np.abs(cb.dL) - edge
        hit = ((sL > light_tol) | (cb.dab - 0.3 * edge > ab_tol)) & cb.valid & cb.roi
        hit = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

        scratch_boxes, hit = detect_scratches(
            cb.ref_cache.lab_blurred, cb.test_lab_corrected, cb.dL, edge, cb.valid, cb.ref_cache.label_mask, cb.ref_cache.edge_band, hit,
            sc_l=sc["sc_l"], sc_c=sc["sc_c"], votes=sc["votes"], min_length=sc["min_length"], max_gap=sc["max_gap"],
            min_support=sc["min_support"], wide_blob_frac=sc["wide_blob_frac"],
        )
        regions = group_regions(hit, min_area=labels_cfg["min_area_px"], group_px=labels_cfg["group_px"], min_region=labels_cfg["min_region_px"])

        kept = []
        for region in regions:
            c = classify_label(
                region, cb.ref_cache, cb.ref_cache.lab_blurred, cb.test_lab_corrected, cb.dL, cb.dab,
                corner_margin_px=classify_cfg["corner_margin_px"], torn_corner_chroma_max=classify_cfg["torn_corner_chroma_max"],
                missing_text_resid=classify_cfg["missing_text_resid"], stain_ab_threshold=classify_cfg["stain_ab_threshold"],
                scratch_min_length=classify_cfg["scratch_min_length"], scratch_fill_max=classify_cfg["scratch_fill_max"],
                scratch_aspect_min=classify_cfg["scratch_aspect_min"],
            )
            if c.type in ("smudge", "stain") and c.median_dl > -labels_cfg["extra_min_dl"]:
                continue
            kept.append((region.box, c))

        merged: dict[tuple[int, str], tuple] = {}
        pred_ref: list[tuple[tuple[int, int, int, int], str]] = []
        for box, c in kept:
            li = _line_of(box, cb.ref_cache.text_line_boxes) if c.type in ("missing_text", "faded_print") else None
            if li is None:
                pred_ref.append((box, c.type))
                continue
            key = (li, c.type)
            if key in merged:
                b0 = merged[key]
                merged[key] = (min(b0[0], box[0]), min(b0[1], box[1]), max(b0[2], box[2]), max(b0[3], box[3]))
            else:
                merged[key] = box
        for (_, type_name), box in merged.items():
            pred_ref.append((box, type_name))
        for x1, y1, x2, y2 in scratch_boxes:
            pad = sc["box_pad_px"]
            pred_ref.append(((x1 - pad, y1 - pad, x2 + pad, y2 + pad), "scratch"))

        # ground truth is in test-image coordinates; map every predicted
        # (reference-frame) box back before matching, exactly as the real
        # pipeline does via map_box_to_original.
        pred = [
            Detection(box=map_box_to_original(box, cb.homography_inv, (cb.image_shape[1], cb.image_shape[0])), type_id=DEFECT_TYPE_IDS[type_name])
            for box, type_name in pred_ref
        ]

        outcome = match_detections(pred, cb.gt, DEEPPCB_IOU_THRESHOLD, type_aware=True)
        acc_tp += outcome.tp
        acc_fp += outcome.fp
        acc_fn += outcome.fn
    p = acc_tp / (acc_tp + acc_fp) if (acc_tp + acc_fp) > 0 else (1.0 if acc_fn == 0 else 0.0)
    r = acc_tp / (acc_tp + acc_fn) if (acc_tp + acc_fn) > 0 else (1.0 if acc_fp == 0 else 0.0)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def grid_search(cached_all: list[CachedLabel], labels_cfg: dict) -> tuple[dict, float, list[dict]]:
    best_f1, best, history = -1.0, {}, []
    combos = list(itertools.product(K_GRAD_GRID, LIGHT_TOL_GRID, AB_TOL_GRID))
    print(f"Grid-searching {len(combos)} combinations on {len(cached_all)} tune labels...", flush=True)
    for i, (k_grad, light_tol, ab_tol) in enumerate(combos):
        t0 = time.perf_counter()
        f1 = evaluate_combo(cached_all, labels_cfg, k_grad=k_grad, light_tol=light_tol, ab_tol=ab_tol)
        dt = time.perf_counter() - t0
        history.append({"k_grad": k_grad, "light_tol": light_tol, "ab_tol": ab_tol, "f1_type_aware": round(f1, 4)})
        marker = " *" if f1 > best_f1 else ""
        print(f"  combo {i + 1}/{len(combos)} k_grad={k_grad} light_tol={light_tol} ab_tol={ab_tol}  F1={f1:.3f} ({dt:.1f}s){marker}", flush=True)
        if f1 > best_f1:
            best_f1, best = f1, {"k_grad": k_grad, "light_tol": light_tol, "ab_tol": ab_tol}
    return best, best_f1, history


def write_config(cfg_path: Path, best: dict) -> None:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["labels"]["k_grad"] = best["k_grad"]
    cfg["labels"]["light_tol"] = best["light_tol"]
    cfg["labels"]["ab_tol"] = best["ab_tol"]
    cfg_path.write_text(yaml.dump(cfg, sort_keys=False), encoding="utf-8")


def main() -> int:
    cfg_path = ROOT / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    library = ProductLibrary(ROOT / "products", cfg)
    labels_cfg = cfg["labels"]

    baseline = {"k_grad": labels_cfg["k_grad"], "light_tol": labels_cfg["light_tol"], "ab_tol": labels_cfg["ab_tol"]}

    t0 = time.perf_counter()
    cached_all: list[CachedLabel] = []
    for product_dir, product_id in PRODUCTS.items():
        cached_all.extend(build_cache(product_dir, product_id, TUNE_IDS, library, labels_cfg))
    print(f"Cached {len(cached_all)} tune labels in {time.perf_counter() - t0:.1f}s", flush=True)

    baseline_f1 = evaluate_combo(cached_all, labels_cfg, **baseline)
    print(f"Baseline train F1 (type-aware): {baseline_f1:.3f}", flush=True)

    t0 = time.perf_counter()
    best_combo, best_f1, history = grid_search(cached_all, labels_cfg)
    print(f"Grid search finished in {time.perf_counter() - t0:.1f}s", flush=True)
    print(f"Best combo on train: {best_combo}  F1={best_f1:.3f}", flush=True)

    if best_f1 >= baseline_f1:
        write_config(cfg_path, best_combo)
        print(f"Wrote best combo to {cfg_path}")
        final_combo = best_combo
    else:
        print("Baseline already at least as good; keeping config.yaml unchanged.")
        final_combo = baseline

    final_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    per_product = {}
    all_boards = []
    for product_dir, product_id in PRODUCTS.items():
        boards = grade_product(product_dir, product_id, HELD_OUT_IDS, final_cfg, library, unseen=False)
        per_product[product_dir] = summarize(boards)
        all_boards.extend(boards)
    held_out_summary = summarize(all_boards)
    held_out_summary["per_product"] = per_product
    print("\n=== Held-out (test_11..20) with tuned config ===")
    for product_dir, s in per_product.items():
        print_report(f"Held-out — {product_dir}", s)
    print_report("Held-out — combined", held_out_summary)

    merge_and_save(
        "labels_tuning",
        {
            "tune_image_ids": TUNE_IDS,
            "held_out_image_ids": HELD_OUT_IDS,
            "baseline_params": baseline,
            "baseline_train_f1_type_aware": round(baseline_f1, 4),
            "best_params": final_combo,
            "best_train_f1_type_aware": round(best_f1, 4),
            "grid_history": history,
            "held_out": held_out_summary,
        },
    )
    print(f"\nWrote tuning results to {ROOT / 'metrics' / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
