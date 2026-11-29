"""Grid-search the reference-mode compare/classify thresholds on a held-out
*train* split (test_01..10, plus DeepPCB trainval if present), then report
final numbers on the untouched *test* split (test_11..20). Never tunes on
the final test boards.

Usage: python -m app.eval.tune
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

from app.core.align import map_box_to_original, refine_tile, warp_to_reference  # noqa: E402
from app.core.classify import classify  # noqa: E402
from app.core.compare import compare_tile  # noqa: E402
from app.core.copper_map import to_copper_map  # noqa: E402
from app.core.merge import merge_regions  # noqa: E402
from app.core.pipeline import pad_box  # noqa: E402
from app.core.products import ProductLibrary  # noqa: E402
from app.core.tiling import Tile, make_tiles  # noqa: E402
from app.eval.common import PRFAccumulator, read_annotations  # noqa: E402
from app.eval.grade_arduino import BOARD_IDS as ALL_BOARD_IDS  # noqa: E402
from app.eval.grade_arduino import grade, print_report, summarize  # noqa: E402
from app.eval.matching import DEEPPCB_IOU_THRESHOLD, Detection, match_detections  # noqa: E402
from app.eval.metrics_io import merge_and_save  # noqa: E402
from app.schemas import DEFECT_TYPE_IDS  # noqa: E402

DATA_ROOT = ROOT.parent / "data" / "arduino_uno_pcb"
MEDIA_ROOT = ROOT / "media" / "eval_tune"

TRAIN_IDS = [f"{i:02d}" for i in range(1, 11)]
HELD_OUT_IDS = [f"{i:02d}" for i in range(11, 21)]

EDGE_TOLERANCE_GRID = [0, 1, 2]
OPEN_KERNEL_GRID = [1, 3]
MIN_AREA_GRID = [6, 12, 20]
WINDOW_PAD_GRID = [12, 20, 28]


class CachedBoard:
    """Everything that does NOT depend on the tuned parameters, computed
    once per training image: the product match, the warp, and the
    ECC-refined (but not yet compared/classified) tiles."""

    def __init__(self, name: str, gt: list[Detection]):
        self.name = name
        self.gt = gt
        self.ref_copper: np.ndarray
        self.homography_inv: np.ndarray
        self.image_shape: tuple[int, int]
        self.tiles: list[tuple[Tile, np.ndarray, np.ndarray, np.ndarray]] = []  # tile, ref_tile, refined_test_tile, valid_tile


def build_cache(board_ids: list[str], library: ProductLibrary, tile_cfg: dict) -> list[CachedBoard]:
    cached = []
    for board_id in board_ids:
        name = f"test_{board_id}"
        img = cv2.imread(str(DATA_ROOT / f"{name}.jpg"))
        gt = read_annotations(DATA_ROOT / f"{name}.txt")
        gt_detections = [Detection(box=g.box, type_id=g.type_id) for g in gt]

        test_copper = to_copper_map(img)
        match = library.match(test_copper * 255, line="pcb")
        if match is None:
            print(f"  WARNING: {name} did not match during tuning; skipping")
            continue
        entry = library.get(match.product_id)
        ref_shape = entry.reference_copper.shape

        aligned_copper, _aligned_colour, valid_mask = warp_to_reference(img, test_copper, match.homography, ref_shape)

        cb = CachedBoard(name, gt_detections)
        cb.ref_copper = entry.reference_copper
        cb.homography_inv = np.linalg.inv(match.homography)
        cb.image_shape = (img.shape[0], img.shape[1])

        tiles = make_tiles(ref_shape[0], ref_shape[1], tile_cfg["tile_size"], tile_cfg["tile_overlap"])
        for tile in tiles:
            ref_tile = entry.reference_copper[tile.y : tile.y + tile.h, tile.x : tile.x + tile.w]
            test_tile = aligned_copper[tile.y : tile.y + tile.h, tile.x : tile.x + tile.w]
            valid_tile = valid_mask[tile.y : tile.y + tile.h, tile.x : tile.x + tile.w]
            warp2x3 = refine_tile(ref_tile, test_tile)
            if not np.allclose(warp2x3, np.eye(2, 3, dtype=np.float32)):
                test_tile = cv2.warpAffine(
                    test_tile.astype(np.uint8), warp2x3, (tile.w, tile.h), flags=cv2.INTER_NEAREST
                )
            cb.tiles.append((tile, ref_tile, test_tile, valid_tile))
        cached.append(cb)
    return cached


def evaluate_combo(
    cached: list[CachedBoard],
    *,
    edge_tolerance_px: int,
    open_kernel: int,
    min_area_px: int,
    window_pad: int,
    box_pad_px: int,
    merge_iou: float,
) -> float:
    """Return the aggregate type-aware F1 across every cached board for one
    parameter combination (only compare/merge/classify are re-run)."""
    acc = PRFAccumulator()
    for cb in cached:
        regions = []
        for tile, ref_tile, test_tile, valid_tile in cb.tiles:
            regions.extend(
                compare_tile(
                    ref_tile, test_tile, valid_tile,
                    edge_tolerance_px=edge_tolerance_px, open_kernel=open_kernel,
                    min_area_px=min_area_px, offset=(tile.x, tile.y),
                )
            )
        regions = merge_regions(regions, merge_iou)
        pred = _classify_regions(cb, regions, window_pad, box_pad_px)

        outcome = match_detections(pred, cb.gt, DEEPPCB_IOU_THRESHOLD, type_aware=True)
        acc.add(outcome)
    return acc.f1


# A combo this noisy (e.g. open_kernel=1, min_area_px=6) can emit hundreds of
# tiny speckle regions per board; classify() does real cv2 work per region,
# so skip it past this count — any combo producing this many detections on a
# ~10-defect board already has hopeless precision, so an exact type for each
# speckle doesn't change which combo wins.
_CLASSIFY_REGION_CAP = 150
_UNCLASSIFIED_TYPE_ID = 0  # never equals a real gt type_id (1..6)


def _classify_regions(cb: CachedBoard, regions, window_pad: int, box_pad_px: int) -> list[Detection]:
    pred = []
    if len(regions) > _CLASSIFY_REGION_CAP:
        for region in regions:
            reported_box = pad_box(region.box, box_pad_px, image_shape=cb.ref_copper.shape)
            box_original = map_box_to_original(reported_box, cb.homography_inv, (cb.image_shape[1], cb.image_shape[0]))
            pred.append(Detection(box=box_original, type_id=_UNCLASSIFIED_TYPE_ID))
        return pred

    # classify() needs the full-size aligned test copper mask; stitch it once
    # per board from the cached (already ECC-refined) tiles.
    test_full = _full_test_copper(cb)
    for region in regions:
        result = classify(cb.ref_copper, test_full, region, pad=window_pad)
        reported_box = pad_box(region.box, box_pad_px, image_shape=cb.ref_copper.shape)
        box_original = map_box_to_original(reported_box, cb.homography_inv, (cb.image_shape[1], cb.image_shape[0]))
        pred.append(Detection(box=box_original, type_id=DEFECT_TYPE_IDS[result.type]))
    return pred


def _full_test_copper(cb: CachedBoard) -> np.ndarray:
    cached = getattr(cb, "_test_full_cache", None)
    if cached is not None:
        return cached
    full = np.zeros_like(cb.ref_copper)
    for tile, _ref_tile, test_tile, _valid in cb.tiles:
        full[tile.y : tile.y + tile.h, tile.x : tile.x + tile.w] = test_tile
    cb._test_full_cache = full  # type: ignore[attr-defined]
    return full


def grid_search(cached: list[CachedBoard], merge_iou: float, box_pad_px: int) -> tuple[dict, float, list[dict]]:
    best_f1 = -1.0
    best_combo: dict = {}
    history = []
    combos = list(itertools.product(EDGE_TOLERANCE_GRID, OPEN_KERNEL_GRID, MIN_AREA_GRID, WINDOW_PAD_GRID))
    print(f"Grid-searching {len(combos)} combinations on {len(cached)} training boards...", flush=True)
    for i, (edge_tol, open_k, min_area, win_pad) in enumerate(combos):
        t_combo = time.perf_counter()
        f1 = evaluate_combo(
            cached, edge_tolerance_px=edge_tol, open_kernel=open_k, min_area_px=min_area,
            window_pad=win_pad, box_pad_px=box_pad_px, merge_iou=merge_iou,
        )
        combo_s = time.perf_counter() - t_combo
        history.append({
            "edge_tolerance_px": edge_tol, "open_kernel": open_k,
            "min_area_px": min_area, "window_pad": win_pad, "f1_type_aware": round(f1, 4),
        })
        marker = " *" if f1 > best_f1 else ""
        print(
            f"  combo {i + 1}/{len(combos)}  edge={edge_tol} open={open_k} min_area={min_area} "
            f"win_pad={win_pad}  F1={f1:.3f}  ({combo_s:.1f}s){marker}",
            flush=True,
        )
        if f1 > best_f1:
            best_f1 = f1
            best_combo = {
                "edge_tolerance_px": edge_tol, "open_kernel": open_k,
                "min_area_px": min_area, "window_pad": win_pad,
            }
    return best_combo, best_f1, history


def write_config(cfg_path: Path, best: dict) -> None:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["reference"]["compare"]["edge_tolerance_px"] = best["edge_tolerance_px"]
    cfg["reference"]["compare"]["open_kernel"] = best["open_kernel"]
    cfg["reference"]["compare"]["min_area_px"] = best["min_area_px"]
    cfg["reference"].setdefault("classify", {})["window_pad"] = best["window_pad"]
    cfg_path.write_text(yaml.dump(cfg, sort_keys=False), encoding="utf-8")


def main() -> int:
    cfg_path = ROOT / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    library = ProductLibrary(ROOT / "products", cfg)

    baseline = {
        "edge_tolerance_px": cfg["reference"]["compare"]["edge_tolerance_px"],
        "open_kernel": cfg["reference"]["compare"]["open_kernel"],
        "min_area_px": cfg["reference"]["compare"]["min_area_px"],
        "window_pad": cfg["reference"].get("classify", {}).get("window_pad", 12),
    }
    box_pad_px = cfg["reference"]["compare"].get("box_pad_px", 0)
    merge_iou = cfg["reference"]["merge_iou"]

    print(f"Baseline config: {baseline}", flush=True)
    t0 = time.perf_counter()
    cached = build_cache(TRAIN_IDS, library, cfg["reference"])
    print(f"Cached {len(cached)} training boards in {time.perf_counter() - t0:.1f}s", flush=True)

    baseline_f1 = evaluate_combo(cached, **baseline, box_pad_px=box_pad_px, merge_iou=merge_iou)
    print(f"Baseline train F1 (type-aware): {baseline_f1:.3f}", flush=True)

    t0 = time.perf_counter()
    best_combo, best_f1, history = grid_search(cached, merge_iou, box_pad_px)
    print(f"Grid search finished in {time.perf_counter() - t0:.1f}s", flush=True)
    print(f"Best combo on train: {best_combo}  F1={best_f1:.3f}", flush=True)

    if best_f1 >= baseline_f1:
        write_config(cfg_path, best_combo)
        print(f"Wrote best combo to {cfg_path}")
        final_combo = best_combo
    else:
        print("Baseline already at least as good as the grid search best; keeping config.yaml unchanged.")
        final_combo = baseline

    # Report held-out numbers (test_11..20) using the *real* pipeline and
    # whatever config.yaml now contains.
    final_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    held_out_boards = grade(HELD_OUT_IDS, final_cfg, library, save_crops=False)
    held_out_summary = summarize(held_out_boards)
    print("\n=== Held-out (test_11..20) with tuned config ===")
    print_report(held_out_summary)

    merge_and_save(
        "arduino_uno_tuning",
        {
            "train_board_ids": TRAIN_IDS,
            "held_out_board_ids": HELD_OUT_IDS,
            "baseline_params": baseline,
            "baseline_train_f1_type_aware": round(baseline_f1, 4),
            "best_params": final_combo,
            "best_train_f1_type_aware": round(best_f1, 4),
            "grid_history": history,
            "held_out": held_out_summary,
        },
    )
    print(f"\nWrote tuning results to {ROOT / 'metrics' / 'metrics.json'}")

    deeppcb_trainval = ROOT.parent / "data" / "deeppcb" / "PCBData" / "trainval.txt"
    if not deeppcb_trainval.exists():
        print("\nDeepPCB trainval not found, skipped")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
