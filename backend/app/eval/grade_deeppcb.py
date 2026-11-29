"""Grade the comparison+classification steps against DeepPCB, if present.

DeepPCB images are already 640x640 grayscale and pre-aligned test/template
pairs, so this bypasses product matching and alignment entirely and treats
the whole image as a single tile — unlike grade_arduino.py, which exercises
the full pipeline.inspect() including SIFT matching and warping.

Usage: python -m app.eval.grade_deeppcb
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from app.core.classify import classify  # noqa: E402
from app.core.compare import compare_tile  # noqa: E402
from app.core.copper_map import to_copper_map  # noqa: E402
from app.core.merge import merge_regions  # noqa: E402
from app.core.pipeline import pad_box  # noqa: E402
from app.eval.common import (  # noqa: E402
    PCB_TYPES,
    BoardResult,
    PRFAccumulator,
    confusion_from_boards,
    grade_board,
    per_type_breakdown,
    read_annotations,
    save_failure_crops,
)
from app.eval.grade_arduino import print_report, summarize  # noqa: E402
from app.eval.matching import DEEPPCB_IOU_THRESHOLD, Detection  # noqa: E402
from app.eval.metrics_io import merge_and_save  # noqa: E402

DEEPPCB_ROOT = ROOT.parent / "data" / "deeppcb" / "PCBData"
EVAL_OUT = ROOT / "eval_out" / "deeppcb"


def _read_pairs(list_file: Path) -> list[tuple[Path, Path]]:
    """test.txt: one '<test_relpath> <template_relpath>' pair per line."""
    pairs = []
    for line in list_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        test_rel, temp_rel = parts[0], parts[1]
        pairs.append((DEEPPCB_ROOT / test_rel, DEEPPCB_ROOT / temp_rel))
    return pairs


def _annotation_path_for(test_path: Path) -> Path:
    # DeepPCB convention: "00041_test.jpg" -> annotation "00041.txt" alongside it.
    stem = test_path.stem
    if stem.endswith("_test"):
        stem = stem[: -len("_test")]
    return test_path.with_name(f"{stem}.txt")


def grade_pairs(pairs: list[tuple[Path, Path]], cfg: dict, *, save_crops: bool = True) -> list[BoardResult]:
    ref_cfg = cfg["reference"]
    compare_cfg = ref_cfg["compare"]
    window_pad = ref_cfg.get("classify", {}).get("window_pad", 12)

    boards: list[BoardResult] = []
    for test_path, temp_path in pairs:
        name = test_path.stem
        gt_path = _annotation_path_for(test_path)
        gt = read_annotations(gt_path)
        gt_detections = [Detection(box=g.box, type_id=g.type_id) for g in gt]

        test_img = cv2.imread(str(test_path), cv2.IMREAD_UNCHANGED)
        ref_img = cv2.imread(str(temp_path), cv2.IMREAD_UNCHANGED)

        t0 = time.perf_counter()
        test_copper = to_copper_map(test_img)
        ref_copper = to_copper_map(ref_img)
        valid = np.ones_like(ref_copper)

        regions = compare_tile(
            ref_copper, test_copper, valid,
            edge_tolerance_px=compare_cfg["edge_tolerance_px"],
            open_kernel=compare_cfg["open_kernel"],
            min_area_px=compare_cfg["min_area_px"],
            offset=(0, 0),
        )
        regions = merge_regions(regions, ref_cfg["merge_iou"])

        box_pad_px = compare_cfg.get("box_pad_px", 0)
        pred_detections = []
        for region in regions:
            # classify() reasons about the tight region; only the reported
            # box (used for grading) is padded, matching pipeline.py.
            result = classify(ref_copper, test_copper, region, pad=window_pad)
            from app.schemas import DEFECT_TYPE_IDS

            reported_box = pad_box(region.box, box_pad_px, image_shape=ref_copper.shape)
            pred_detections.append(Detection(box=reported_box, type_id=DEFECT_TYPE_IDS[result.type]))
        elapsed_ms = (time.perf_counter() - t0) * 1000

        expected_status = "PASS" if len(gt_detections) == 0 else "REJECT"
        status_correct = (len(pred_detections) == 0) == (expected_status == "PASS")

        board = grade_board(
            name, pred_detections, gt_detections,
            status_correct=status_correct, product_matched=True,
            time_ms=elapsed_ms, iou_thr=DEEPPCB_IOU_THRESHOLD,
        )
        boards.append(board)

        if save_crops and (board.geometric.fn_indices or board.geometric.fp_indices):
            image = cv2.imread(str(test_path))
            if image is not None:
                save_failure_crops(image, board, EVAL_OUT)

    return boards


def main() -> int:
    test_list = DEEPPCB_ROOT / "test.txt"
    if not DEEPPCB_ROOT.exists() or not test_list.exists():
        print("DeepPCB not found, skipped")
        merge_and_save("deeppcb", {"available": False, "note": "DeepPCB not found, skipped"})
        return 0

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    pairs = _read_pairs(test_list)
    boards = grade_pairs(pairs, cfg)
    summary = summarize(boards)
    print_report(summary)

    summary["available"] = True
    summary["config_used"] = cfg["reference"]
    merge_and_save("deeppcb", summary)
    print(f"\nWrote metrics to {ROOT / 'metrics' / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
