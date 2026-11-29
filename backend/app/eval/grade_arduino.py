"""Grade app.core.pipeline against the Arduino Uno answer files.

Usage: python -m app.eval.grade_arduino
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from app.core.pipeline import inspect  # noqa: E402
from app.core.products import ProductLibrary  # noqa: E402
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
from app.eval.matching import DEEPPCB_IOU_THRESHOLD, Detection  # noqa: E402
from app.eval.metrics_io import merge_and_save  # noqa: E402

DATA_ROOT = ROOT.parent / "data" / "arduino_uno_pcb"
EVAL_OUT = ROOT / "eval_out" / "arduino"
MEDIA_ROOT = ROOT / "media" / "eval_arduino"
BOARD_IDS = [f"{i:02d}" for i in range(1, 21)]
HELD_OUT_BOARD_IDS = [f"{i:02d}" for i in range(11, 21)]  # never tuned on — see tune.py


def grade(board_ids: list[str], cfg: dict, library: ProductLibrary, *, save_crops: bool = True) -> list[BoardResult]:
    boards: list[BoardResult] = []
    for board_id in board_ids:
        name = f"test_{board_id}"
        image_path = DATA_ROOT / f"{name}.jpg"
        gt_path = DATA_ROOT / f"{name}.txt"

        gt = read_annotations(gt_path)
        gt_detections = [Detection(box=g.box, type_id=g.type_id) for g in gt]

        t0 = time.perf_counter()
        result = inspect(image_path.read_bytes(), library, cfg, media_root=MEDIA_ROOT)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        pred_detections = [Detection(box=tuple(d.box), type_id=d.type_id) for d in result.defects]

        expected_status = "PASS" if len(gt_detections) == 0 else "REJECT"
        status_correct = result.status == expected_status
        product_matched = result.product is not None and result.product.id == "arduino_uno_pcb"

        board = grade_board(
            name, pred_detections, gt_detections,
            status_correct=status_correct, product_matched=product_matched,
            time_ms=elapsed_ms, iou_thr=DEEPPCB_IOU_THRESHOLD,
        )
        boards.append(board)

        if save_crops and (board.geometric.fn_indices or board.geometric.fp_indices):
            image = cv2.imread(str(image_path))
            save_failure_crops(image, board, EVAL_OUT)

    return boards


def summarize(boards: list[BoardResult]) -> dict:
    geometric = PRFAccumulator()
    type_aware = PRFAccumulator()
    for b in boards:
        geometric.add(b.geometric)
        type_aware.add(b.type_aware)

    return {
        "overall": geometric.as_dict(),
        "overall_type_aware": type_aware.as_dict(),
        "per_type": per_type_breakdown(boards),
        "confusion_labels": PCB_TYPES,
        "confusion_matrix": confusion_from_boards(boards).as_list(),
        "board_accuracy": round(sum(b.status_correct for b in boards) / len(boards), 4),
        "product_match_accuracy": round(sum(b.product_matched for b in boards) / len(boards), 4),
        "avg_time_ms": round(sum(b.time_ms for b in boards) / len(boards), 2),
        "num_boards": len(boards),
    }


def held_out_summary(boards: list[BoardResult]) -> dict:
    geometric = PRFAccumulator()
    type_aware = PRFAccumulator()
    for b in boards:
        geometric.add(b.geometric)
        type_aware.add(b.type_aware)

    return {
        "board_ids": [b.name.removeprefix("test_") for b in boards],
        "overall": geometric.as_dict(),
        "overall_type_aware": type_aware.as_dict(),
        "per_type": per_type_breakdown(boards),
        "board_accuracy": round(sum(b.status_correct for b in boards) / len(boards), 4),
    }


def print_held_out_report(summary: dict) -> None:
    o, ta = summary["overall"], summary["overall_type_aware"]
    print(f"=== Arduino Uno — held-out boards {summary['board_ids']} ===")
    print("Overall (type-agnostic):")
    print(f"  TP={o['tp']} FP={o['fp']} FN={o['fn']}  P={o['precision']:.3f} R={o['recall']:.3f} F1={o['f1']:.3f}")
    print("Overall (type-aware):")
    print(f"  TP={ta['tp']} FP={ta['fp']} FN={ta['fn']}  P={ta['precision']:.3f} R={ta['recall']:.3f} F1={ta['f1']:.3f}")

    print("\nPer-type (type-aware):")
    header = f"{'type':<16} {'tp':>4} {'fp':>4} {'fn':>4} {'P':>6} {'R':>6} {'F1':>6}"
    print(header)
    print("-" * len(header))
    for t, m in summary["per_type"].items():
        print(f"{t:<16} {m['tp']:>4} {m['fp']:>4} {m['fn']:>4} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f}")

    print(f"\nBoard-level accuracy (PASS/REJECT): {summary['board_accuracy'] * 100:.1f}%  ({len(summary['board_ids'])} boards)")


def print_report(summary: dict) -> None:
    o, ta = summary["overall"], summary["overall_type_aware"]
    print("=== Arduino Uno — overall (type-agnostic) ===")
    print(f"  TP={o['tp']} FP={o['fp']} FN={o['fn']}  P={o['precision']:.3f} R={o['recall']:.3f} F1={o['f1']:.3f}")
    print("=== Arduino Uno — overall (type-aware) ===")
    print(f"  TP={ta['tp']} FP={ta['fp']} FN={ta['fn']}  P={ta['precision']:.3f} R={ta['recall']:.3f} F1={ta['f1']:.3f}")

    print("\n=== Per-type (type-aware) ===")
    header = f"{'type':<16} {'tp':>4} {'fp':>4} {'fn':>4} {'P':>6} {'R':>6} {'F1':>6}"
    print(header)
    print("-" * len(header))
    for t, m in summary["per_type"].items():
        print(f"{t:<16} {m['tp']:>4} {m['fp']:>4} {m['fn']:>4} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f}")

    print("\n=== Confusion matrix (rows=true, cols=predicted) ===")
    labels = summary["confusion_labels"]
    print(" " * 16 + " ".join(f"{l[:8]:>9}" for l in labels))
    for row_label, row in zip(labels, summary["confusion_matrix"]):
        print(f"{row_label:<16} " + " ".join(f"{v:>9}" for v in row))

    print(f"\nBoard-level accuracy (PASS/REJECT):  {summary['board_accuracy'] * 100:.1f}%  ({summary['num_boards']} boards)")
    print(f"Product-match accuracy:              {summary['product_match_accuracy'] * 100:.1f}%")
    print(f"Average time per board:              {summary['avg_time_ms']:.1f} ms")


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    library = ProductLibrary(ROOT / "products", cfg)

    if "--held-out" in sys.argv:
        boards = grade(HELD_OUT_BOARD_IDS, cfg, library, save_crops=False)
        summary = held_out_summary(boards)
        print_held_out_report(summary)
        merge_and_save("arduino_uno", {"held_out": summary})
        print(f"\nWrote held-out metrics to {ROOT / 'metrics' / 'metrics.json'}")
        return 0

    boards = grade(BOARD_IDS, cfg, library)
    summary = summarize(boards)
    print_report(summary)

    summary["config_used"] = cfg["reference"]
    merge_and_save("arduino_uno", summary)
    print(f"\nWrote metrics to {ROOT / 'metrics' / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
