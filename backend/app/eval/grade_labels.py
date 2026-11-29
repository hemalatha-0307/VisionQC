"""Grade app.core.pipeline against the label answer files, for both
products (herbal_tea, organic_honey). Mirrors grade_arduino.py's structure
but pools results across products for the overall numbers and also reports
a per-product breakdown.

Usage: python -m app.eval.grade_labels [--held-out | --unseen]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from app.core.pipeline import inspect  # noqa: E402
from app.core.products import ProductLibrary  # noqa: E402
from app.eval.common import ConfusionMatrix, PRFAccumulator, BoardResult, grade_board  # noqa: E402
from app.eval.matching import DEEPPCB_IOU_THRESHOLD, Detection  # noqa: E402
from app.eval.metrics_io import merge_and_save  # noqa: E402
from app.schemas import DEFECT_TYPE_IDS  # noqa: E402

DATA_ROOT = ROOT.parent / "data" / "labels"
MEDIA_ROOT = ROOT / "media" / "eval_labels"

PRODUCTS = {"herbal_tea": "herbal_tea_label", "organic_honey": "organic_honey_label"}

LABEL_TYPES = ["missing_text", "scratch", "torn_corner", "faded_print", "smudge", "stain"]
LABEL_TYPE_ID = {t: DEFECT_TYPE_IDS[t] for t in LABEL_TYPES}
LABEL_ID_TYPE = {v: k for k, v in LABEL_TYPE_ID.items()}

TUNE_IDS = [f"{i:02d}" for i in range(1, 11)]
HELD_OUT_IDS = [f"{i:02d}" for i in range(11, 21)]
UNSEEN_IDS = [f"{i:02d}" for i in range(1, 21)]


def read_label_annotations(path: Path) -> list[Detection]:
    """Parse 'x1 y1 x2 y2 defect_type' per line; empty/missing file = good label."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    detections = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        x1, y1, x2, y2, type_name = parts[0], parts[1], parts[2], parts[3], parts[4]
        detections.append(
            Detection(box=(float(x1), float(y1), float(x2), float(y2)), type_id=LABEL_TYPE_ID[type_name])
        )
    return detections


def grade_product(
    product_dir: str, product_id: str, image_ids: list[str], cfg: dict, library: ProductLibrary, *, unseen: bool = False
) -> list[BoardResult]:
    boards: list[BoardResult] = []
    subdir = DATA_ROOT / product_dir / ("unseen" if unseen else ".")
    for image_id in image_ids:
        name = f"test_{image_id}"
        image_path = subdir / f"{name}.jpg"
        gt_path = subdir / f"{name}.txt"

        gt_detections = read_label_annotations(gt_path)

        t0 = time.perf_counter()
        result = inspect(image_path.read_bytes(), library, cfg, media_root=MEDIA_ROOT, product_id=product_id)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        pred_detections = [Detection(box=tuple(d.box), type_id=DEFECT_TYPE_IDS[d.type]) for d in result.defects]

        expected_status = "PASS" if len(gt_detections) == 0 else "REJECT"
        status_correct = result.status == expected_status
        product_matched = result.product is not None and result.product.id == product_id

        board = grade_board(
            f"{product_dir}/{name}", pred_detections, gt_detections,
            status_correct=status_correct, product_matched=product_matched,
            time_ms=elapsed_ms, iou_thr=DEEPPCB_IOU_THRESHOLD,
        )
        boards.append(board)
    return boards


def per_type_breakdown_labels(boards: list[BoardResult]) -> dict[str, dict]:
    acc: dict[int, PRFAccumulator] = {t: PRFAccumulator() for t in LABEL_ID_TYPE}
    for board in boards:
        outcome = board.type_aware
        for pi, gi in outcome.matches:
            acc[board.gt[gi].type_id].tp += 1
        for pi in outcome.fp_indices:
            tid = board.pred[pi].type_id
            if tid in acc:
                acc[tid].fp += 1
        for gi in outcome.fn_indices:
            acc[board.gt[gi].type_id].fn += 1
    return {LABEL_ID_TYPE[t]: a.as_dict() for t, a in acc.items()}


def confusion_from_boards_labels(boards: list[BoardResult]) -> list[list[int]]:
    n = len(LABEL_TYPES)
    matrix = [[0] * n for _ in range(n)]
    idx = {t: i for i, t in enumerate(LABEL_TYPES)}
    for board in boards:
        for pi, gi in board.geometric.matches:
            true_t = LABEL_ID_TYPE[board.gt[gi].type_id]
            pred_t = LABEL_ID_TYPE.get(board.pred[pi].type_id)
            if pred_t is None:
                continue
            matrix[idx[true_t]][idx[pred_t]] += 1
    return matrix


def summarize(boards: list[BoardResult]) -> dict:
    geometric = PRFAccumulator()
    type_aware = PRFAccumulator()
    for b in boards:
        geometric.add(b.geometric)
        type_aware.add(b.type_aware)
    return {
        "overall": geometric.as_dict(),
        "overall_type_aware": type_aware.as_dict(),
        "per_type": per_type_breakdown_labels(boards),
        "confusion_labels": LABEL_TYPES,
        "confusion_matrix": confusion_from_boards_labels(boards),
        "board_accuracy": round(sum(b.status_correct for b in boards) / len(boards), 4),
        "product_match_accuracy": round(sum(b.product_matched for b in boards) / len(boards), 4),
        "avg_time_ms": round(sum(b.time_ms for b in boards) / len(boards), 2),
        "num_boards": len(boards),
    }


def print_report(title: str, summary: dict) -> None:
    o, ta = summary["overall"], summary["overall_type_aware"]
    print(f"=== {title} ===")
    print(f"Type-agnostic: TP={o['tp']} FP={o['fp']} FN={o['fn']}  P={o['precision']:.3f} R={o['recall']:.3f} F1={o['f1']:.3f}")
    print(f"Type-aware:    TP={ta['tp']} FP={ta['fp']} FN={ta['fn']}  P={ta['precision']:.3f} R={ta['recall']:.3f} F1={ta['f1']:.3f}")
    print("Per-type (type-aware):")
    header = f"  {'type':<14} {'tp':>4} {'fp':>4} {'fn':>4} {'P':>6} {'R':>6} {'F1':>6}"
    print(header)
    for t, m in summary["per_type"].items():
        print(f"  {t:<14} {m['tp']:>4} {m['fp']:>4} {m['fn']:>4} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f}")
    print(f"Label accuracy (PASS/REJECT): {summary['board_accuracy'] * 100:.1f}%  ({summary['num_boards']} labels)")
    print(f"Avg time per label: {summary['avg_time_ms']:.1f} ms")
    print()


def run(image_ids: list[str], cfg: dict, library: ProductLibrary, *, unseen: bool) -> dict:
    per_product: dict[str, dict] = {}
    all_boards: list[BoardResult] = []
    for product_dir, product_id in PRODUCTS.items():
        boards = grade_product(product_dir, product_id, image_ids, cfg, library, unseen=unseen)
        per_product[product_dir] = summarize(boards)
        all_boards.extend(boards)
    overall = summarize(all_boards)
    overall["per_product"] = per_product
    return overall


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    library = ProductLibrary(ROOT / "products", cfg)

    if "--unseen" in sys.argv:
        summary = run(UNSEEN_IDS, cfg, library, unseen=True)
        for product_dir, s in summary["per_product"].items():
            print_report(f"Labels FINAL (unseen) — {product_dir}", s)
        print_report("Labels FINAL (unseen) — combined", summary)
        merge_and_save("labels", {"unseen": summary})
        print(f"Wrote unseen metrics to {ROOT / 'metrics' / 'metrics.json'}")
        return 0

    if "--held-out" in sys.argv:
        summary = run(HELD_OUT_IDS, cfg, library, unseen=False)
        for product_dir, s in summary["per_product"].items():
            print_report(f"Labels held-out (11-20) — {product_dir}", s)
        print_report("Labels held-out (11-20) — combined", summary)
        merge_and_save("labels", {"held_out": summary})
        print(f"Wrote held-out metrics to {ROOT / 'metrics' / 'metrics.json'}")
        return 0

    summary = run(TUNE_IDS, cfg, library, unseen=False)
    for product_dir, s in summary["per_product"].items():
        print_report(f"Labels tune set (1-10) — {product_dir}", s)
    print_report("Labels tune set (1-10) — combined", summary)
    merge_and_save("labels", summary)
    print(f"Wrote metrics to {ROOT / 'metrics' / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
