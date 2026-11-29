"""Shared helpers for the eval scripts: annotation parsing, metric
aggregation, and crop saving for failure review. Nothing here is imported by
the inspection app itself — grading code must stay out of the request path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from app.core.render import crop_square
from app.eval.matching import Box, Detection, MatchOutcome, match_detections

PCB_TYPES: list[str] = ["open", "short", "mousebite", "spur", "spurious_copper", "pin_hole"]
PCB_TYPE_ID: dict[str, int] = {t: i + 1 for i, t in enumerate(PCB_TYPES)}
PCB_ID_TYPE: dict[int, str] = {i: t for t, i in PCB_TYPE_ID.items()}


@dataclass
class PRFAccumulator:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, outcome: MatchOutcome) -> None:
        self.tp += outcome.tp
        self.fp += outcome.fp
        self.fn += outcome.fn

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d > 0 else (1.0 if self.fn == 0 else 0.0)

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d > 0 else (1.0 if self.fp == 0 else 0.0)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def as_dict(self) -> dict:
        return {
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


def read_annotations(path: Path) -> list[Detection]:
    """Parse a DeepPCB-style answer file: 'x1 y1 x2 y2 type_id' per line,
    whitespace- or comma-separated. An empty/missing file means a good board
    (no defects)."""
    if not path.exists():
        return []
    detections = []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        x1, y1, x2, y2, type_id = (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), int(parts[4]))
        detections.append(Detection(box=(x1, y1, x2, y2), type_id=type_id))
    return detections


class ConfusionMatrix:
    """true (gt) rows x predicted columns, over PCB_TYPES order."""

    def __init__(self) -> None:
        n = len(PCB_TYPES)
        self.matrix = [[0 for _ in range(n)] for _ in range(n)]

    def add(self, true_type_id: int, pred_type_id: int) -> None:
        self.matrix[true_type_id - 1][pred_type_id - 1] += 1

    def as_list(self) -> list[list[int]]:
        return self.matrix


@dataclass
class BoardResult:
    name: str
    pred: list[Detection]
    gt: list[Detection]
    geometric: MatchOutcome
    type_aware: MatchOutcome
    status_correct: bool
    product_matched: bool
    time_ms: float


def grade_board(name: str, pred: list[Detection], gt: list[Detection], *, status_correct: bool, product_matched: bool, time_ms: float, iou_thr: float) -> BoardResult:
    geometric = match_detections(pred, gt, iou_thr, type_aware=False)
    type_aware = match_detections(pred, gt, iou_thr, type_aware=True)
    return BoardResult(
        name=name, pred=pred, gt=gt, geometric=geometric, type_aware=type_aware,
        status_correct=status_correct, product_matched=product_matched, time_ms=time_ms,
    )


def save_failure_crops(
    image: np.ndarray,
    board: BoardResult,
    out_dir: Path,
    *,
    id_to_name: dict[int, str] = PCB_ID_TYPE,
) -> None:
    """Save a crop for every geometrically-missed defect and every
    geometric false alarm, named with its type and the source file."""
    misses_dir = out_dir / "misses"
    fa_dir = out_dir / "false_alarms"
    misses_dir.mkdir(parents=True, exist_ok=True)
    fa_dir.mkdir(parents=True, exist_ok=True)

    for gi in board.geometric.fn_indices:
        g = board.gt[gi]
        type_name = id_to_name.get(g.type_id, f"type{g.type_id}")
        crop = crop_square(image, _as_int_box(g.box))
        cv2.imwrite(str(misses_dir / f"{board.name}_{type_name}_{gi}.png"), crop)

    for pi in board.geometric.fp_indices:
        p = board.pred[pi]
        type_name = id_to_name.get(p.type_id, f"type{p.type_id}")
        crop = crop_square(image, _as_int_box(p.box))
        cv2.imwrite(str(fa_dir / f"{board.name}_{type_name}_{pi}.png"), crop)


def _as_int_box(box: Box) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return int(x1), int(y1), int(x2), int(y2)


def per_type_breakdown(boards: list[BoardResult]) -> dict[str, dict]:
    """Per-type precision/recall/F1 computed from the aggregated type-aware
    matches: TP_t counted from matches whose gt type is t, FP_t from
    unmatched predictions of type t, FN_t from unmatched gts of type t."""
    acc: dict[int, PRFAccumulator] = {t: PRFAccumulator() for t in PCB_ID_TYPE}
    for board in boards:
        outcome = board.type_aware
        for pi, gi in outcome.matches:
            acc[board.gt[gi].type_id].tp += 1
        for pi in outcome.fp_indices:
            acc[board.pred[pi].type_id].fp += 1
        for gi in outcome.fn_indices:
            acc[board.gt[gi].type_id].fn += 1
    return {PCB_ID_TYPE[t]: a.as_dict() for t, a in acc.items()}


def confusion_from_boards(boards: list[BoardResult]) -> ConfusionMatrix:
    cm = ConfusionMatrix()
    for board in boards:
        for pi, gi in board.geometric.matches:
            cm.add(board.gt[gi].type_id, board.pred[pi].type_id)
    return cm
