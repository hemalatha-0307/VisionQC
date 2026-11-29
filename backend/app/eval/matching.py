"""Greedy IoU matching between predicted and ground-truth boxes, the standard
detection-grading primitive (TP/FP/FN at a fixed IoU threshold).
"""
from __future__ import annotations

from dataclasses import dataclass

Box = tuple[float, float, float, float]

DEEPPCB_IOU_THRESHOLD = 0.33  # DeepPCB's official matching rule


@dataclass(frozen=True)
class Detection:
    box: Box
    type_id: int


@dataclass(frozen=True)
class MatchOutcome:
    tp: int
    fp: int
    fn: int
    matches: list[tuple[int, int]]  # (pred_index, gt_index), geometrically & (optionally) type matched
    fp_indices: list[int]  # unmatched prediction indices
    fn_indices: list[int]  # unmatched ground-truth indices

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else (1.0 if self.fn == 0 else 0.0)

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else (1.0 if self.fp == 0 else 0.0)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def match_detections(
    pred: list[Detection],
    gt: list[Detection],
    iou_thr: float = DEEPPCB_IOU_THRESHOLD,
    *,
    type_aware: bool = False,
) -> MatchOutcome:
    """Greedy best-IoU-first matching.

    type_aware=False: purely geometric (did we find a defect there at all).
    type_aware=True:  a pair may only match if pred.type_id == gt.type_id too.
    """
    candidates: list[tuple[float, int, int]] = []
    for pi, p in enumerate(pred):
        for gi, g in enumerate(gt):
            if type_aware and p.type_id != g.type_id:
                continue
            score = iou(p.box, g.box)
            if score >= iou_thr:
                candidates.append((score, pi, gi))
    candidates.sort(key=lambda c: -c[0])

    matched_pred: set[int] = set()
    matched_gt: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _score, pi, gi in candidates:
        if pi in matched_pred or gi in matched_gt:
            continue
        matched_pred.add(pi)
        matched_gt.add(gi)
        matches.append((pi, gi))

    fp_indices = [i for i in range(len(pred)) if i not in matched_pred]
    fn_indices = [i for i in range(len(gt)) if i not in matched_gt]
    return MatchOutcome(
        tp=len(matches), fp=len(fp_indices), fn=len(fn_indices),
        matches=matches, fp_indices=fp_indices, fn_indices=fn_indices,
    )
