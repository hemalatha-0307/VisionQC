"""Merge duplicate regions found in overlapping tiles."""
from __future__ import annotations

from app.core.compare import Region

Box = tuple[int, int, int, int]

# Regions that should merge are always spatially close (touching or
# overlapping); bucketing by this grid size keeps merge_regions near-linear
# instead of comparing every pair, which blows up badly for parameter
# combinations that produce hundreds of tiny noise regions.
_BUCKET_SIZE = 64


def _iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def _touching(a: Box, b: Box) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)


def _combine(group: list[Region]) -> Region:
    x1 = min(g.box[0] for g in group)
    y1 = min(g.box[1] for g in group)
    x2 = max(g.box[2] for g in group)
    y2 = max(g.box[3] for g in group)
    area = sum(g.area_px for g in group)
    return Region(box=(x1, y1, x2, y2), area_px=area, copper=group[0].copper)


def merge_regions(regions: list[Region], iou_threshold: float) -> list[Region]:
    """Merge regions of the same copper sign that overlap (IoU > threshold)
    or touch, which happens when one defect is split across tile seams.

    Uses union-find over spatially-bucketed candidate pairs rather than an
    all-pairs scan, so a pathological number of tiny noise regions (e.g. from
    a very permissive min_area_px) stays fast instead of going quadratic.
    """
    n = len(regions)
    if n == 0:
        return []

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, r in enumerate(regions):
        x1, y1, _, _ = r.box
        buckets.setdefault((x1 // _BUCKET_SIZE, y1 // _BUCKET_SIZE), []).append(idx)

    for idx, r in enumerate(regions):
        x1, y1, x2, y2 = r.box
        bx1, by1 = x1 // _BUCKET_SIZE, y1 // _BUCKET_SIZE
        bx2, by2 = x2 // _BUCKET_SIZE, y2 // _BUCKET_SIZE
        seen: set[int] = set()
        for gx in range(bx1 - 1, bx2 + 2):
            for gy in range(by1 - 1, by2 + 2):
                for j in buckets.get((gx, gy), ()):
                    if j <= idx or j in seen:
                        continue
                    seen.add(j)
                    other = regions[j]
                    if other.copper != r.copper:
                        continue
                    if _iou(r.box, other.box) > iou_threshold or _touching(r.box, other.box):
                        union(idx, j)

    groups: dict[int, list[Region]] = {}
    for idx, r in enumerate(regions):
        groups.setdefault(find(idx), []).append(r)
    return [_combine(group) for group in groups.values()]
