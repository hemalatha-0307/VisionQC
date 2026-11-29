"""Tile grid generation for large-image comparison."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tile:
    x: int
    y: int
    w: int
    h: int


def _axis_starts(total: int, size: int, overlap: int) -> list[int]:
    if total <= size:
        return [0]
    step = max(1, size - overlap)
    starts = list(range(0, total - size + 1, step))
    if starts[-1] != total - size:
        starts.append(total - size)
    return starts


def make_tiles(h: int, w: int, size: int, overlap: int) -> list[Tile]:
    """Tile an h x w image into size x size tiles with the given overlap.
    The last row/column snaps to the image edge instead of overshooting."""
    xs = _axis_starts(w, size, overlap)
    ys = _axis_starts(h, size, overlap)
    return [Tile(x=x, y=y, w=min(size, w - x), h=min(size, h - y)) for y in ys for x in xs]
