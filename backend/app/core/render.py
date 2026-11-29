"""Result image generation: annotated overlays, copper/diff visualisations,
per-defect crops.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Same palette as frontend/src/constants/colors.ts DEFECT_COLORS.
DEFECT_COLORS_HEX: dict[str, str] = {
    "open": "#DC2626",
    "short": "#9333EA",
    "mousebite": "#EA580C",
    "spur": "#0891B2",
    "spurious_copper": "#2563EB",
    "pin_hole": "#DB2777",
    "missing_text": "#7C3AED",
    "scratch": "#CA8A04",
    "torn_corner": "#991B1B",
    "faded_print": "#0D9488",
    "smudge": "#475569",
    "stain": "#9D174D",
    "anomaly": "#E11D48",
    "broken_large": "#B91C1C",
    "broken_small": "#F97316",
    "contamination": "#65A30D",
    "bent": "#7C2D12",
    "flip": "#0369A1",
    "color": "#C026D3",
}

_CROP_SIZE = 160


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def copper_visual(copper: np.ndarray) -> np.ndarray:
    """White board, warm copper tone where mask == 1."""
    vis = np.full((*copper.shape, 3), 255, dtype=np.uint8)
    vis[copper.astype(bool)] = (46, 99, 180)  # BGR copper/orange
    return vis


def _grey_background(copper: np.ndarray) -> np.ndarray:
    vis = np.full((*copper.shape, 3), 235, dtype=np.uint8)
    vis[copper.astype(bool)] = (175, 175, 175)
    return vis


def render_annotated(original: np.ndarray, defects: list[dict[str, Any]]) -> np.ndarray:
    out = original.copy()
    for d in defects:
        x1, y1, x2, y2 = d["box"]
        color = _hex_to_bgr(DEFECT_COLORS_HEX[d["type"]])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = str(d["id"])
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(th + 6, y1)
        cv2.rectangle(out, (x1, label_y - th - 6), (x1 + tw + 6, label_y), color, -1)
        cv2.putText(out, label, (x1 + 3, label_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def render_analysis(ref_copper: np.ndarray, aligned_test_copper: np.ndarray) -> np.ndarray:
    base = _grey_background(ref_copper)
    missing = ref_copper.astype(bool) & ~aligned_test_copper.astype(bool)
    extra = aligned_test_copper.astype(bool) & ~ref_copper.astype(bool)
    base[missing] = (0, 0, 220)  # red (BGR), copper lost
    base[extra] = (220, 0, 0)  # blue (BGR), copper gained
    return base


def render_label_analysis(ref_bgr: np.ndarray, missing_mask: np.ndarray, extra_mask: np.ndarray) -> np.ndarray:
    """Dimmed grayscale reference with missing-ink areas in red, extra-ink
    areas in blue — the label equivalent of render_analysis."""
    gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
    base = (base * 0.4 + 255 * 0.6).astype(np.uint8)
    base[missing_mask.astype(bool)] = (0, 0, 220)
    base[extra_mask.astype(bool)] = (220, 0, 0)
    return base


def render_object_analysis(original_bgr: np.ndarray, heatmap: np.ndarray, *, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """Anomaly heatmap overlaid on the original photo — the object-line
    equivalent of render_analysis/render_label_analysis."""
    norm = heatmap - heatmap.min()
    max_val = norm.max()
    if max_val > 1e-6:
        norm = norm / max_val
    heat_u8 = (norm * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heat_u8, colormap)
    return cv2.addWeighted(original_bgr, 0.5, colored, 0.5, 0)


def crop_square(img: np.ndarray, box: tuple[int, int, int, int], size: int = _CROP_SIZE) -> np.ndarray:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    half = size // 2
    h, w = img.shape[:2]

    left, top = cx - half, cy - half
    right, bottom = left + size, top + size
    pad_left, pad_top = max(0, -left), max(0, -top)
    pad_right, pad_bottom = max(0, right - w), max(0, bottom - h)
    left_c, top_c = max(0, left), max(0, top)
    right_c, bottom_c = min(w, right), min(h, bottom)

    patch = img[top_c:bottom_c, left_c:right_c]
    if patch.ndim == 2:
        patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    patch = cv2.copyMakeBorder(
        patch, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)


def save_minimal(
    media_root: Path,
    inspection_id: str,
    original: np.ndarray | None,
    test_copper: np.ndarray | None = None,
) -> dict[str, Any]:
    """For ERROR results: save whatever is available, leave the rest blank."""
    out_dir = media_root / inspection_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if original is None:
        return {"original": "", "annotated": "", "copper_map": "", "aligned": "", "analysis": "", "crops": {}}

    cv2.imwrite(str(out_dir / "original.jpg"), original)
    original_url = f"/media/{inspection_id}/original.jpg"

    copper_url = original_url
    if test_copper is not None:
        cv2.imwrite(str(out_dir / "copper_map.png"), copper_visual(test_copper))
        copper_url = f"/media/{inspection_id}/copper_map.png"

    return {
        "original": original_url,
        "annotated": original_url,
        "copper_map": copper_url,
        "aligned": original_url,
        "analysis": original_url,
        "crops": {},
    }


def render_results_generic(
    *,
    inspection_id: str,
    media_root: Path,
    original: np.ndarray,
    aligned_colour: np.ndarray,
    copper_map_image: np.ndarray,
    analysis_image: np.ndarray,
    ref_vis_for_crops: np.ndarray,
    defects: list[dict[str, Any]],
) -> dict[str, Any]:
    """Render and save every result image for one inspection, given the
    (already line-specific) copper-map/analysis visualisations. `defects`
    items must already carry both `box` (original-image coords) and
    `box_ref` (reference-image coords). Returns a dict matching the Images
    schema."""
    out_dir = media_root / inspection_id
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out_dir / "original.jpg"), original)
    cv2.imwrite(str(out_dir / "annotated.jpg"), render_annotated(original, defects))
    cv2.imwrite(str(out_dir / "copper_map.png"), copper_map_image)
    cv2.imwrite(str(out_dir / "aligned.jpg"), aligned_colour)
    cv2.imwrite(str(out_dir / "analysis.png"), analysis_image)

    crops: dict[int, dict[str, str]] = {}
    for d in defects:
        defect_id = d["id"]
        ref_crop = crop_square(ref_vis_for_crops, d["box_ref"])
        test_crop = crop_square(aligned_colour, d["box_ref"])
        cv2.imwrite(str(crops_dir / f"{defect_id}_ref.png"), ref_crop)
        cv2.imwrite(str(crops_dir / f"{defect_id}_test.png"), test_crop)
        crops[defect_id] = {
            "reference": f"/media/{inspection_id}/crops/{defect_id}_ref.png",
            "test": f"/media/{inspection_id}/crops/{defect_id}_test.png",
        }

    return {
        "original": f"/media/{inspection_id}/original.jpg",
        "annotated": f"/media/{inspection_id}/annotated.jpg",
        "copper_map": f"/media/{inspection_id}/copper_map.png",
        "aligned": f"/media/{inspection_id}/aligned.jpg",
        "analysis": f"/media/{inspection_id}/analysis.png",
        "crops": crops,
    }


def render_results(
    *,
    inspection_id: str,
    media_root: Path,
    original: np.ndarray,
    aligned_colour: np.ndarray,
    ref_copper: np.ndarray,
    aligned_test_copper: np.ndarray,
    defects: list[dict[str, Any]],
) -> dict[str, Any]:
    """PCB convenience wrapper around render_results_generic."""
    ref_vis = copper_visual(ref_copper)
    return render_results_generic(
        inspection_id=inspection_id,
        media_root=media_root,
        original=original,
        aligned_colour=aligned_colour,
        copper_map_image=ref_vis,
        analysis_image=render_analysis(ref_copper, aligned_test_copper),
        ref_vis_for_crops=ref_vis,
        defects=defects,
    )
