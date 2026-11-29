"""End-to-end inspection pipeline dispatcher: picks the PCB or label
pipeline per the matched product's line, both reference-mode."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from app.core.align import map_box_to_original, refine_tile, warp_to_reference
from app.core.anomaly.pipeline import run_object_pipeline
from app.core.classify import classify
from app.core.compare import Region, compare_tile
from app.core.copper_map import to_copper_map
from app.core.io import ImageLoadError, load_image
from app.core.label.pipeline import run_label_pipeline
from app.core.merge import merge_regions
from app.core.products import MatchResult, ProductEntry, ProductLibrary
from app.core.render import render_label_analysis, render_object_analysis, render_results, render_results_generic
from app.core.tiling import make_tiles
from app.schemas import (
    DEFECT_SEVERITY,
    DEFECT_TYPE_IDS,
    AnomalyInfo,
    Defect,
    ImageSize,
    Images,
    InspectionResult,
    ProductInfo,
    Summary,
    TimingsMs,
)

_IDENTITY_2X3 = np.eye(2, 3, dtype=np.float32)


def identify_product(
    original_bgr: np.ndarray, test_copper: np.ndarray, library: ProductLibrary
) -> tuple[MatchResult | None, ProductEntry | None]:
    """Auto-detect which active product an uploaded image matches, across
    every active line (pcb + label via SIFT, object via embedding
    similarity). This is the exact matching `inspect()` itself runs when
    called with no product_id, factored out so a lightweight /identify
    endpoint can show the UI the real match before committing to a full
    inspection — never a guess."""
    match = library.match_auto(original_bgr, test_copper)
    entry = library.get(match.product_id) if match else None
    return match, entry


def pad_box(
    box: tuple[int, int, int, int], pad: int, image_shape: tuple[int, int] | None = None
) -> tuple[int, int, int, int]:
    """Grow a tight pixel-diff box for reporting: a bare-pixel bounding box
    is usually tighter than what a defect is considered to occupy. Clipped
    to `image_shape` = (height, width) if given."""
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = x2 + pad, y2 + pad
    if image_shape is not None:
        h, w = image_shape
        x2, y2 = min(w, x2), min(h, y2)
    return x1, y1, x2, y2


def inspect(
    image_bytes: bytes,
    library: ProductLibrary,
    cfg: dict,
    *,
    media_root: Path,
    product_id: str | None = None,
    lot_id: str | None = None,
) -> InspectionResult:
    """Run the full reference-mode pipeline (PCB or label) on one uploaded
    image, picking the implementation from the matched product's line."""
    inspection_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc)
    t_start = time.perf_counter()

    # --- load -------------------------------------------------------------
    t0 = time.perf_counter()
    try:
        original = load_image(image_bytes)
    except ImageLoadError as exc:
        return _error_result(inspection_id, created_at, lot_id, str(exc), media_root, t_start=t_start)
    preprocess_ms = (time.perf_counter() - t0) * 1000
    h0, w0 = original.shape[:2]

    # --- copper map (also used as the pcb-line match signal) ----------------
    t0 = time.perf_counter()
    test_copper = to_copper_map(original)
    preprocess_ms += (time.perf_counter() - t0) * 1000

    # --- match (or use the given product) ----------------------------------
    t0 = time.perf_counter()
    entry: ProductEntry | None
    match: MatchResult | None
    if product_id is not None:
        entry = library.get(product_id)
        if entry is None:
            return _error_result(
                inspection_id, created_at, lot_id, f"Unknown product '{product_id}'.", media_root,
                image_size=(w0, h0), original=original, test_copper=test_copper,
                t_start=t_start, preprocess_ms=preprocess_ms,
            )
        if entry.line not in ("pcb", "label", "object") or not entry.active:
            return _error_result(
                inspection_id, created_at, lot_id,
                "This product line isn't connected yet", media_root,
                image_size=(w0, h0), original=original, test_copper=test_copper,
                t_start=t_start, preprocess_ms=preprocess_ms,
            )
        if entry.line == "pcb":
            match = library.match_against(entry, test_copper.astype(np.uint8) * 255)
        elif entry.line == "label":
            test_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            match = library.match_against(entry, test_gray)
        else:
            match = library.match_object_against(entry, original)
    else:
        match, entry = identify_product(original, test_copper, library)
    match_ms = (time.perf_counter() - t0) * 1000

    if match is None or entry is None:
        return _error_result(
            inspection_id, created_at, lot_id, "No matching product found", media_root,
            image_size=(w0, h0), original=original, test_copper=test_copper,
            t_start=t_start, preprocess_ms=preprocess_ms, match_ms=match_ms,
        )

    common = _CommonArgs(
        inspection_id=inspection_id, created_at=created_at, lot_id=lot_id, media_root=media_root,
        original=original, w0=w0, h0=h0, preprocess_ms=preprocess_ms, match_ms=match_ms, t_start=t_start,
    )
    if entry.line == "pcb":
        return _inspect_pcb(common, test_copper, entry, match, cfg)
    if entry.line == "label":
        return _inspect_label(common, entry, match, cfg)
    return _inspect_object(common, entry, match, cfg, library)


class _CommonArgs:
    def __init__(
        self, *, inspection_id, created_at, lot_id, media_root, original, w0, h0, preprocess_ms, match_ms, t_start
    ) -> None:
        self.inspection_id = inspection_id
        self.created_at = created_at
        self.lot_id = lot_id
        self.media_root = media_root
        self.original = original
        self.w0 = w0
        self.h0 = h0
        self.preprocess_ms = preprocess_ms
        self.match_ms = match_ms
        self.t_start = t_start


def _inspect_pcb(c: _CommonArgs, test_copper: np.ndarray, entry: ProductEntry, match: MatchResult, cfg: dict) -> InspectionResult:
    ref_cfg = cfg["reference"]

    # --- align ---------------------------------------------------------------
    t0 = time.perf_counter()
    assert entry.reference_copper is not None
    ref_shape = entry.reference_copper.shape
    aligned_copper, aligned_colour, valid_mask = warp_to_reference(
        c.original, test_copper, match.homography, ref_shape
    )
    align_ms = (time.perf_counter() - t0) * 1000

    # --- tile: ECC refine + compare -------------------------------------------
    t0 = time.perf_counter()
    compare_cfg = ref_cfg["compare"]
    min_area_px = entry.thresholds.get("min_area_px", compare_cfg["min_area_px"])
    tiles = make_tiles(ref_shape[0], ref_shape[1], ref_cfg["tile_size"], ref_cfg["tile_overlap"])

    regions: list[Region] = []
    for tile in tiles:
        ref_tile = entry.reference_copper[tile.y : tile.y + tile.h, tile.x : tile.x + tile.w]
        test_tile = aligned_copper[tile.y : tile.y + tile.h, tile.x : tile.x + tile.w]
        valid_tile = valid_mask[tile.y : tile.y + tile.h, tile.x : tile.x + tile.w]

        warp2x3 = refine_tile(ref_tile, test_tile)
        if not np.allclose(warp2x3, _IDENTITY_2X3):
            test_tile = cv2.warpAffine(
                test_tile.astype(np.uint8), warp2x3, (tile.w, tile.h), flags=cv2.INTER_NEAREST
            )

        regions.extend(
            compare_tile(
                ref_tile,
                test_tile,
                valid_tile,
                edge_tolerance_px=compare_cfg["edge_tolerance_px"],
                open_kernel=compare_cfg["open_kernel"],
                min_area_px=min_area_px,
                offset=(tile.x, tile.y),
            )
        )
    compare_ms = (time.perf_counter() - t0) * 1000

    # --- merge -----------------------------------------------------------------
    regions = merge_regions(regions, ref_cfg["merge_iou"])

    # --- classify ----------------------------------------------------------------
    t0 = time.perf_counter()
    px_per_mm = entry.px_per_mm or 1.0
    window_pad = ref_cfg.get("classify", {}).get("window_pad", 12)
    box_pad_px = compare_cfg.get("box_pad_px", 0)
    homography_inv = np.linalg.inv(match.homography)
    defects: list[dict] = []
    for i, region in enumerate(regions, start=1):
        # classify() reasons about the tight pixel-diff box; only the box
        # reported back out is padded (see pad_box's docstring).
        result = classify(entry.reference_copper, aligned_copper, region, pad=window_pad)
        x1, y1, x2, y2 = region.box
        box_ref_reported = pad_box(region.box, box_pad_px, image_shape=ref_shape)
        box_original = map_box_to_original(box_ref_reported, homography_inv, (c.w0, c.h0))
        defects.append(
            {
                "id": i,
                "type": result.type,
                "type_id": DEFECT_TYPE_IDS[result.type],
                "severity": DEFECT_SEVERITY[result.type],
                "box": box_original,
                "box_ref": box_ref_reported,
                "center_mm": (round(((x1 + x2) / 2) / px_per_mm, 2), round(((y1 + y2) / 2) / px_per_mm, 2)),
                "area_mm2": round(region.area_px / (px_per_mm**2), 3),
                "confidence": round(result.confidence, 2),
                "copper": region.copper,
                "review": "pending",
            }
        )
    classify_ms = (time.perf_counter() - t0) * 1000

    images_dict = render_results(
        inspection_id=c.inspection_id,
        media_root=c.media_root,
        original=c.original,
        aligned_colour=aligned_colour,
        ref_copper=entry.reference_copper,
        aligned_test_copper=aligned_copper,
        defects=defects,
    )

    return _build_result(
        c, cfg, entry, match, defects, images_dict,
        preprocess_ms=c.preprocess_ms, match_ms=c.match_ms, align_ms=align_ms,
        compare_ms=compare_ms, classify_ms=classify_ms,
    )


def _inspect_label(c: _CommonArgs, entry: ProductEntry, match: MatchResult, cfg: dict) -> InspectionResult:
    assert entry.reference_image is not None and entry.label_cache is not None
    result = run_label_pipeline(c.original, entry, match.homography, cfg, (c.h0, c.w0))

    px_per_mm = entry.px_per_mm or 1.0

    defects: list[dict] = []
    for i, d in enumerate(result.detections, start=1):
        x1, y1, x2, y2 = d.box_ref
        defects.append(
            {
                "id": i,
                "type": d.type,
                "type_id": DEFECT_TYPE_IDS[d.type],
                "severity": DEFECT_SEVERITY[d.type],
                "box": d.box,
                "box_ref": d.box_ref,
                "center_mm": (round(((x1 + x2) / 2) / px_per_mm, 2), round(((y1 + y2) / 2) / px_per_mm, 2)),
                "area_mm2": round(d.area_px / (px_per_mm**2), 3),
                "confidence": round(d.confidence, 2),
                "copper": d.copper,
                "review": "pending",
            }
        )

    images_dict = render_results_generic(
        inspection_id=c.inspection_id,
        media_root=c.media_root,
        original=c.original,
        aligned_colour=result.aligned_colour,
        copper_map_image=entry.reference_image,
        analysis_image=render_label_analysis(entry.reference_image, result.missing_mask, result.extra_mask),
        ref_vis_for_crops=entry.reference_image,
        defects=defects,
    )

    return _build_result(
        c, cfg, entry, match, defects, images_dict,
        preprocess_ms=c.preprocess_ms, match_ms=c.match_ms, align_ms=result.align_ms,
        compare_ms=result.compare_ms, classify_ms=result.classify_ms,
    )


def _inspect_object(c: _CommonArgs, entry: ProductEntry, match: MatchResult, cfg: dict, library: ProductLibrary) -> InspectionResult:
    loaded = library.anomaly_cache.get(entry.id)
    assert loaded is not None, f"active object product '{entry.id}' has no loadable model"
    model, type_clf = loaded
    model_dir = library.models_dir / entry.id

    result = run_object_pipeline(c.original, entry, model, type_clf, cfg, model_dir)

    defects: list[dict] = []
    for i, d in enumerate(result.detections, start=1):
        x1, y1, x2, y2 = d.box
        defects.append(
            {
                "id": i,
                "type": d.type,
                "type_id": DEFECT_TYPE_IDS[d.type],
                "severity": cfg["objects"]["severity"].get(d.type, "major"),
                "box": d.box,
                "box_ref": d.box,  # anomaly mode: no separate reference frame
                "center_mm": (round((x1 + x2) / 2, 2), round((y1 + y2) / 2, 2)),
                "area_mm2": round(float(d.area_px), 3),  # px_per_mm is unknown for 3D objects; area is in px
                "confidence": round(d.confidence, 2),
                "copper": "extra",  # schema field is pcb-named; an anomaly region is "extra" material/distortion
                "review": "pending",
            }
        )

    model_dir = library.models_dir / entry.id
    reference_good = cv2.imread(str(model_dir / "reference_good.jpg"))
    analysis_image = render_object_analysis(c.original, result.heatmap)

    images_dict = render_results_generic(
        inspection_id=c.inspection_id,
        media_root=c.media_root,
        original=c.original,
        aligned_colour=c.original,
        copper_map_image=reference_good if reference_good is not None else c.original,
        analysis_image=analysis_image,
        ref_vis_for_crops=reference_good if reference_good is not None else c.original,
        defects=defects,
    )

    return _build_result(
        c, cfg, entry, match, defects, images_dict,
        preprocess_ms=c.preprocess_ms, match_ms=c.match_ms, align_ms=0.0,
        compare_ms=result.compare_ms, classify_ms=result.classify_ms,
        status_override=result.status,
        anomaly_info=AnomalyInfo(
            score=round(result.image_score, 4), threshold=round(result.image_threshold, 4),
            heatmap_url=images_dict["analysis"],
        ),
    )


def _build_result(
    c: _CommonArgs,
    cfg: dict,
    entry: ProductEntry,
    match: MatchResult,
    defects: list[dict],
    images_dict: dict,
    *,
    preprocess_ms: float,
    match_ms: float,
    align_ms: float,
    compare_ms: float,
    classify_ms: float,
    status_override: str | None = None,
    anomaly_info: AnomalyInfo | None = None,
) -> InspectionResult:
    # pcb/label: any defect -> REJECT (the generic rule). Object/anomaly mode
    # has its own rule (image score vs threshold, see _inspect_object) since
    # a detected region and the image-level verdict are calibrated
    # independently and can disagree at the margin.
    status = status_override if status_override is not None else (
        "REJECT" if (cfg["verdict"]["reject_if_any_defect"] and defects) else "PASS"
    )

    total_ms = (time.perf_counter() - c.t_start) * 1000
    timings = TimingsMs(
        preprocess=round(preprocess_ms, 2),
        match=round(match_ms, 2),
        align=round(align_ms, 2),
        compare=round(compare_ms, 2),
        classify=round(classify_ms, 2),
        total=round(total_ms, 2),
    )

    by_type: dict[str, int] = {}
    by_severity: dict[str, int] = {}
    for d in defects:
        by_type[d["type"]] = by_type.get(d["type"], 0) + 1
        by_severity[d["severity"]] = by_severity.get(d["severity"], 0) + 1

    return InspectionResult(
        id=c.inspection_id,
        created_at=c.created_at,
        lot_id=c.lot_id,
        status=status,
        message=None,
        product=ProductInfo(
            id=entry.id,
            name=entry.name,
            line=entry.line,
            mode=entry.mode,
            match_inliers=match.inliers,
            match_confidence=round(match.confidence, 2),
        ),
        anomaly=anomaly_info,
        image_size=ImageSize(width=c.w0, height=c.h0),
        timings_ms=timings,
        defects=[Defect(**d) for d in defects],
        summary=Summary(total=len(defects), by_type=by_type, by_severity=by_severity),
        images=Images(**images_dict),
    )


def _error_result(
    inspection_id: str,
    created_at: datetime,
    lot_id: str | None,
    message: str,
    media_root: Path,
    *,
    image_size: tuple[int, int] = (0, 0),
    original: np.ndarray | None = None,
    test_copper: np.ndarray | None = None,
    t_start: float | None = None,
    preprocess_ms: float = 0.0,
    match_ms: float = 0.0,
) -> InspectionResult:
    from app.core.render import save_minimal

    w, h = image_size
    images_dict = save_minimal(media_root, inspection_id, original, test_copper)
    total_ms = (time.perf_counter() - t_start) * 1000 if t_start is not None else preprocess_ms + match_ms
    return InspectionResult(
        id=inspection_id,
        created_at=created_at,
        lot_id=lot_id,
        status="ERROR",
        message=message,
        product=None,
        anomaly=None,
        image_size=ImageSize(width=w, height=h),
        timings_ms=TimingsMs(
            preprocess=round(preprocess_ms, 2), match=round(match_ms, 2), align=0, compare=0, classify=0,
            total=round(total_ms, 2),
        ),
        defects=[],
        summary=Summary(total=0, by_type={}, by_severity={}),
        images=Images(**images_dict),
    )
