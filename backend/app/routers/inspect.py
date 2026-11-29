from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlmodel import Session

from app.core.copper_map import to_copper_map
from app.core.io import ImageLoadError, load_image
from app.core.pipeline import identify_product, inspect as run_inspection
from app.core.products import ProductLibrary
from app.db import get_session
from app.deps import get_config, get_library, get_media_root
from app.schemas import IdentifyResult, InspectionResult, ProductInfo
from app.services.inspections_service import persist_inspection

router = APIRouter(prefix="/inspect", tags=["inspect"])

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


@router.post("/identify")
async def identify_endpoint(
    image: UploadFile,
    library: ProductLibrary = Depends(get_library),
) -> IdentifyResult:
    """Real product auto-detection for the "Detected: ..." banner shown
    before running a full inspection — the exact same match_auto the
    /inspect endpoint itself uses when no product_id is given, so the UI
    never shows a guessed product or a stale/hard-coded confidence."""
    image_bytes = await image.read()
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "File too large (max 25 MB).")
    try:
        original = load_image(image_bytes)
    except ImageLoadError:
        raise HTTPException(400, "Not a valid image file.") from None

    def _identify() -> IdentifyResult:
        test_copper = to_copper_map(original)
        match, entry = identify_product(original, test_copper, library)
        if match is None or entry is None:
            return IdentifyResult(matched=False, product=None)
        return IdentifyResult(
            matched=True,
            product=ProductInfo(
                id=entry.id, name=entry.name, line=entry.line, mode=entry.mode,
                match_inliers=match.inliers, match_confidence=match.confidence,
            ),
        )

    return await run_in_threadpool(_identify)


@router.post("")
async def inspect_endpoint(
    image: UploadFile,
    product_id: str | None = Form(None),
    lot_id: str | None = Form(None),
    cfg: dict = Depends(get_config),
    library: ProductLibrary = Depends(get_library),
    media_root: Path = Depends(get_media_root),
    session: Session = Depends(get_session),
) -> InspectionResult:
    image_bytes = await image.read()

    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "File too large (max 25 MB).")
    try:
        load_image(image_bytes)
    except ImageLoadError:
        raise HTTPException(400, "Not a valid image file.") from None

    result = await run_in_threadpool(
        run_inspection, image_bytes, library, cfg,
        media_root=media_root, product_id=product_id, lot_id=lot_id,
    )

    persist_inspection(session, result)
    return result
