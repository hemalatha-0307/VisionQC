from __future__ import annotations

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile

from app.core.products import ProductEntry, ProductLibrary
from app.deps import get_library

router = APIRouter(prefix="/products", tags=["products"])


def _entry_to_dict(entry: ProductEntry) -> dict:
    return {
        "id": entry.id,
        "name": entry.name,
        "line": entry.line,
        "mode": entry.mode,
        "px_per_mm": entry.px_per_mm,
        "defect_types": entry.defect_types,
        "thresholds": entry.thresholds,
        "reference": "reference.png" if entry.reference_copper is not None else None,
        "model": None,
        "active": entry.active,
    }


@router.get("")
def list_products(library: ProductLibrary = Depends(get_library)) -> list[dict]:
    return [_entry_to_dict(e) for e in library.list_entries()]


@router.post("", status_code=201)
async def create_product(
    name: str = Form(...),
    line: str = Form(...),
    mode: str = Form(...),
    px_per_mm: float | None = Form(None),
    reference: UploadFile | None = None,
    library: ProductLibrary = Depends(get_library),
) -> dict:
    if line not in ("pcb", "label", "object"):
        raise HTTPException(400, f"Unknown product line '{line}'.")
    if mode not in ("reference", "anomaly"):
        raise HTTPException(400, f"Unknown product mode '{mode}'.")
    if mode == "reference" and reference is None:
        raise HTTPException(400, "A reference image is required for reference-mode products.")

    reference_bytes = await reference.read() if reference is not None else None
    try:
        entry = library.register(
            name=name, line=line, mode=mode, px_per_mm=px_per_mm, reference_bytes=reference_bytes,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    return _entry_to_dict(entry)


@router.delete("/{product_id}", status_code=204)
def delete_product(product_id: str, library: ProductLibrary = Depends(get_library)) -> None:
    if not library.remove(product_id):
        raise HTTPException(404, f"Product '{product_id}' not found.")
