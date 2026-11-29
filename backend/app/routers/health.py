from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.products import ProductLibrary
from app.deps import get_library

router = APIRouter(tags=["health"])

APP_VERSION = "0.1.0"  # keep in sync with frontend/src/components/layout/Sidebar.tsx


@router.get("/health")
def health(library: ProductLibrary = Depends(get_library)) -> dict:
    entries = library.list_entries()
    return {
        "status": "ok",
        "products_loaded": len(entries),
        "active_products": sum(1 for e in entries if e.active),
        "version": APP_VERSION,
    }
