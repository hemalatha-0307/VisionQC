"""Run the PCB inspection pipeline on a single image from the command line.

Usage: python scripts/inspect_one.py <image_path> [product_id]
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.pipeline import inspect  # noqa: E402
from app.core.products import ProductLibrary  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python scripts/inspect_one.py <image_path> [product_id]")
        return 1

    image_path = Path(sys.argv[1])
    product_id = sys.argv[2] if len(sys.argv) > 2 else None

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    library = ProductLibrary(ROOT / "products", cfg)
    media_root = ROOT / "media"

    result = inspect(
        image_path.read_bytes(),
        library,
        cfg,
        media_root=media_root,
        product_id=product_id,
    )

    print(f"Inspection {result.id}")
    print(f"Status:     {result.status}")
    if result.message:
        print(f"Message:    {result.message}")
    if result.product:
        print(
            f"Product:    {result.product.name} ({result.product.line}/{result.product.mode}) "
            f"inliers={result.product.match_inliers} confidence={result.product.match_confidence}"
        )
    print(
        f"Timings ms: preprocess={result.timings_ms.preprocess} match={result.timings_ms.match} "
        f"align={result.timings_ms.align} compare={result.timings_ms.compare} "
        f"classify={result.timings_ms.classify} total={result.timings_ms.total}"
    )
    print(f"Defects:    {result.summary.total}")

    if result.defects:
        header = f"{'#':>3}  {'type':<16} {'severity':<9} {'area_mm2':>9} {'conf':>5}  box"
        print(header)
        print("-" * len(header))
        for d in result.defects:
            print(
                f"{d.id:>3}  {d.type:<16} {d.severity:<9} {d.area_mm2:>9.2f} {d.confidence:>5.2f}  {d.box}"
            )

    print(f"Annotated image: {media_root / result.id / 'annotated.jpg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
