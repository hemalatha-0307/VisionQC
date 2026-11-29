"""Split each MVTec AD product's test set into a CALIBRATION half (pick
thresholds, train the defect-type kNN) and an EVALUATION half (final numbers
only, never used for tuning), stratified by defect type with a fixed seed so
the split is reproducible. Writes backend/metrics/mvtec_split.json.

Usage: python scripts/mvtec_split.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA_ROOT = ROOT.parent / "data" / "mvtec"
OUT_PATH = ROOT / "metrics" / "mvtec_split.json"
SEED = 42

PRODUCTS = ["bottle", "metal_nut"]


def split_product(product: str) -> dict:
    product_dir = DATA_ROOT / product
    test_dir = product_dir / "test"
    gt_dir = product_dir / "ground_truth"

    calibration: list[dict] = []
    evaluation: list[dict] = []
    rng = random.Random(SEED)

    for defect_type_dir in sorted(test_dir.iterdir()):
        if not defect_type_dir.is_dir():
            continue
        defect_type = defect_type_dir.name
        images = sorted(p.name for p in defect_type_dir.glob("*.png"))
        shuffled = images[:]
        rng.shuffle(shuffled)
        half = len(shuffled) // 2
        cal_names, eval_names = shuffled[:half], shuffled[half:]
        # odd counts: give the extra image to evaluation (final numbers lean
        # on more data, not the tuning side)
        if len(shuffled) % 2 == 1 and len(cal_names) > len(eval_names):
            eval_names.append(cal_names.pop())

        for names, bucket in ((cal_names, calibration), (eval_names, evaluation)):
            for name in names:
                entry = {
                    "defect_type": defect_type,
                    "image": f"test/{defect_type}/{name}",
                }
                if defect_type != "good":
                    mask_name = name.replace(".png", "_mask.png")
                    mask_path = gt_dir / defect_type / mask_name
                    if mask_path.exists():
                        entry["mask"] = f"ground_truth/{defect_type}/{mask_name}"
                bucket.append(entry)

    return {"calibration": calibration, "evaluation": evaluation}


def main() -> int:
    result = {"seed": SEED, "products": {}}
    for product in PRODUCTS:
        split = split_product(product)
        result["products"][product] = split
        n_cal, n_eval = len(split["calibration"]), len(split["evaluation"])
        print(f"{product}: calibration={n_cal} evaluation={n_eval}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote split to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
