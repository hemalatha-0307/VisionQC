"""Seed demo data for the two object products through the real running API:
one lot of 6 objects per product (mix of good/defective, from the
EVALUATION half of each product's test split), then review ~60-70% of
detected defects using the GT masks (a region "hits" a defect if its box
overlaps a GT mask component by at least 10% of the component's area —
same rule grade_objects.py uses): confirm real ones, reject false alarms,
never reject a correct detection. Does not touch the database directly and
does not reset it.

Usage: python scripts/seed_object_demo.py [--base-url http://127.0.0.1:8099]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA_ROOT = ROOT.parent / "data" / "mvtec"
SPLIT_PATH = ROOT / "metrics" / "mvtec_split.json"

REVIEW_FRACTION = 0.65
HIT_OVERLAP_FRAC = 0.10


def pick_images(product_id: str, n_good: int = 3, n_bad: int = 3) -> list[dict]:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["products"][product_id]
    evaluation = split["evaluation"]
    good = [e for e in evaluation if e["defect_type"] == "good"][:n_good]
    bad = [e for e in evaluation if e["defect_type"] != "good"][:n_bad]
    return good + bad


def box_hits_mask(box: list[int], mask: np.ndarray) -> bool:
    x1, y1, x2, y2 = box
    h, w = mask.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return False
    box_mask = np.zeros_like(mask, dtype=bool)
    box_mask[y1:y2, x1:x2] = True
    gt_fg = mask > 0
    gt_area = int(gt_fg.sum())
    if gt_area == 0:
        return False
    inter = int(np.logical_and(box_mask, gt_fg).sum())
    return (inter / gt_area) >= HIT_OVERLAP_FRAC


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8099")
    args = parser.parse_args()
    api = f"{args.base_url}/api"

    lot_names = {"bottle": "LOT-BOT-001", "metal_nut": "LOT-NUT-001"}
    all_detections: list[tuple[str, int, bool]] = []  # (inspection_id, defect_id, is_correct)

    for product_id in ("bottle", "metal_nut"):
        lot_resp = requests.post(f"{api}/lots", json={"product_id": product_id}, timeout=30)
        lot_resp.raise_for_status()
        lot = lot_resp.json()
        print(f"Created lot {lot['name']} ({lot['id']}) for {product_id}")

        for item in pick_images(product_id):
            image_rel = item["image"]
            image_path = DATA_ROOT / product_id / image_rel
            is_good = item["defect_type"] == "good"
            gt_mask = None
            if not is_good:
                mask_path = DATA_ROOT / product_id / item["mask"]
                gt_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            with open(image_path, "rb") as f:
                resp = requests.post(
                    f"{api}/inspect",
                    files={"image": (image_path.name, f, "image/png")},
                    data={"product_id": product_id, "lot_id": lot["id"]},
                    timeout=60,
                )
            resp.raise_for_status()
            result = resp.json()
            print(f"  {product_id}/{image_rel}: status={result['status']} defects={result['summary']['total']} (gt_good={is_good})")

            for d in result["defects"]:
                if is_good:
                    correct = False  # any detection on a known-good image is a false alarm
                else:
                    correct = box_hits_mask(d["box"], gt_mask)
                all_detections.append((result["id"], d["id"], correct))

    print(f"\nTotal detections across seeded objects: {len(all_detections)}")
    n_to_review = round(len(all_detections) * REVIEW_FRACTION)
    to_review = all_detections[:n_to_review]
    print(f"Reviewing {len(to_review)} of them ({REVIEW_FRACTION * 100:.0f}%), rest left pending...")

    confirmed = rejected = 0
    for inspection_id, defect_id, correct in to_review:
        verdict = "confirmed" if correct else "false_alarm"
        resp = requests.post(
            f"{api}/inspections/{inspection_id}/defects/{defect_id}/review",
            json={"verdict": verdict},
            timeout=30,
        )
        resp.raise_for_status()
        if verdict == "confirmed":
            confirmed += 1
        else:
            rejected += 1

    print(f"Reviewed: {confirmed} confirmed (true positives), {rejected} rejected (false alarms)")
    print(f"Left pending: {len(all_detections) - len(to_review)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
