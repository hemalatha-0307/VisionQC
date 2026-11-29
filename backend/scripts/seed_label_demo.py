"""Seed demo data for the two label products through the real running API:
one lot of 5 labels per product (mix of good/defective, from test_11..20),
then review 60-70% of detected defects using ground-truth IoU matching
(confirm true positives, reject false positives, never reject a correct
detection). Does not touch the database directly and does not reset it.

Usage: python scripts/seed_label_demo.py [--base-url http://127.0.0.1:8099]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.eval.grade_labels import read_label_annotations  # noqa: E402
from app.eval.matching import Box, iou  # noqa: E402

DATA_ROOT = ROOT.parent / "data" / "labels"

# product_dir -> (product_id, [image_ids]) — a mix of good/defective from test_11..20
SELECTION = {
    "herbal_tea": ("herbal_tea_label", ["20", "11", "12", "13", "14"]),
    "organic_honey": ("organic_honey_label", ["11", "19", "12", "13", "14"]),
}

REVIEW_FRACTION = 0.65
IOU_THRESHOLD = 0.33


def iou_matches_any(pred_box: Box, gt_boxes: list[Box]) -> bool:
    return any(iou(pred_box, gt) >= IOU_THRESHOLD for gt in gt_boxes)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8099")
    args = parser.parse_args()
    api = f"{args.base_url}/api"

    all_detections: list[tuple[str, int, bool]] = []  # (inspection_id, defect_id, is_correct)

    for product_dir, (product_id, image_ids) in SELECTION.items():
        lot_resp = requests.post(f"{api}/lots", json={"product_id": product_id}, timeout=30)
        lot_resp.raise_for_status()
        lot = lot_resp.json()
        print(f"Created lot {lot['name']} ({lot['id']}) for {product_id}")

        for image_id in image_ids:
            name = f"test_{image_id}"
            image_path = DATA_ROOT / product_dir / f"{name}.jpg"
            gt = read_label_annotations(DATA_ROOT / product_dir / f"{name}.txt")
            gt_boxes = [d.box for d in gt]

            with open(image_path, "rb") as f:
                resp = requests.post(
                    f"{api}/inspect",
                    files={"image": (f"{name}.jpg", f, "image/jpeg")},
                    data={"product_id": product_id, "lot_id": lot["id"]},
                    timeout=60,
                )
            resp.raise_for_status()
            result = resp.json()
            print(f"  {product_dir}/{name}: status={result['status']} defects={result['summary']['total']} (gt={len(gt_boxes)})")

            for d in result["defects"]:
                correct = iou_matches_any(tuple(d["box"]), gt_boxes)
                all_detections.append((result["id"], d["id"], correct))

    print(f"\nTotal detections across seeded labels: {len(all_detections)}")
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
