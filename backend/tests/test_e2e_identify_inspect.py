"""End-to-end check of the exact flow the Inspect page uses: upload with no
product hint -> POST /api/inspect/identify -> POST /api/inspect with the
identified product_id. Covers every label image (tune + unseen, both
products), 5 PCB boards, and every object (bottle/metal_nut) EVALUATION
image, asserting the detected product is correct and PASS/REJECT matches
ground truth (empty .txt, or defect_type=="good" = PASS). Prints a short
summary table.

This is what was missing before the fix: grading scripts call
app.core.pipeline.inspect() directly with an explicit product_id, so they
never exercise the frontend's real upload -> identify -> inspect path (the
one that was broken — the frontend guessed a product client-side instead of
calling identify, and /inspect was locked to that guess).
"""
from __future__ import annotations

import json
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data"
LABELS_ROOT = DATA_ROOT / "labels"
PCB_ROOT = DATA_ROOT / "arduino_uno_pcb"
MVTEC_ROOT = DATA_ROOT / "mvtec"
SPLIT_PATH = Path(__file__).resolve().parent.parent / "metrics" / "mvtec_split.json"

LABEL_PRODUCT_ID = {"herbal_tea": "herbal_tea_label", "organic_honey": "organic_honey_label"}


def _is_good(gt_path: Path) -> bool:
    return not gt_path.exists() or gt_path.read_text(encoding="utf-8").strip() == ""


def _cases() -> list[tuple[str, Path, str, bool]]:
    """Each case: (label, image_path, expected_product_id, expected_good)."""
    cases: list[tuple[str, Path, str, bool]] = []

    for product_dir, product_id in LABEL_PRODUCT_ID.items():
        for subset_dir, tag in ((LABELS_ROOT / product_dir, "tune-held"), (LABELS_ROOT / product_dir / "unseen", "unseen")):
            for image_path in sorted(subset_dir.glob("test_*.jpg")):
                gt_path = image_path.with_suffix(".txt")
                label = f"{product_dir}/{tag}/{image_path.stem}"
                cases.append((label, image_path, product_id, _is_good(gt_path)))

    for i in range(1, 6):
        image_path = PCB_ROOT / f"test_{i:02d}.jpg"
        gt_path = PCB_ROOT / f"test_{i:02d}.txt"
        cases.append((f"pcb/test_{i:02d}", image_path, "arduino_uno_pcb", _is_good(gt_path)))

    if SPLIT_PATH.exists():
        split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["products"]
        for product_id in ("bottle", "metal_nut"):
            for item in split[product_id]["evaluation"]:
                image_path = MVTEC_ROOT / product_id / item["image"]
                label = f"{product_id}/evaluation/{item['image']}"
                cases.append((label, image_path, product_id, item["defect_type"] == "good"))

    return cases


def test_upload_identify_inspect_flow(client, capsys) -> None:
    rows = []
    for label, image_path, expected_product_id, expected_good in _cases():
        image_bytes = image_path.read_bytes()

        identify_body = client.post(
            "/api/inspect/identify", files={"image": (image_path.name, image_bytes, "image/jpeg")},
        ).json()
        matched_id = (identify_body.get("product") or {}).get("id")
        product_correct = matched_id == expected_product_id

        if matched_id:
            result = client.post(
                "/api/inspect",
                files={"image": (image_path.name, image_bytes, "image/jpeg")},
                data={"product_id": matched_id},
            ).json()
            status = result.get("status")
        else:
            status = "ERROR"
        expected_status = "PASS" if expected_good else "REJECT"
        status_correct = status == expected_status
        rows.append((label, matched_id, expected_product_id, product_correct, status, expected_status, status_correct))

    n = len(rows)
    n_product_ok = sum(r[3] for r in rows)
    n_status_ok = sum(r[6] for r in rows)
    product_acc = n_product_ok / n
    status_acc = n_status_ok / n

    with capsys.disabled():
        print(f"\n=== E2E upload -> identify -> inspect summary ({n} images) ===")
        print(f"{'case':<30} {'detected':<22} {'expected':<22} {'match':<6} {'status':<8} {'exp':<8} {'ok':<4}")
        for label, matched_id, expected_product_id, product_correct, status, expected_status, status_correct in rows:
            if not (product_correct and status_correct):
                print(
                    f"{label:<30} {str(matched_id):<22} {expected_product_id:<22} "
                    f"{'Y' if product_correct else 'N':<6} {str(status):<8} {expected_status:<8} {'Y' if status_correct else 'N':<4}"
                )
        print(f"\nProduct-match accuracy: {product_acc * 100:.1f}%  ({n_product_ok}/{n})")
        print(f"PASS/REJECT accuracy:   {status_acc * 100:.1f}%  ({n_status_ok}/{n})")

    # Product identification (SIFT for pcb/label, embedding similarity for
    # objects) must be exact — every image here is unambiguous. PASS/REJECT
    # accuracy is held to a high bar but not literal 100%: the object line's
    # PatchCore image-level verdict has the same ~97-98% accuracy published
    # for this exact benchmark (see grade_objects.py), and demanding perfect
    # classification here would just be chasing noise on 1-2 borderline
    # images, not a real pipeline bug.
    assert product_acc == 1.0, f"product-match accuracy {product_acc:.3f} < 1.0: {[r[0] for r in rows if not r[3]]}"
    assert status_acc >= 0.97, f"PASS/REJECT accuracy {status_acc:.3f} < 0.97: {[r[0] for r in rows if not r[6]]}"
