from __future__ import annotations

from pathlib import Path

import numpy as np
import cv2
import pytest

DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "arduino_uno_pcb"


def _upload(client, filename: str, **form) -> dict:
    image_bytes = (DATA_ROOT / filename).read_bytes()
    resp = client.post(
        "/api/inspect",
        files={"image": (filename, image_bytes, "image/jpeg")},
        data=form,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_health(client) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["products_loaded"] >= 1
    assert body["active_products"] >= 1
    assert "version" in body


def test_products_list(client) -> None:
    resp = client.get("/api/products")
    assert resp.status_code == 200
    by_id = {p["id"]: p for p in resp.json()}
    # Every catalog product is built and active right now (PCB, 2 labels, 2
    # trained object models) — there's no standing "inactive" product to
    # assert against; test_inspect_inactive_product_line_errors covers that
    # code path directly by registering a transient one.
    active_ids = {"arduino_uno_pcb", "herbal_tea_label", "organic_honey_label", "bottle", "metal_nut"}
    for pid in active_ids:
        assert by_id[pid]["active"] is True


def test_inspect_test01_rejects_with_defects(client) -> None:
    result = _upload(client, "test_01.jpg")
    assert result["status"] == "REJECT"
    assert result["summary"]["total"] > 0
    assert result["product"]["id"] == "arduino_uno_pcb"


def test_inspect_good_board_passes(client) -> None:
    result = _upload(client, "test_15.jpg")
    assert result["status"] == "PASS"
    assert result["summary"]["total"] == 0


def test_inspect_non_pcb_image_errors(client, tmp_path) -> None:
    rng = np.random.default_rng(1)
    noise = (rng.random((300, 300, 3)) * 255).astype(np.uint8)
    path = tmp_path / "noise.png"
    cv2.imwrite(str(path), noise)

    resp = client.post(
        "/api/inspect", files={"image": ("noise.png", path.read_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ERROR"
    assert body["message"] == "No matching product found"


def test_inspect_inactive_product_line_errors(client) -> None:
    # Every real catalog product is active now, so register a throwaway
    # object-line product with no trained model to exercise this path (and
    # clean it up afterward so it doesn't linger in backend/products/).
    created = client.post(
        "/api/products", data={"name": "Throwaway Untrained Object", "line": "object", "mode": "anomaly"},
    )
    assert created.status_code == 201
    product_id = created.json()["id"]
    assert created.json()["active"] is False
    try:
        result = _upload(client, "test_01.jpg", product_id=product_id)
        assert result["status"] == "ERROR"
        assert result["message"] == "This product line isn't connected yet"
    finally:
        client.delete(f"/api/products/{product_id}")


def test_inspect_rejects_oversized_or_bad_file(client) -> None:
    resp = client.post(
        "/api/inspect", files={"image": ("bad.txt", b"not an image", "text/plain")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == 400


def test_review_defect_updates_state(client) -> None:
    result = _upload(client, "test_01.jpg")
    inspection_id = result["id"]
    defect_id = result["defects"][0]["id"]

    resp = client.post(
        f"/api/inspections/{inspection_id}/defects/{defect_id}/review",
        json={"verdict": "confirmed"},
    )
    assert resp.status_code == 200

    fetched = client.get(f"/api/inspections/{inspection_id}").json()
    reviewed_defect = next(d for d in fetched["defects"] if d["id"] == defect_id)
    assert reviewed_defect["review"] == "confirmed"

    queue = client.get("/api/review/queue").json()
    assert not any(
        item["inspection_id"] == inspection_id and item["defect_id"] == defect_id for item in queue
    )


def test_lot_flow(client) -> None:
    resp = client.post("/api/lots", json={"product_id": "arduino_uno_pcb"})
    assert resp.status_code == 201
    lot = resp.json()
    lot_id = lot["id"]

    _upload(client, "test_01.jpg", lot_id=lot_id)  # REJECT
    _upload(client, "test_15.jpg", lot_id=lot_id)  # PASS

    detail = client.get(f"/api/lots/{lot_id}").json()
    summary = detail["summary"]
    assert summary["total"] == 2
    assert summary["passed"] == 1
    assert summary["rejected"] == 1
    assert summary["yield_pct"] == 50.0
    assert len(detail["inspections"]) == 2

    csv_resp = client.get(f"/api/lots/{lot_id}/report.csv")
    assert csv_resp.status_code == 200
    assert lot_id in csv_resp.text


def test_create_lot_with_explicit_name(client) -> None:
    resp = client.post("/api/lots", json={"product_id": "arduino_uno_pcb", "name": "QA Batch Friday"})
    assert resp.status_code == 201
    body = resp.json()
    assert body["name"] == "QA Batch Friday"

    fetched = client.get(f"/api/lots/{body['id']}").json()
    assert fetched["summary"]["name"] == "QA Batch Friday"


def test_create_lot_without_name_auto_generates(client) -> None:
    resp1 = client.post("/api/lots", json={"product_id": "arduino_uno_pcb"})
    resp2 = client.post("/api/lots", json={"product_id": "arduino_uno_pcb"})
    assert resp1.status_code == 201 and resp2.status_code == 201
    name1, name2 = resp1.json()["name"], resp2.json()["name"]

    assert name1.startswith("LOT-UNO-")
    assert name2.startswith("LOT-UNO-")
    assert name1 != name2  # running number increments

    lots = {lot["id"]: lot["name"] for lot in client.get("/api/lots").json()}
    assert lots[resp1.json()["id"]] == name1
    assert lots[resp2.json()["id"]] == name2


def test_dashboard(client) -> None:
    resp = client.get("/api/dashboard")
    assert resp.status_code == 200
    body = resp.json()
    assert body["inspections_today"] >= 1
    assert "pcb" in body["yield_by_line"]
    assert isinstance(body["defect_pareto"], list)
    assert isinstance(body["recent"], list)


def test_metrics(client) -> None:
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert "datasets" in body
    assert "operator_stats" in body
    assert body["operator_stats"]["reviewed"] >= 1
