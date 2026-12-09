"""Phase 3 integration smoke tests for REST API, SQLite, worker queue, and exporters."""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path

from docx import Document

from app.config import AppConfig
from app.server import create_app


FIXTURE_IMG = (
    Path("tests")
    / "fixtures"
    / "Screenshot_2026-12-08-20-06-24-151_in.gov.tnsedstudent.tnemis.jpg"
)


def test_phase3_api_batch_worker_and_exports(tmp_path):
    cfg = AppConfig(
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        thumb_dir=tmp_path / "data" / "thumbnails",
        export_dir=tmp_path / "data" / "exports",
        db_path=tmp_path / "data" / "test.sqlite3",
        worker_count=1,
    )
    app = create_app(cfg=cfg, start_workers=True)
    client = app.test_client()

    try:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.get_json()["ok"] is True

        raw_bytes = FIXTURE_IMG.read_bytes()
        data = {
            "name": "Smoke Batch",
            "settings": json.dumps({"use_easyocr": False, "chrome_mode": "content_only"}),
            "files": [
                (io.BytesIO(raw_bytes), "img_10.jpg"),
                (io.BytesIO(raw_bytes), "img_2.jpg"),  # exact duplicate + natural sort first
                (io.BytesIO(b"not-an-image"), "bad.jpg"),
            ],
        }
        res = client.post("/api/batches", data=data, content_type="multipart/form-data")
        assert res.status_code == 201
        payload = res.get_json()
        assert payload["accepted_count"] == 2
        assert payload["rejected_count"] == 1
        batch_id = payload["batch_id"]

        # Wait for worker queue completion
        deadline = time.time() + 30
        batch_data = None
        while time.time() < deadline:
            r = client.get(f"/api/batches/{batch_id}")
            assert r.status_code == 200
            batch_data = r.get_json()
            if batch_data["stats"]["pending"] == 0:
                break
            time.sleep(0.25)

        assert batch_data is not None
        assert batch_data["stats"]["pending"] == 0
        imgs = batch_data["images"]
        assert [i["original_filename"] for i in imgs] == ["img_2.jpg", "img_10.jpg"]
        assert imgs[1]["duplicate_reason"] == "exact_hash"
        assert imgs[1]["duplicate_of_filename"] == "img_2.jpg"
        assert "இனப்பெருக்கம்" in imgs[0]["active_text"]
        assert imgs[0]["quiz"]["structured"] is True
        assert imgs[0]["quiz"]["options"] == ["1. இனப்பெருக்கம்"]

        # Completeness check sees 1 / 267 duplicated twice and 2..267 missing
        comp = batch_data["completeness"]
        assert comp["has_counters"] is True
        assert comp["expected_total"] == 267
        assert len(comp["duplicate_items"]) == 1
        assert comp["duplicate_items"][0]["item_number"] == 1
        assert len(comp["missing_items"]) == 266

        # Verify all export endpoints preserve Tamil Unicode
        csv_resp = client.get(f"/api/batches/{batch_id}/export/csv")
        assert csv_resp.status_code == 200
        assert csv_resp.data.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM
        assert "இனப்பெருக்கம்" in csv_resp.data.decode("utf-8-sig")

        txt_resp = client.get(f"/api/batches/{batch_id}/export/txt")
        assert "இனப்பெருக்கம்" in txt_resp.data.decode("utf-8")

        json_resp = client.get(f"/api/batches/{batch_id}/export/json")
        j = json.loads(json_resp.data.decode("utf-8"))
        assert "இனப்பெருக்கம்" in j["images"][0]["text"]

        docx_resp = client.get(f"/api/batches/{batch_id}/export/docx")
        doc = Document(io.BytesIO(docx_resp.data))
        full_doc_txt = "\n".join(p.text for p in doc.paragraphs)
        assert "இனப்பெருக்கம்" in full_doc_txt

        zip_resp = client.get(f"/api/batches/{batch_id}/export/zip")
        with zipfile.ZipFile(io.BytesIO(zip_resp.data)) as zf:
            names = set(zf.namelist())
            assert {"combined.txt", "results.csv", "results.json", "results.docx"}.issubset(names)

        # Edit and clear
        img_id = imgs[0]["id"]
        edit_r = client.patch(f"/api/images/{img_id}", json={"edited_text": "திருத்தப்பட்ட உரை"})
        assert edit_r.status_code == 200
        assert edit_r.get_json()["image"]["is_edited"] is True

        clr = client.post("/api/data/clear")
        assert clr.status_code == 200
        assert client.get("/api/batches").get_json()["batches"] == []
    finally:
        app.config["APP_WORKER"].shutdown(wait=True)
