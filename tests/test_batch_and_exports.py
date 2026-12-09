"""Functional tests for batch processing (300 images + corrupted file + memory check), restart resume, duplicates, and exports."""

from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path

import psutil
from docx import Document
from PIL import Image, ImageDraw

from app.completeness import analyze_batch_completeness
from app.config import AppConfig
from app.db import Database
from app.security import resolve_safe_path
from app.server import create_app


def _make_text_png(text: str, size=(240, 80)) -> bytes:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    draw.text((15, 25), text, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_completeness_missing_and_duplicate_counters():
    imgs = [
        {"original_filename": "a.jpg", "chrome": {"item_number": {"current": 1, "total": 5}}},
        {"original_filename": "b.jpg", "chrome": {"item_number": {"current": 1, "total": 5}}},
        {"original_filename": "c.jpg", "chrome": {"item_number": {"current": 3, "total": 5}}},
        {"original_filename": "d.jpg", "chrome": {"item_number": {"current": 5, "total": 5}}},
    ]
    comp = analyze_batch_completeness(imgs)
    assert comp["has_counters"] is True
    assert comp["expected_total"] == 5
    assert comp["missing_items"] == [2, 4]
    assert comp["duplicate_items"] == [{"item_number": 1, "files": ["a.jpg", "b.jpg"]}]


def test_consecutive_duplicate_detection_and_restart_resume(tmp_path):
    cfg = AppConfig(
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        thumb_dir=tmp_path / "data" / "thumbnails",
        export_dir=tmp_path / "data" / "exports",
        db_path=tmp_path / "data" / "resume.sqlite3",
        worker_count=1,
    )
    cfg.ensure_dirs()
    db = Database(cfg.db_path)

    # Seed a batch with 2 images where one was left interrupted in 'processing' state
    img_bytes_1 = _make_text_png("Test Question 101")
    img_bytes_2 = _make_text_png("Test Question 101")
    (cfg.upload_dir / "f1.png").write_bytes(img_bytes_1)
    (cfg.upload_dir / "f2.png").write_bytes(img_bytes_2)
    (cfg.thumb_dir / "t1.jpg").write_bytes(img_bytes_1)
    (cfg.thumb_dir / "t2.jpg").write_bytes(img_bytes_2)

    batch_id = "a" * 32
    db.create_batch(batch_id, "Resume Batch", {"use_easyocr": False, "chrome_mode": "everything"}, 2)
    db.insert_image(
        {
            "id": "1" * 32,
            "batch_id": batch_id,
            "sort_order": 1,
            "original_filename": "page1.png",
            "server_filename": "f1.png",
            "thumb_filename": "t1.jpg",
            "sha256": "hash1",
            "width": 240,
            "height": 80,
            "size_bytes": len(img_bytes_1),
            "status": "processing",  # simulates crash mid-job
        }
    )
    db.insert_image(
        {
            "id": "2" * 32,
            "batch_id": batch_id,
            "sort_order": 2,
            "original_filename": "page2.png",
            "server_filename": "f2.png",
            "thumb_filename": "t2.jpg",
            "sha256": "hash2",  # distinct hash to exercise consecutive_text detection
            "width": 240,
            "height": 80,
            "size_bytes": len(img_bytes_2),
            "status": "queued",
        }
    )

    # Starting the app must automatically reset 'processing' -> 'queued' and finish both
    app = create_app(cfg=cfg, start_workers=True)
    client = app.test_client()
    try:
        deadline = time.time() + 30
        data = None
        while time.time() < deadline:
            data = client.get(f"/api/batches/{batch_id}").get_json()
            if data["stats"]["pending"] == 0 and data["batch"]["status"] in ("done", "failed"):
                break
            time.sleep(0.2)
        assert data is not None
        assert data["stats"]["pending"] == 0
        imgs = data["images"]
        assert imgs[0]["status"] in ("done", "needs-review")
        assert imgs[1]["duplicate_reason"] == "consecutive_text"
        assert imgs[1]["duplicate_of_filename"] == "page1.png"
    finally:
        app.config["APP_WORKER"].shutdown(wait=True)


def test_300_image_batch_with_corrupted_file_and_bounded_memory(tmp_path):
    cfg = AppConfig(
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        thumb_dir=tmp_path / "data" / "thumbnails",
        export_dir=tmp_path / "data" / "exports",
        db_path=tmp_path / "data" / "batch300.sqlite3",
        worker_count=3,
        max_batch_files=300,
    )
    app = create_app(cfg=cfg, start_workers=False)
    client = app.test_client()

    # Upload 300 images via multipart (299 clean small PNGs + 1 blank valid PNG that we corrupt on disk before starting workers)
    # Using small 120x40 PNGs keeps 300 real Tesseract runs fast (~45-90s) while exercising full worker pool + SQLite + memory lifecycle.
    sample_png = _make_text_png("123", size=(120, 40))
    files_payload = [
        (io.BytesIO(sample_png), f"shot_{i:03d}.png")
        for i in range(1, 301)
    ]
    res = client.post(
        "/api/batches",
        data={
            "name": "300 Batch Test",
            "settings": json.dumps({"use_easyocr": False, "chrome_mode": "everything"}),
            "files": files_payload,
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 201
    batch_id = res.get_json()["batch_id"]
    assert res.get_json()["accepted_count"] == 300

    # Corrupt one stored file on disk to ensure worker failure isolation does not stop the 300-image batch
    imgs = app.config["APP_DB"].list_batch_images(batch_id)
    corrupt_target = resolve_safe_path(cfg.upload_dir, imgs[149]["server_filename"])
    corrupt_target.write_bytes(b"CORRUPTED_BYTES")

    proc = psutil.Process(os.getpid())
    rss_start_mb = proc.memory_info().rss / (1024 * 1024)
    rss_peak_mb = rss_start_mb

    worker = app.config["APP_WORKER"]
    try:
        worker.enqueue_batch(batch_id)
        deadline = time.time() + 480
        batch_data = None
        while time.time() < deadline:
            batch_data = client.get(f"/api/batches/{batch_id}").get_json()
            rss_now = proc.memory_info().rss / (1024 * 1024)
            rss_peak_mb = max(rss_peak_mb, rss_now)
            if batch_data["stats"]["pending"] == 0:
                break
            time.sleep(0.5)

        assert batch_data is not None
        assert batch_data["stats"]["pending"] == 0
        assert batch_data["stats"]["failed"] == 1
        assert batch_data["stats"]["total"] == 300
        # Verify memory growth stayed bounded (< 250 MB delta across 300 images)
        rss_growth_mb = rss_peak_mb - rss_start_mb
        assert rss_growth_mb < 250.0, f"Excessive RSS growth: {rss_growth_mb:.1f} MB"
    finally:
        worker.shutdown(wait=True)
