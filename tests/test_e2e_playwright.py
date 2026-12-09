"""Headless Playwright E2E tests covering Upload, Batch, Filters, Crop, Review, Exports, Clear, Mobile, and 0 console errors."""

from __future__ import annotations

import io
import socket
import threading
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

from app.config import AppConfig
from app.server import create_app


FIXTURE_IMG = (
    Path("tests")
    / "fixtures"
    / "Screenshot_2026-12-08-20-06-24-151_in.gov.tnsedstudent.tnemis.jpg"
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_e2e_full_ui_workflow(tmp_path):
    cfg = AppConfig(
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        thumb_dir=tmp_path / "data" / "thumbnails",
        export_dir=tmp_path / "data" / "exports",
        db_path=tmp_path / "data" / "e2e.sqlite3",
        worker_count=1,
    )
    app = create_app(cfg=cfg, start_workers=True)
    port = _free_port()
    server = make_server("127.0.0.1", port, app, threaded=True)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    # Stage 3 test files on disk in tmp_path
    img1 = tmp_path / "01_q1.jpg"
    img2 = tmp_path / "02_q1_dup.jpg"
    img3 = tmp_path / "03_blank.png"
    img1.write_bytes(FIXTURE_IMG.read_bytes())
    img2.write_bytes(FIXTURE_IMG.read_bytes())
    Image.new("RGB", (300, 200), "white").save(img3, format="PNG")

    console_errors = []
    page_errors = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            context = browser.new_context(
                viewport={"width": 1280, "height": 900},
                accept_downloads=True,
            )
            page = context.new_page()
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text)
                if msg.type == "error"
                else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on("dialog", lambda dialog: dialog.accept())

            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")

            # Check Settings: disable EasyOCR only if needed? No, keep Tesseract + EasyOCR ON so Engine Switcher has multiple engines!
            page.fill("#batch-name-input", "E2E Tamil Batch")
            page.set_input_files("#file-picker", [str(img1), str(img2), str(img3)])
            page.wait_for_selector("#selected-summary:not(.hidden)")
            page.click("#btn-start-batch")

            # Wait for Batch view & progress to reach 3 / 3 (100%)
            page.wait_for_selector("#view-batch:not(.hidden)", timeout=15000)
            page.wait_for_function(
                "() => document.getElementById('batch-eta-text').textContent.includes('Completed')",
                timeout=120000,
            )
            assert "3 / 3 (100%)" in page.text_content("#batch-progress-text")

            # Filters & search
            page.click(".filter-btn[data-filter='no-text']")
            page.wait_for_timeout(300)
            assert page.locator(".thumb-card").count() == 1

            page.click(".filter-btn[data-filter='duplicates']")
            page.wait_for_timeout(300)
            assert page.locator(".thumb-card").count() == 1

            page.click(".filter-btn[data-filter='all']")
            page.wait_for_timeout(300)
            assert page.locator(".thumb-card").count() == 3

            page.fill("#batch-search", "இனப்பெருக்கம்")
            page.wait_for_timeout(350)
            assert page.locator(".thumb-card").count() == 2
            page.fill("#batch-search", "")
            page.wait_for_timeout(350)

            # Crop sliders & re-run batch
            page.click(".crop-panel summary")
            page.fill("#global-crop-top", "10.5")
            page.dispatch_event("#global-crop-top", "input")
            page.fill("#global-crop-bottom", "13.5")
            page.dispatch_event("#global-crop-bottom", "input")
            page.click("#btn-apply-batch-crop")
            page.wait_for_timeout(800)
            page.wait_for_function(
                "() => document.getElementById('batch-eta-text').textContent.includes('Completed')",
                timeout=120000,
            )

            # Every batch export
            for sel, min_bytes, check_bom in [
                ("#exp-txt", 50, False),
                ("#exp-csv", 50, True),
                ("#exp-json", 100, False),
                ("#exp-docx", 1000, False),
                ("#exp-zip", 1500, False),
            ]:
                with page.expect_download() as dl_info:
                    page.click(sel)
                dl = dl_info.value
                dl_path = tmp_path / f"dl_{sel[1:]}"
                dl.save_as(str(dl_path))
                raw = dl_path.read_bytes()
                assert len(raw) >= min_bytes
                if check_bom:
                    assert raw.startswith(b"\xef\xbb\xbf")
                    assert "இனப்பெருக்கம்" in raw.decode("utf-8-sig")

            # Open Review screen on first card
            page.locator(".thumb-card .btn-secondary", has_text="Review").first.click()
            page.wait_for_selector("#view-review:not(.hidden)")
            page.wait_for_function(
                "() => document.getElementById('rev-filename').textContent.length > 0",
                timeout=10000,
            )
            editor_val = page.input_value("#rev-textarea")
            assert "இனப்பெருக்கம்" in editor_val, (
                f"Unexpected editor_val={editor_val!r}, "
                f"filename={page.text_content('#rev-filename')!r}, "
                f"console_errors={console_errors}, page_errors={page_errors}"
            )

            # Zoom / rotate controls
            page.click("#btn-zoom-in")
            assert page.text_content("#btn-zoom-reset") == "125%"
            page.click("#btn-rotate-right")

            # Click flagged line to jump
            if page.locator(".flagged-item").count() > 0:
                page.locator(".flagged-item").first.click()

            # Engine switch (click second engine if available)
            if page.locator(".engine-item").count() > 1:
                page.locator(".engine-item").nth(1).click()
                page.wait_for_timeout(400)

            # Edit & Save
            page.fill("#rev-textarea", editor_val + "\n[Verified]")
            page.click("#btn-rev-save")
            page.wait_for_timeout(400)
            assert "edited" in page.text_content("#rev-badges")

            # Next / Prev navigation
            page.click("#btn-rev-next")
            page.wait_for_timeout(300)
            page.click("#btn-rev-prev")
            page.wait_for_timeout(300)

            # Per-image Re-run OCR
            page.click(".rerun-panel summary")
            page.click("#btn-rev-rerun")
            page.wait_for_timeout(1500)
            page.wait_for_function(
                "() => document.getElementById('toast-bar').textContent.includes('Re-run complete')",
                timeout=90000,
            )

            # Mobile viewport check (390x844)
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(200)
            overflow = page.evaluate(
                "() => document.documentElement.scrollWidth > window.innerWidth + 4"
            )
            assert not overflow, "Horizontal overflow on mobile viewport"

            # Clear all data
            page.click("#btn-clear-all")
            page.wait_for_selector("#view-upload:not(.hidden)")
            page.wait_for_timeout(300)
            assert "No batches yet" in page.text_content("#batches-list")

            assert console_errors == [], f"Console errors: {console_errors}"
            assert page_errors == [], f"Page errors: {page_errors}"
            browser.close()
    finally:
        server.shutdown()
        app.config["APP_WORKER"].shutdown(wait=True)
