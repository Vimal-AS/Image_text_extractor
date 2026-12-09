"""Memory-safe bounded background worker pool with restart-resume support."""

from __future__ import annotations

import gc
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional, Set

from PIL import Image, ImageOps

from app.completeness import detect_consecutive_text_duplicates
from app.config import AppConfig
from app.db import Database
from app.pipeline import PipelineOptions, run_image_pipeline
from app.quiz_parser import parse_quiz_structure
from app.security import resolve_safe_path


logger = logging.getLogger("tamilocr.worker")


class BatchWorkerManager:
    """Bounded thread-pool queue processing one image at a time per worker."""

    def __init__(self, cfg: AppConfig, db: Database) -> None:
        self.cfg = cfg
        self.db = db
        self._lock = threading.Lock()
        self._in_flight: Set[str] = set()
        self._executor = ThreadPoolExecutor(
            max_workers=cfg.worker_count, thread_name_prefix="ocr-worker"
        )
        self._shutdown = False

    def resume_pending(self) -> int:
        """Reset interrupted 'processing' jobs to 'queued' and submit them."""
        batch_ids = self.db.reset_interrupted_jobs()
        submitted = 0
        for bid in batch_ids:
            images = self.db.list_batch_images(bid, include_engines=False)
            for img in images:
                if img["status"] == "queued":
                    self.enqueue_image(bid, img["id"])
                    submitted += 1
        if submitted:
            logger.info("Resumed %d queued OCR jobs across %d batches.", submitted, len(batch_ids))
        return submitted

    def enqueue_batch(self, batch_id: str) -> None:
        images = self.db.list_batch_images(batch_id, include_engines=False)
        for img in images:
            if img["status"] == "queued":
                self.enqueue_image(batch_id, img["id"])

    def enqueue_image(
        self, batch_id: str, image_id: str, reset_edit: bool = False
    ) -> None:
        with self._lock:
            if self._shutdown or image_id in self._in_flight:
                return
            self._in_flight.add(image_id)
        self._executor.submit(self._process_image_task, batch_id, image_id, reset_edit)

    def _build_options(
        self, batch_settings: Dict[str, Any], overrides: Dict[str, Any]
    ) -> PipelineOptions:
        merged = dict(batch_settings)
        merged.update({k: v for k, v in overrides.items() if v is not None})
        return PipelineOptions(
            chrome_mode=str(merged.get("chrome_mode", "content_only")),
            crop_top_pct=merged.get("crop_top_pct"),
            crop_bottom_pct=merged.get("crop_bottom_pct"),
            preset=str(merged.get("preset", "auto")),
            use_tesseract=bool(merged.get("use_tesseract", True)),
            use_easyocr=bool(merged.get("use_easyocr", True)),
            use_vision_ai=bool(merged.get("use_vision_ai", False)),
            vision_consent=bool(merged.get("vision_consent", False)),
            confidence_threshold=float(
                merged.get("confidence_threshold", self.cfg.confidence_threshold)
            ),
            merge_wrapped_lines=bool(merged.get("merge_wrapped_lines", True)),
            hide_noise=bool(merged.get("hide_noise", False)),
            forced_engine=merged.get("forced_engine"),
        )

    def _process_image_task(
        self, batch_id: str, image_id: str, reset_edit: bool = False
    ) -> None:
        t0 = time.perf_counter()
        try:
            batch = self.db.get_batch(batch_id)
            img_rec = self.db.get_image(image_id)
            if not batch or not img_rec:
                return

            self.db.update_batch_status(batch_id, "processing")
            self.db.mark_image_processing(image_id)

            img_path = resolve_safe_path(self.cfg.upload_dir, img_rec["server_filename"])
            with Image.open(img_path) as raw_img:
                oriented = ImageOps.exif_transpose(raw_img)
                rgb = oriented.convert("RGB")
                rgb.load()

            opts = self._build_options(
                batch.get("settings", {}), img_rec.get("overrides", {})
            )
            res = run_image_pipeline(rgb, self.cfg, opts)
            rgb.close()
            del rgb

            if res.get("status") == "failed":
                self.db.mark_image_failed(image_id, res.get("error", "OCR failed"))
            else:
                quiz = parse_quiz_structure(res.get("text", ""), res.get("chrome"))
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                self.db.save_image_ocr_result(
                    image_id, res, quiz, elapsed_ms, reset_edit=reset_edit
                )
        except Exception as exc:
            logger.warning("Image %s failed: %s", image_id, type(exc).__name__)
            self.db.mark_image_failed(image_id, f"Processing failed: {exc}")
        finally:
            with self._lock:
                self._in_flight.discard(image_id)
            self._finalize_batch_if_ready(batch_id)
            gc.collect()

    def _finalize_batch_if_ready(self, batch_id: str) -> None:
        images = self.db.list_batch_images(batch_id, include_engines=False)
        if not images:
            return
        pending = sum(1 for i in images if i["status"] in ("queued", "processing"))
        if pending == 0:
            with self._lock:
                # Re-check inside lock so finalization runs atomically
                imgs_again = self.db.list_batch_images(batch_id, include_engines=False)
                if any(i["status"] in ("queued", "processing") for i in imgs_again):
                    return
                detect_consecutive_text_duplicates(self.db, batch_id)
                failed = sum(1 for i in imgs_again if i["status"] == "failed")
                final_status = "done" if failed < len(imgs_again) else "failed"
                self.db.update_batch_status(batch_id, final_status)

    def shutdown(self, wait: bool = False) -> None:
        with self._lock:
            self._shutdown = True
        self._executor.shutdown(wait=wait)
