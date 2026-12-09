"""SQLite persistence layer with parameterized queries and thread-safe connections."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    """Thread-safe SQLite wrapper for TamilOCR Batch."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS batches (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    settings_json TEXT NOT NULL,
                    total_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS images (
                    id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    sort_order INTEGER NOT NULL,
                    original_filename TEXT NOT NULL,
                    server_filename TEXT NOT NULL,
                    thumb_filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    error_message TEXT NOT NULL DEFAULT '',
                    extracted_text TEXT NOT NULL DEFAULT '',
                    edited_text TEXT,
                    is_edited INTEGER NOT NULL DEFAULT 0,
                    mean_confidence REAL NOT NULL DEFAULT 0.0,
                    needs_review INTEGER NOT NULL DEFAULT 0,
                    review_reasons_json TEXT NOT NULL DEFAULT '[]',
                    flagged_lines_json TEXT NOT NULL DEFAULT '[]',
                    hidden_noise_json TEXT NOT NULL DEFAULT '[]',
                    chosen_engine TEXT NOT NULL DEFAULT '',
                    chosen_variant TEXT NOT NULL DEFAULT '',
                    chosen_psm INTEGER,
                    selection_reason TEXT NOT NULL DEFAULT '',
                    preset_detected TEXT NOT NULL DEFAULT '',
                    preset_used TEXT NOT NULL DEFAULT '',
                    chrome_json TEXT NOT NULL DEFAULT '{}',
                    engines_json TEXT NOT NULL DEFAULT '[]',
                    quiz_json TEXT NOT NULL DEFAULT '{}',
                    duplicate_of_image_id TEXT,
                    duplicate_of_filename TEXT NOT NULL DEFAULT '',
                    duplicate_reason TEXT NOT NULL DEFAULT '',
                    overrides_json TEXT NOT NULL DEFAULT '{}',
                    processing_ms INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (batch_id) REFERENCES batches(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_images_batch_order
                    ON images(batch_id, sort_order);
                CREATE INDEX IF NOT EXISTS idx_images_status
                    ON images(batch_id, status);
                """
            )

    def create_batch(
        self, batch_id: str, name: str, settings: Dict[str, Any], total_count: int
    ) -> None:
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO batches (id, name, status, settings_json, total_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (batch_id, name, "queued", json.dumps(settings, ensure_ascii=False), total_count, now, now),
            )

    def update_batch_status(self, batch_id: str, status: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE batches SET status = ?, updated_at = ? WHERE id = ?",
                (status, utc_now(), batch_id),
            )

    def update_batch_settings(self, batch_id: str, settings: Dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE batches SET settings_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(settings, ensure_ascii=False), utc_now(), batch_id),
            )

    def get_batch(self, batch_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["settings"] = json.loads(d.pop("settings_json") or "{}")
        return d

    def list_batches(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT b.*,
                    SUM(CASE WHEN i.status IN ('done', 'no-text', 'needs-review') THEN 1 ELSE 0 END) AS done_count,
                    SUM(CASE WHEN i.status = 'needs-review' THEN 1 ELSE 0 END) AS review_count,
                    SUM(CASE WHEN i.status = 'failed' THEN 1 ELSE 0 END) AS failed_count,
                    SUM(CASE WHEN i.status IN ('queued', 'processing') THEN 1 ELSE 0 END) AS pending_count
                FROM batches b
                LEFT JOIN images i ON i.batch_id = b.id
                GROUP BY b.id
                ORDER BY b.created_at DESC
                """
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["settings"] = json.loads(d.pop("settings_json") or "{}")
            out.append(d)
        return out

    def insert_image(self, record: Dict[str, Any]) -> None:
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO images (
                    id, batch_id, sort_order, original_filename, server_filename,
                    thumb_filename, sha256, width, height, size_bytes, status,
                    duplicate_of_image_id, duplicate_of_filename, duplicate_reason,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["batch_id"],
                    record["sort_order"],
                    record["original_filename"],
                    record["server_filename"],
                    record["thumb_filename"],
                    record["sha256"],
                    record["width"],
                    record["height"],
                    record["size_bytes"],
                    record.get("status", "queued"),
                    record.get("duplicate_of_image_id"),
                    record.get("duplicate_of_filename", ""),
                    record.get("duplicate_reason", ""),
                    now,
                    now,
                ),
            )

    def mark_image_processing(self, image_id: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE images SET status = 'processing', error_message = '', updated_at = ? WHERE id = ?",
                (utc_now(), image_id),
            )

    def save_image_ocr_result(
        self,
        image_id: str,
        res: Dict[str, Any],
        quiz: Dict[str, Any],
        processing_ms: int,
        reset_edit: bool = False,
    ) -> None:
        with self.connect() as conn:
            if reset_edit:
                conn.execute(
                    """
                    UPDATE images SET
                        status = ?, error_message = '', extracted_text = ?,
                        edited_text = NULL, is_edited = 0,
                        mean_confidence = ?, needs_review = ?,
                        review_reasons_json = ?, flagged_lines_json = ?, hidden_noise_json = ?,
                        chosen_engine = ?, chosen_variant = ?, chosen_psm = ?,
                        selection_reason = ?, preset_detected = ?, preset_used = ?,
                        chrome_json = ?, engines_json = ?, quiz_json = ?,
                        processing_ms = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        res["status"],
                        res["text"],
                        float(res.get("mean_confidence", 0.0)),
                        1 if res.get("needs_review") else 0,
                        json.dumps(res.get("review_reasons", []), ensure_ascii=False),
                        json.dumps(res.get("flagged_lines", []), ensure_ascii=False),
                        json.dumps(res.get("hidden_noise_lines", []), ensure_ascii=False),
                        res.get("chosen_engine", ""),
                        res.get("chosen_variant", ""),
                        res.get("chosen_psm"),
                        res.get("selection_reason", ""),
                        res.get("preset_detected", ""),
                        res.get("preset_used", ""),
                        json.dumps(res.get("chrome", {}), ensure_ascii=False),
                        json.dumps(res.get("engines", []), ensure_ascii=False),
                        json.dumps(quiz, ensure_ascii=False),
                        processing_ms,
                        utc_now(),
                        image_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE images SET
                        status = ?, error_message = '', extracted_text = ?,
                        mean_confidence = ?, needs_review = ?,
                        review_reasons_json = ?, flagged_lines_json = ?, hidden_noise_json = ?,
                        chosen_engine = ?, chosen_variant = ?, chosen_psm = ?,
                        selection_reason = ?, preset_detected = ?, preset_used = ?,
                        chrome_json = ?, engines_json = ?, quiz_json = ?,
                        processing_ms = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        res["status"],
                        res["text"],
                        float(res.get("mean_confidence", 0.0)),
                        1 if res.get("needs_review") else 0,
                        json.dumps(res.get("review_reasons", []), ensure_ascii=False),
                        json.dumps(res.get("flagged_lines", []), ensure_ascii=False),
                        json.dumps(res.get("hidden_noise_lines", []), ensure_ascii=False),
                        res.get("chosen_engine", ""),
                        res.get("chosen_variant", ""),
                        res.get("chosen_psm"),
                        res.get("selection_reason", ""),
                        res.get("preset_detected", ""),
                        res.get("preset_used", ""),
                        json.dumps(res.get("chrome", {}), ensure_ascii=False),
                        json.dumps(res.get("engines", []), ensure_ascii=False),
                        json.dumps(quiz, ensure_ascii=False),
                        processing_ms,
                        utc_now(),
                        image_id,
                    ),
                )

    def mark_image_failed(self, image_id: str, error_message: str) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE images SET status = 'failed', error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (error_message[:500], utc_now(), image_id),
            )

    def update_image_edit(
        self,
        image_id: str,
        edited_text: str,
        quiz: Dict[str, Any],
        needs_review: Optional[bool] = None,
    ) -> None:
        with self.connect() as conn:
            if needs_review is None:
                conn.execute(
                    """
                    UPDATE images SET edited_text = ?, is_edited = 1, quiz_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (edited_text, json.dumps(quiz, ensure_ascii=False), utc_now(), image_id),
                )
            else:
                new_status = "needs-review" if needs_review else ("no-text" if not edited_text.strip() else "done")
                conn.execute(
                    """
                    UPDATE images SET edited_text = ?, is_edited = 1, quiz_json = ?,
                        needs_review = ?, status = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        edited_text,
                        json.dumps(quiz, ensure_ascii=False),
                        1 if needs_review else 0,
                        new_status,
                        utc_now(),
                        image_id,
                    ),
                )

    def switch_image_engine(
        self,
        image_id: str,
        engine_entry: Dict[str, Any],
        new_text: str,
        quiz: Dict[str, Any],
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE images SET
                    extracted_text = ?,
                    edited_text = NULL,
                    is_edited = 0,
                    chosen_engine = ?,
                    chosen_variant = ?,
                    chosen_psm = ?,
                    mean_confidence = ?,
                    selection_reason = ?,
                    quiz_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    new_text,
                    str(engine_entry.get("engine", "")),
                    str(engine_entry.get("variant", "")),
                    engine_entry.get("psm"),
                    float(engine_entry.get("mean_confidence", 0.0)),
                    f"Switched by user to {engine_entry.get('engine')} ({engine_entry.get('variant')})",
                    json.dumps(quiz, ensure_ascii=False),
                    utc_now(),
                    image_id,
                ),
            )

    def update_image_overrides(self, image_id: str, overrides: Dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE images SET overrides_json = ?, status = 'queued', error_message = '', updated_at = ? WHERE id = ?",
                (json.dumps(overrides, ensure_ascii=False), utc_now(), image_id),
            )

    def update_image_duplicate(
        self,
        image_id: str,
        dup_of_id: Optional[str],
        dup_of_filename: str,
        dup_reason: str,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE images
                SET duplicate_of_image_id = ?, duplicate_of_filename = ?, duplicate_reason = ?, updated_at = ?
                WHERE id = ?
                """,
                (dup_of_id, dup_of_filename, dup_reason, utc_now(), image_id),
            )

    def _hydrate_image(self, row: sqlite3.Row, include_engines: bool = True) -> Dict[str, Any]:
        d = dict(row)
        d["is_edited"] = bool(d["is_edited"])
        d["needs_review"] = bool(d["needs_review"])
        d["review_reasons"] = json.loads(d.pop("review_reasons_json") or "[]")
        d["flagged_lines"] = json.loads(d.pop("flagged_lines_json") or "[]")
        d["hidden_noise_lines"] = json.loads(d.pop("hidden_noise_json") or "[]")
        d["chrome"] = json.loads(d.pop("chrome_json") or "{}")
        d["quiz"] = json.loads(d.pop("quiz_json") or "{}")
        d["overrides"] = json.loads(d.pop("overrides_json") or "{}")
        engines_raw = d.pop("engines_json") or "[]"
        if include_engines:
            d["engines"] = json.loads(engines_raw)
        d["active_text"] = d["edited_text"] if d["is_edited"] and d["edited_text"] is not None else d["extracted_text"]
        return d

    def get_image(self, image_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        return self._hydrate_image(row, include_engines=True) if row else None

    def list_batch_images(
        self, batch_id: str, include_engines: bool = False
    ) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM images WHERE batch_id = ? ORDER BY sort_order ASC",
                (batch_id,),
            ).fetchall()
        return [self._hydrate_image(r, include_engines=include_engines) for r in rows]

    def reset_interrupted_jobs(self) -> List[str]:
        """Reset images stuck in 'processing' back to 'queued' on server restart, returning affected batch IDs."""
        with self.connect() as conn:
            conn.execute(
                "UPDATE images SET status = 'queued', updated_at = ? WHERE status = 'processing'",
                (utc_now(),),
            )
            rows = conn.execute(
                "SELECT DISTINCT batch_id FROM images WHERE status = 'queued' ORDER BY batch_id"
            ).fetchall()
            batch_ids = [r["batch_id"] for r in rows]
            for bid in batch_ids:
                conn.execute(
                    "UPDATE batches SET status = 'queued', updated_at = ? WHERE id = ?",
                    (utc_now(), bid),
                )
        return batch_ids

    def requeue_image(self, image_id: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE images SET status = 'queued', error_message = '', updated_at = ? WHERE id = ?",
                (utc_now(), image_id),
            )

    def requeue_batch(self, batch_id: str) -> List[str]:
        with self.connect() as conn:
            conn.execute(
                "UPDATE images SET status = 'queued', error_message = '', updated_at = ? WHERE batch_id = ?",
                (utc_now(), batch_id),
            )
            conn.execute(
                "UPDATE batches SET status = 'queued', updated_at = ? WHERE id = ?",
                (utc_now(), batch_id),
            )
            rows = conn.execute(
                "SELECT id FROM images WHERE batch_id = ? ORDER BY sort_order ASC",
                (batch_id,),
            ).fetchall()
        return [r["id"] for r in rows]

    def delete_image(self, image_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
            if not row:
                return None
            img = dict(row)
            conn.execute("DELETE FROM images WHERE id = ?", (image_id,))
            conn.execute(
                "UPDATE batches SET total_count = (SELECT COUNT(*) FROM images WHERE batch_id = ?), updated_at = ? WHERE id = ?",
                (img["batch_id"], utc_now(), img["batch_id"]),
            )
        return img

    def delete_batch(self, batch_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM images WHERE batch_id = ?", (batch_id,)).fetchall()
            imgs = [dict(r) for r in rows]
            conn.execute("DELETE FROM batches WHERE id = ?", (batch_id,))
        return imgs

    def clear_all(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM images").fetchall()
            imgs = [dict(r) for r in rows]
            conn.execute("DELETE FROM images")
            conn.execute("DELETE FROM batches")
        return imgs
