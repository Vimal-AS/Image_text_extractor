"""Batch completeness (missing/duplicate counter numbers) and consecutive duplicate checks."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Dict, List


def _norm_compare(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", " ", nfc).strip()


def analyze_batch_completeness(images: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Detect missing and duplicated item numbers (e.g. 'n / 267') across a batch,
    without modifying or deleting any images.
    """
    seen: Dict[int, List[str]] = {}
    totals: List[int] = []

    for img in images:
        chrome = img.get("chrome") or {}
        item_info = chrome.get("item_number")
        if isinstance(item_info, dict) and "current" in item_info and "total" in item_info:
            try:
                cur = int(item_info["current"])
                tot = int(item_info["total"])
            except (TypeError, ValueError):
                continue
            if 1 <= cur <= tot:
                seen.setdefault(cur, []).append(img["original_filename"])
                totals.append(tot)

    if not seen or not totals:
        return {
            "has_counters": False,
            "expected_total": None,
            "found_count": 0,
            "missing_items": [],
            "duplicate_items": [],
        }

    expected_total = Counter(totals).most_common(1)[0][0]
    missing = [n for n in range(1, expected_total + 1) if n not in seen]
    duplicates = [
        {"item_number": n, "files": files}
        for n, files in sorted(seen.items())
        if len(files) > 1
    ]

    return {
        "has_counters": True,
        "expected_total": expected_total,
        "found_count": len(seen),
        "missing_items": missing,
        "duplicate_items": duplicates,
    }


def detect_consecutive_text_duplicates(db, batch_id: str) -> None:
    """
    Flag consecutive images in batch sort order that have identical non-empty text
    (unless already flagged as an exact SHA-256 duplicate). Never deletes images.
    """
    images = db.list_batch_images(batch_id, include_engines=False)
    prev_id: str | None = None
    prev_file: str = ""
    prev_norm: str = ""

    for img in images:
        cur_norm = _norm_compare(img.get("active_text", ""))
        if img.get("duplicate_reason") == "exact_hash":
            # Keep exact_hash flag intact
            if cur_norm:
                prev_id = img["id"]
                prev_file = img["original_filename"]
                prev_norm = cur_norm
            continue

        if cur_norm and prev_norm and cur_norm == prev_norm and prev_id is not None:
            db.update_image_duplicate(
                img["id"],
                prev_id,
                prev_file,
                "consecutive_text",
            )
        else:
            # Clear stale consecutive_text flag if text changed after edit/re-run
            if img.get("duplicate_reason") == "consecutive_text":
                db.update_image_duplicate(img["id"], None, "", "")

        if cur_norm:
            prev_id = img["id"]
            prev_file = img["original_filename"]
            prev_norm = cur_norm
