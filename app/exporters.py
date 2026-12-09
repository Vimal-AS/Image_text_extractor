"""Verified batch and single-image exporters (TXT, CSV w/ BOM, JSON, DOCX, ZIP)."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from typing import Any, Dict, List

from docx import Document
from docx.shared import Pt


def export_single_txt(image: Dict[str, Any]) -> bytes:
    text = image.get("active_text", "") or ""
    return text.encode("utf-8")


def export_combined_txt(batch: Dict[str, Any], images: List[Dict[str, Any]]) -> bytes:
    sections: List[str] = []
    for idx, img in enumerate(images, 1):
        chrome = img.get("chrome") or {}
        item_raw = (chrome.get("item_number") or {}).get("raw", "")
        title = chrome.get("screen_title") or ""
        header = f"=== [{idx}] {img['original_filename']}"
        if item_raw:
            header += f" | Item: {item_raw}"
        if title:
            header += f" | Title: {title}"
        header += " ==="
        body = img.get("active_text", "") or "[No text found]"
        sections.append(f"{header}\n{body}")
    return ("\n\n".join(sections) + "\n").encode("utf-8")


def export_csv_bom(images: List[Dict[str, Any]]) -> bytes:
    """Export CSV with UTF-8 BOM (utf-8-sig) so Tamil renders cleanly in Microsoft Excel."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "file",
            "item_number",
            "screen_title",
            "question",
            "option_1",
            "option_2",
            "option_3",
            "option_4",
            "option_5",
            "option_6",
            "confidence",
            "needs_review",
        ]
    )
    for img in images:
        quiz = img.get("quiz") or {}
        chrome = img.get("chrome") or {}
        item_num = quiz.get("item_number") or (chrome.get("item_number") or {}).get("raw") or ""
        screen_title = quiz.get("screen_title") or chrome.get("screen_title") or ""
        question = quiz.get("question") or (img.get("active_text", "") if not quiz.get("structured") else "")
        options = list(quiz.get("options") or [])
        padded_opts = (options + [""] * 6)[:6]
        writer.writerow(
            [
                img["original_filename"],
                item_num,
                screen_title,
                question,
                *padded_opts,
                round(float(img.get("mean_confidence", 0.0)), 2),
                bool(img.get("needs_review")),
            ]
        )
    return buf.getvalue().encode("utf-8-sig")


def export_json_bytes(
    batch: Dict[str, Any], images: List[Dict[str, Any]], completeness: Dict[str, Any]
) -> bytes:
    payload = {
        "batch": {
            "id": batch["id"],
            "name": batch["name"],
            "status": batch["status"],
            "total_count": batch["total_count"],
            "created_at": batch["created_at"],
        },
        "completeness": completeness,
        "images": [
            {
                "id": img["id"],
                "filename": img["original_filename"],
                "status": img["status"],
                "text": img.get("active_text", ""),
                "is_edited": bool(img.get("is_edited")),
                "mean_confidence": img.get("mean_confidence", 0.0),
                "needs_review": bool(img.get("needs_review")),
                "review_reasons": img.get("review_reasons", []),
                "chosen_engine": img.get("chosen_engine", ""),
                "selection_reason": img.get("selection_reason", ""),
                "chrome": img.get("chrome", {}),
                "quiz": img.get("quiz", {}),
                "duplicate_of": img.get("duplicate_of_filename", ""),
                "duplicate_reason": img.get("duplicate_reason", ""),
                "hidden_noise_lines": img.get("hidden_noise_lines", []),
            }
            for img in images
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def export_docx_bytes(batch: Dict[str, Any], images: List[Dict[str, Any]]) -> bytes:
    doc = Document()
    title_p = doc.add_heading(f"TamilOCR Batch: {batch['name']}", level=0)
    for run in title_p.runs:
        run.font.name = "Nirmala UI"

    meta = doc.add_paragraph(f"Total images: {len(images)}")
    for run in meta.runs:
        run.font.name = "Nirmala UI"
        run.font.size = Pt(10)

    for idx, img in enumerate(images, 1):
        chrome = img.get("chrome") or {}
        item_raw = (chrome.get("item_number") or {}).get("raw", "")
        heading_txt = f"{idx}. {img['original_filename']}" + (f" ({item_raw})" if item_raw else "")
        h = doc.add_heading(heading_txt, level=2)
        for run in h.runs:
            run.font.name = "Nirmala UI"

        screen_title = chrome.get("screen_title")
        if screen_title:
            sp = doc.add_paragraph()
            r = sp.add_run(f"Screen Title: {screen_title}")
            r.italic = True
            r.font.name = "Nirmala UI"
            r.font.size = Pt(9.5)

        body = img.get("active_text", "") or "[No text found]"
        for line in body.splitlines():
            p = doc.add_paragraph()
            run = p.add_run(line)
            run.font.name = "Nirmala UI"
            run.font.size = Pt(11)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def export_zip_bytes(
    batch: Dict[str, Any], images: List[Dict[str, Any]], completeness: Dict[str, Any]
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("combined.txt", export_combined_txt(batch, images))
        zf.writestr("results.csv", export_csv_bom(images))
        zf.writestr("results.json", export_json_bytes(batch, images, completeness))
        zf.writestr("results.docx", export_docx_bytes(batch, images))
        for idx, img in enumerate(images, 1):
            safe_stem = f"{idx:03d}_{img['original_filename']}.txt"
            zf.writestr(f"per_image/{safe_stem}", export_single_txt(img))
    return buf.getvalue()
