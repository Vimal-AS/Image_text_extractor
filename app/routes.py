"""Flask REST API routes for TamilOCR Batch."""

from __future__ import annotations

import io
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List

from flask import Blueprint, Flask, current_app, jsonify, render_template, request, send_file
from PIL import Image

from app.chrome import detect_chrome_bounds
from app.completeness import analyze_batch_completeness, detect_consecutive_text_duplicates
from app.config import AppConfig
from app.db import Database
from app.exporters import (
    export_combined_txt,
    export_csv_bom,
    export_docx_bytes,
    export_json_bytes,
    export_single_txt,
    export_zip_bytes,
)
from app.quiz_parser import parse_quiz_structure
from app.security import (
    ValidationError,
    generate_server_filename,
    natural_sort_key,
    resolve_safe_path,
    validate_and_load_image,
)
from app.worker import BatchWorkerManager


api_bp = Blueprint("api", __name__)
UUID_RE = re.compile(r"^[a-f0-9]{32}$")


def _cfg() -> AppConfig:
    return current_app.config["APP_CFG"]


def _db() -> Database:
    return current_app.config["APP_DB"]


def _worker() -> BatchWorkerManager:
    return current_app.config["APP_WORKER"]


def _valid_id(val: str) -> bool:
    return bool(UUID_RE.fullmatch(val or ""))


def _make_thumbnail(rgb_image: Image.Image, dest_path: Path) -> None:
    thumb = rgb_image.copy()
    thumb.thumbnail((320, 480), Image.Resampling.LANCZOS)
    thumb.save(dest_path, format="JPEG", quality=82)
    thumb.close()


@api_bp.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@api_bp.route("/api/health", methods=["GET"])
def health():
    cfg = _cfg()
    tess_ok = os.path.isfile(cfg.tesseract_cmd)
    tam_ok = (cfg.tessdata_dir / "tam.traineddata").is_file()
    eng_ok = (cfg.tessdata_dir / "eng.traineddata").is_file()
    return jsonify(
        {
            "ok": True,
            "tesseract_available": tess_ok,
            "tessdata_tam": tam_ok,
            "tessdata_eng": eng_ok,
            "vision_ai_configured": bool(cfg.vision_ai_api_key),
            "vision_ai_provider": cfg.vision_ai_provider if cfg.vision_ai_api_key else "",
            "limits": {
                "max_file_size_mb": cfg.max_file_size_mb,
                "max_batch_files": cfg.max_batch_files,
                "max_image_dim": cfg.max_image_dim,
            },
        }
    )


@api_bp.route("/api/batches", methods=["GET"])
def list_batches():
    return jsonify({"batches": _db().list_batches()})


@api_bp.route("/api/batches", methods=["POST"])
def create_batch():
    cfg = _cfg()
    db = _db()
    worker = _worker()

    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No image files provided."}), 400
    if len(files) > cfg.max_batch_files:
        return (
            jsonify(
                {
                    "error": f"Batch exceeds maximum limit of {cfg.max_batch_files} files."
                }
            ),
            400,
        )

    settings_raw = request.form.get("settings", "{}")
    try:
        settings = json.loads(settings_raw) if settings_raw else {}
    except json.JSONDecodeError:
        return jsonify({"error": "Invalid settings JSON."}), 400

    # Enforce Vision AI explicit consent & key requirement
    use_vision = bool(settings.get("use_vision_ai", False))
    consent = bool(settings.get("vision_consent", False))
    if use_vision and (not cfg.vision_ai_api_key or not consent):
        settings["use_vision_ai"] = False

    batch_name = (request.form.get("name") or "").strip() or f"Batch {uuid.uuid4().hex[:6]}"
    batch_id = uuid.uuid4().hex

    # Sort uploaded files naturally by filename before validating/storing
    ordered_files = sorted(files, key=lambda f: natural_sort_key(f.filename or ""))

    validation_errors: List[Dict[str, str]] = []
    valid_records: List[Dict[str, Any]] = []
    seen_hashes: Dict[str, Dict[str, str]] = {}

    for fs_file in ordered_files:
        orig_name = Path(fs_file.filename or "").name or "unnamed"
        raw_bytes = fs_file.read()
        try:
            val = validate_and_load_image(
                raw_bytes,
                orig_name,
                max_bytes=cfg.max_file_size_bytes,
                max_dim=cfg.max_image_dim,
            )
        except ValidationError as exc:
            validation_errors.append({"filename": orig_name, "error": str(exc)})
            continue

        img_id = uuid.uuid4().hex
        srv_name = generate_server_filename(val.safe_extension)
        thumb_name = f"{img_id}.jpg"
        srv_path = resolve_safe_path(cfg.upload_dir, srv_name)
        thumb_path = resolve_safe_path(cfg.thumb_dir, thumb_name)

        srv_path.write_bytes(raw_bytes)
        _make_thumbnail(val.image, thumb_path)
        val.image.close()

        dup_id = None
        dup_file = ""
        dup_reason = ""
        if val.sha256 in seen_hashes:
            dup_id = seen_hashes[val.sha256]["id"]
            dup_file = seen_hashes[val.sha256]["filename"]
            dup_reason = "exact_hash"
        else:
            seen_hashes[val.sha256] = {"id": img_id, "filename": val.original_filename}

        valid_records.append(
            {
                "id": img_id,
                "batch_id": batch_id,
                "sort_order": len(valid_records) + 1,
                "original_filename": val.original_filename,
                "server_filename": srv_name,
                "thumb_filename": thumb_name,
                "sha256": val.sha256,
                "width": val.width,
                "height": val.height,
                "size_bytes": val.size_bytes,
                "status": "queued",
                "duplicate_of_image_id": dup_id,
                "duplicate_of_filename": dup_file,
                "duplicate_reason": dup_reason,
            }
        )

    if not valid_records:
        return (
            jsonify(
                {
                    "error": "No valid images in upload.",
                    "validation_errors": validation_errors,
                }
            ),
            400,
        )

    db.create_batch(batch_id, batch_name, settings, len(valid_records))
    for rec in valid_records:
        db.insert_image(rec)
    worker.enqueue_batch(batch_id)

    return (
        jsonify(
            {
                "batch_id": batch_id,
                "name": batch_name,
                "accepted_count": len(valid_records),
                "rejected_count": len(validation_errors),
                "validation_errors": validation_errors,
            }
        ),
        201,
    )


@api_bp.route("/api/batches/<batch_id>", methods=["GET"])
def get_batch(batch_id: str):
    if not _valid_id(batch_id):
        return jsonify({"error": "Invalid batch ID."}), 400
    db = _db()
    batch = db.get_batch(batch_id)
    if not batch:
        return jsonify({"error": "Batch not found."}), 404

    all_images = db.list_batch_images(batch_id, include_engines=False)
    completeness = analyze_batch_completeness(all_images)

    done_imgs = [i for i in all_images if i["status"] in ("done", "no-text", "needs-review")]
    failed_imgs = [i for i in all_images if i["status"] == "failed"]
    pending_imgs = [i for i in all_images if i["status"] in ("queued", "processing")]
    avg_ms = (
        sum(i["processing_ms"] for i in done_imgs if i["processing_ms"] > 0)
        / max(1, sum(1 for i in done_imgs if i["processing_ms"] > 0))
    )
    worker_count = max(1, int(batch["settings"].get("worker_count", _cfg().worker_count)))
    eta_seconds = round((len(pending_imgs) * avg_ms) / 1000.0 / worker_count, 1) if pending_imgs and avg_ms else None

    flt = (request.args.get("filter") or "all").strip().lower()
    query = (request.args.get("q") or "").strip().lower()

    filtered = []
    for img in all_images:
        if flt == "needs-review" and not img["needs_review"]:
            continue
        if flt == "failed" and img["status"] != "failed":
            continue
        if flt == "no-text" and img["status"] != "no-text":
            continue
        if flt == "duplicates" and not img["duplicate_reason"]:
            continue
        if query:
            hay = f"{img['original_filename']}\n{img['active_text']}".lower()
            if query not in hay:
                continue
        filtered.append(img)

    return jsonify(
        {
            "batch": batch,
            "stats": {
                "total": len(all_images),
                "done": sum(1 for i in all_images if i["status"] == "done"),
                "needs_review": sum(1 for i in all_images if i["status"] == "needs-review"),
                "no_text": sum(1 for i in all_images if i["status"] == "no-text"),
                "failed": len(failed_imgs),
                "pending": len(pending_imgs),
                "duplicates": sum(1 for i in all_images if i["duplicate_reason"]),
                "eta_seconds": eta_seconds,
            },
            "completeness": completeness,
            "images": filtered,
        }
    )


@api_bp.route("/api/batches/<batch_id>/settings", methods=["PATCH"])
def update_batch_settings(batch_id: str):
    if not _valid_id(batch_id):
        return jsonify({"error": "Invalid batch ID."}), 400
    db = _db()
    batch = db.get_batch(batch_id)
    if not batch:
        return jsonify({"error": "Batch not found."}), 404
    body = request.get_json(silent=True) or {}
    new_settings = dict(batch["settings"])
    new_settings.update(body)
    cfg = _cfg()
    if new_settings.get("use_vision_ai") and (
        not cfg.vision_ai_api_key or not new_settings.get("vision_consent")
    ):
        new_settings["use_vision_ai"] = False
    db.update_batch_settings(batch_id, new_settings)
    return jsonify({"ok": True, "settings": new_settings})


@api_bp.route("/api/batches/<batch_id>/rerun", methods=["POST"])
def rerun_batch(batch_id: str):
    if not _valid_id(batch_id):
        return jsonify({"error": "Invalid batch ID."}), 400
    db = _db()
    if not db.get_batch(batch_id):
        return jsonify({"error": "Batch not found."}), 404
    db.requeue_batch(batch_id)
    _worker().enqueue_batch(batch_id)
    return jsonify({"ok": True})


@api_bp.route("/api/batches/<batch_id>", methods=["DELETE"])
def delete_batch(batch_id: str):
    if not _valid_id(batch_id):
        return jsonify({"error": "Invalid batch ID."}), 400
    cfg = _cfg()
    imgs = _db().delete_batch(batch_id)
    for img in imgs:
        for base, fname in (
            (cfg.upload_dir, img["server_filename"]),
            (cfg.thumb_dir, img["thumb_filename"]),
        ):
            try:
                p = resolve_safe_path(base, fname)
                if p.exists():
                    p.unlink()
            except Exception:
                pass
    return jsonify({"ok": True, "deleted_images": len(imgs)})


@api_bp.route("/api/data/clear", methods=["POST"])
def clear_all_data():
    cfg = _cfg()
    imgs = _db().clear_all()
    for img in imgs:
        for base, fname in (
            (cfg.upload_dir, img["server_filename"]),
            (cfg.thumb_dir, img["thumb_filename"]),
        ):
            try:
                p = resolve_safe_path(base, fname)
                if p.exists():
                    p.unlink()
            except Exception:
                pass
    return jsonify({"ok": True, "deleted_images": len(imgs)})


@api_bp.route("/api/images/<image_id>", methods=["GET"])
def get_image(image_id: str):
    if not _valid_id(image_id):
        return jsonify({"error": "Invalid image ID."}), 400
    img = _db().get_image(image_id)
    if not img:
        return jsonify({"error": "Image not found."}), 404
    return jsonify({"image": img})


@api_bp.route("/api/images/<image_id>/file", methods=["GET"])
def get_image_file(image_id: str):
    if not _valid_id(image_id):
        return jsonify({"error": "Invalid image ID."}), 400
    img = _db().get_image(image_id)
    if not img:
        return jsonify({"error": "Image not found."}), 404
    p = resolve_safe_path(_cfg().upload_dir, img["server_filename"])
    if not p.is_file():
        return jsonify({"error": "File missing on disk."}), 404
    return send_file(p, download_name=img["original_filename"])


@api_bp.route("/api/images/<image_id>/thumb", methods=["GET"])
def get_image_thumb(image_id: str):
    if not _valid_id(image_id):
        return jsonify({"error": "Invalid image ID."}), 400
    img = _db().get_image(image_id)
    if not img:
        return jsonify({"error": "Image not found."}), 404
    p = resolve_safe_path(_cfg().thumb_dir, img["thumb_filename"])
    if not p.is_file():
        return jsonify({"error": "Thumbnail missing."}), 404
    return send_file(p, mimetype="image/jpeg")


@api_bp.route("/api/images/<image_id>/preview-crop", methods=["POST"])
def preview_crop(image_id: str):
    if not _valid_id(image_id):
        return jsonify({"error": "Invalid image ID."}), 400
    img = _db().get_image(image_id)
    if not img:
        return jsonify({"error": "Image not found."}), 404
    p = resolve_safe_path(_cfg().upload_dir, img["server_filename"])
    if not p.is_file():
        return jsonify({"error": "File missing."}), 404

    body = request.get_json(silent=True) or {}
    import numpy as np
    from PIL import ImageOps

    with Image.open(p) as raw:
        rgb = ImageOps.exif_transpose(raw).convert("RGB")
        arr = np.array(rgb)
    _, auto_top, auto_bot_start, _, auto_detected = detect_chrome_bounds(arr)
    top_pct = body.get("crop_top_pct")
    bot_pct = body.get("crop_bottom_pct")
    eff_top = float(top_pct) if top_pct is not None else auto_top
    eff_bot = float(bot_pct) if bot_pct is not None else round(100.0 - auto_bot_start, 2)
    return jsonify(
        {
            "width": img["width"],
            "height": img["height"],
            "auto_detected": auto_detected,
            "top_pct": eff_top,
            "bottom_pct": eff_bot,
        }
    )


@api_bp.route("/api/images/<image_id>", methods=["PATCH"])
def patch_image(image_id: str):
    if not _valid_id(image_id):
        return jsonify({"error": "Invalid image ID."}), 400
    db = _db()
    img = db.get_image(image_id)
    if not img:
        return jsonify({"error": "Image not found."}), 404

    body = request.get_json(silent=True) or {}
    if "selected_engine_index" in body:
        engines = img.get("engines") or []
        idx = int(body["selected_engine_index"])
        if 0 <= idx < len(engines):
            eng = engines[idx]
            new_text = str(eng.get("text", "")).replace("\u200c", "").strip()
            quiz = parse_quiz_structure(new_text, img.get("chrome"))
            db.switch_image_engine(image_id, eng, new_text, quiz)
            detect_consecutive_text_duplicates(db, img["batch_id"])
    elif "edited_text" in body:
        new_text = str(body["edited_text"])
        quiz = parse_quiz_structure(new_text, img.get("chrome"))
        needs_rev = body.get("needs_review")
        db.update_image_edit(
            image_id,
            new_text,
            quiz,
            needs_review=bool(needs_rev) if needs_rev is not None else None,
        )
        detect_consecutive_text_duplicates(db, img["batch_id"])
    return jsonify({"ok": True, "image": db.get_image(image_id)})


@api_bp.route("/api/images/<image_id>/rerun", methods=["POST"])
def rerun_image(image_id: str):
    if not _valid_id(image_id):
        return jsonify({"error": "Invalid image ID."}), 400
    db = _db()
    img = db.get_image(image_id)
    if not img:
        return jsonify({"error": "Image not found."}), 404
    body = request.get_json(silent=True) or {}
    db.update_image_overrides(image_id, body)
    _worker().enqueue_image(img["batch_id"], image_id, reset_edit=bool(body.get("reset_edit", True)))
    return jsonify({"ok": True})


@api_bp.route("/api/images/<image_id>/retry", methods=["POST"])
def retry_image(image_id: str):
    if not _valid_id(image_id):
        return jsonify({"error": "Invalid image ID."}), 400
    db = _db()
    img = db.get_image(image_id)
    if not img:
        return jsonify({"error": "Image not found."}), 404
    db.requeue_image(image_id)
    _worker().enqueue_image(img["batch_id"], image_id)
    return jsonify({"ok": True})


@api_bp.route("/api/images/<image_id>", methods=["DELETE"])
def delete_image(image_id: str):
    if not _valid_id(image_id):
        return jsonify({"error": "Invalid image ID."}), 400
    cfg = _cfg()
    deleted = _db().delete_image(image_id)
    if not deleted:
        return jsonify({"error": "Image not found."}), 404
    for base, fname in (
        (cfg.upload_dir, deleted["server_filename"]),
        (cfg.thumb_dir, deleted["thumb_filename"]),
    ):
        try:
            p = resolve_safe_path(base, fname)
            if p.exists():
                p.unlink()
        except Exception:
            pass
    detect_consecutive_text_duplicates(_db(), deleted["batch_id"])
    return jsonify({"ok": True})


@api_bp.route("/api/images/<image_id>/export/txt", methods=["GET"])
def export_image_txt(image_id: str):
    if not _valid_id(image_id):
        return jsonify({"error": "Invalid image ID."}), 400
    img = _db().get_image(image_id)
    if not img:
        return jsonify({"error": "Image not found."}), 404
    data = export_single_txt(img)
    dl = f"{Path(img['original_filename']).stem}.txt"
    return send_file(
        io.BytesIO(data),
        mimetype="text/plain; charset=utf-8",
        as_attachment=True,
        download_name=dl,
    )


@api_bp.route("/api/batches/<batch_id>/export/<fmt>", methods=["GET"])
def export_batch(batch_id: str, fmt: str):
    if not _valid_id(batch_id):
        return jsonify({"error": "Invalid batch ID."}), 400
    db = _db()
    batch = db.get_batch(batch_id)
    if not batch:
        return jsonify({"error": "Batch not found."}), 404
    images = db.list_batch_images(batch_id, include_engines=False)
    completeness = analyze_batch_completeness(images)

    fmt_l = fmt.lower()
    if fmt_l == "txt":
        data = export_combined_txt(batch, images)
        mime = "text/plain; charset=utf-8"
        ext = "txt"
    elif fmt_l == "csv":
        data = export_csv_bom(images)
        mime = "text/csv; charset=utf-8"
        ext = "csv"
    elif fmt_l == "json":
        data = export_json_bytes(batch, images, completeness)
        mime = "application/json; charset=utf-8"
        ext = "json"
    elif fmt_l == "docx":
        data = export_docx_bytes(batch, images)
        mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ext = "docx"
    elif fmt_l == "zip":
        data = export_zip_bytes(batch, images, completeness)
        mime = "application/zip"
        ext = "zip"
    else:
        return jsonify({"error": "Unsupported export format."}), 400

    return send_file(
        io.BytesIO(data),
        mimetype=mime,
        as_attachment=True,
        download_name=f"tamilocr_{batch_id[:8]}.{ext}",
    )
