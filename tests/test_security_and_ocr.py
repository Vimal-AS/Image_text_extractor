"""Comprehensive pytest suite for input security, EXIF, NFC, OCR fallback, Vision AI, and chrome removal."""

from __future__ import annotations

import io
import json
import unicodedata
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from app.config import load_config
from app.ocr_engines import EngineResult, LineResult, choose_best_candidate, run_vision_ai, validate_vision_output
from app.pipeline import PipelineOptions, run_image_pipeline
from app.postprocess import postprocess_ocr
from app.quiz_parser import parse_quiz_structure
from app.security import ValidationError, resolve_safe_path, validate_and_load_image


FIXTURE_IMG = (
    Path("tests")
    / "fixtures"
    / "Screenshot_2026-12-08-20-06-24-151_in.gov.tnsedstudent.tnemis.jpg"
)


def _img_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_upload_validation_valid_formats():
    base = Image.new("RGB", (60, 40), color=(255, 255, 255))
    for ext, fmt in [
        (".png", "PNG"),
        (".jpg", "JPEG"),
        (".jpeg", "JPEG"),
        (".webp", "WEBP"),
        (".bmp", "BMP"),
        (".tiff", "TIFF"),
    ]:
        val = validate_and_load_image(_img_bytes(base, fmt), f"sample{ext}")
        assert val.width == 60
        assert val.height == 40


def test_upload_validation_rejects_bad_inputs():
    # Empty
    with pytest.raises(ValidationError, match="empty"):
        validate_and_load_image(b"", "empty.png")

    # Wrong extension
    with pytest.raises(ValidationError, match="Unsupported extension"):
        validate_and_load_image(b"hello", "notes.txt")

    # Spoofed extension (JPEG bytes named .png)
    jpg_bytes = _img_bytes(Image.new("RGB", (30, 30), "white"), "JPEG")
    with pytest.raises(ValidationError, match="does not match extension"):
        validate_and_load_image(jpg_bytes, "spoofed.png")

    # Corrupted PNG header + garbage body
    with pytest.raises(ValidationError, match="Corrupted"):
        validate_and_load_image(b"\x89PNG\r\n\x1a\nbad-truncated-data", "broken.png")

    # Oversized file
    with pytest.raises(ValidationError, match="exceeds maximum"):
        validate_and_load_image(jpg_bytes, "big.jpg", max_bytes=100)

    # Huge dimensions
    wide = Image.new("RGB", (200, 100), "white")
    with pytest.raises(ValidationError, match="dimensions"):
        validate_and_load_image(_img_bytes(wide, "PNG"), "wide.png", max_dim=150)


def test_path_traversal_blocked(tmp_path):
    with pytest.raises(ValidationError, match="traversal"):
        resolve_safe_path(tmp_path, "..", "secret.txt")
    with pytest.raises(ValidationError, match="Invalid path"):
        resolve_safe_path(tmp_path, "bad\x00name.txt")


def test_exif_orientation_transposed():
    # Create portrait-looking image stored rotated with EXIF Orientation=6 (90 CW)
    img = Image.new("RGB", (120, 60), "white")
    exif = img.getexif()
    exif[274] = 6  # Orientation: Rotate 90 CW
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    val = validate_and_load_image(buf.getvalue(), "rotated.jpg")
    # After EXIF transpose, width/height swap to 60x120
    assert (val.width, val.height) == (60, 120)


def test_nfc_normalization_preserved():
    # Construct decomposed NFD-like sequence using combining dot / Latin or Tamil NFC check
    raw_text = "e\u0301 \u0b95\u0bc6\u0bbe"  # NFD e+acute and decomposed Tamil vowel
    cand = EngineResult(
        engine="tesseract",
        variant="original",
        psm=6,
        text=raw_text,
        lines=[LineResult(text=raw_text, confidence=92.0)],
        mean_confidence=92.0,
        sanity_score=1.0,
        agreement_score=1.0,
        total_score=95.0,
        chosen=True,
    )
    post = postprocess_ocr(cand, [cand])
    assert post.text == unicodedata.normalize("NFC", raw_text)


def test_no_text_blank_image_returns_empty():
    cfg = load_config()
    blank = Image.new("RGB", (400, 300), color=(255, 255, 255))
    res = run_image_pipeline(
        blank, cfg, PipelineOptions(chrome_mode="everything", use_easyocr=False)
    )
    assert res["status"] == "no-text"
    assert res["text"] == ""


def test_chrome_removal_and_fixture_ground_truth():
    cfg = load_config()
    val = validate_and_load_image(FIXTURE_IMG.read_bytes(), FIXTURE_IMG.name)
    res_content = run_image_pipeline(
        val.image, cfg, PipelineOptions(chrome_mode="content_only", use_easyocr=False)
    )
    assert "சந்ததிகள் தொடர்ந்து வாழ்வது" in res_content["text"]
    assert "__________" in res_content["text"]
    assert "1. இனப்பெருக்கம்" in res_content["text"]
    for forbidden in ("8:06", "Home", "Courses", "QR Code", "Quiz", "Explore"):
        assert forbidden not in res_content["text"]
    assert res_content["chrome"]["item_number"]["current"] == 1
    assert res_content["chrome"]["item_number"]["total"] == 267
    assert res_content["chrome"]["screen_title"] == "அறிவோம் தெளிவோம்"

    res_all = run_image_pipeline(
        val.image, cfg, PipelineOptions(chrome_mode="everything", use_easyocr=False)
    )
    assert "Home" in res_all["text"] or "Quiz" in res_all["text"]


def test_engine_fallback_and_vision_ai_validation():
    # Reject commentary
    ok, _ = validate_vision_output("Here is the text:\nவணக்கம்", "வணக்கம்")
    assert not ok

    # Reject markdown fences
    ok, _ = validate_vision_output("```\nவணக்கம்\n```", "வணக்கம்")
    assert not ok

    # Reject English translation of Tamil OCR
    ok, _ = validate_vision_output(
        "Reproduction ensures continuity of generations.",
        "சந்ததிகள் தொடர்ந்து வாழ்வது மூலம் உறுதி செய்யப்படுகிறது.",
    )
    assert not ok

    # Reject low overlap
    ok, _ = validate_vision_output("முற்றிலும் வேறுபட்ட வாக்கியம்", "சந்ததிகள் தொடர்ந்து வாழ்வது")
    assert not ok

    # Fallback when Vision AI fails or returns commentary via pipeline
    cfg = load_config()
    val = validate_and_load_image(FIXTURE_IMG.read_bytes(), FIXTURE_IMG.name)
    fake_resp = type("Resp", (), {
        "raise_for_status": lambda self: None,
        "json": lambda self: {"candidates": [{"content": {"parts": [{"text": "Here is the translation: Reproduction"}]}}]},
    })()
    with patch("app.ocr_engines.requests.post", return_value=fake_resp):
        from dataclasses import replace
        cfg_v = replace(cfg, vision_ai_api_key="dummy-test-key", vision_ai_provider="gemini")
        res = run_image_pipeline(
            val.image,
            cfg_v,
            PipelineOptions(use_easyocr=False, use_vision_ai=True, vision_consent=True),
        )
    assert res["chosen_engine"] == "tesseract"
    assert any(e["engine"] == "vision_ai" and e["rejected_reason"] for e in res["engines"])


def test_quiz_parser_structured_and_unclear_fallback():
    parsed = parse_quiz_structure(
        "சந்ததிகள் தொடர்ந்து வாழ்வது __________ மூலம் உறுதி செய்யப்படுகிறது.\n\n1. இனப்பெருக்கம்",
        chrome={"item_number": {"raw": "1 / 267"}, "screen_title": "அறிவோம் தெளிவோம்"},
    )
    assert parsed["structured"] is True
    assert parsed["item_number"] == "1 / 267"
    assert parsed["screen_title"] == "அறிவோம் தெளிவோம்"
    assert "__________" in parsed["question"]
    assert parsed["options"] == ["1. இனப்பெருக்கம்"]

    unclear = parse_quiz_structure("வெறும் பத்தி உரை மட்டுமே உள்ளது.")
    assert unclear["structured"] is False
    assert unclear["options"] == []
    assert unclear["plain_text"] == "வெறும் பத்தி உரை மட்டுமே உள்ளது."
