# TamilOCR Batch — Test Report (Measured Results Only)

All tests below were executed after the final code edits.

## 1. Backend Functional, Security, OCR & Batch Suite (`pytest`)
- **Command**:
  `.\.venv\Scripts\python.exe -m pytest tests/test_security_and_ocr.py tests/test_batch_and_exports.py tests/test_phase3_smoke.py -v`
- **Result**: **`13 passed in 239.30s (0:03:59)`** (`exit code 0`)

| Test | Scope Verified | Status |
|---|---|---|
| `test_upload_validation_valid_formats` | PNG, JPG, JPEG, WEBP, BMP, TIFF magic-byte + Pillow validation | PASSED |
| `test_upload_validation_rejects_bad_inputs` | Empty, wrong extension, spoofed extension, corrupted data, >max_bytes, >max_dim | PASSED |
| `test_path_traversal_blocked` | `..` traversal & null-byte path rejection | PASSED |
| `test_exif_orientation_transposed` | EXIF Orientation=6 (`90°`) transposed to upright dimensions | PASSED |
| `test_nfc_normalization_preserved` | NFD decomposed input normalized to NFC | PASSED |
| `test_no_text_blank_image_returns_empty` | Blank image returns `status="no-text"` and `""` | PASSED |
| `test_chrome_removal_and_fixture_ground_truth` | Fixture ground truth (`சந்ததிகள் தொடர்ந்து வாழ்வது __________ மூலம் உறுதி செய்யப்படுகிறது.`, `1. இனப்பெருக்கம்`, `item_number=1/267`, `screen_title=அறிவோம் தெளிவோம்`), clock/battery/bottom menu excluded in `content_only` and included in `everything` | PASSED |
| `test_engine_fallback_and_vision_ai_validation` | Vision AI validator rejects commentary, markdown fences, English translation, and low word/char overlap; falls back to Tesseract | PASSED |
| `test_quiz_parser_structured_and_unclear_fallback` | Quiz option splitting + plain-text fallback when unclear | PASSED |
| `test_completeness_missing_and_duplicate_counters` | Missing (`2, 4`) and duplicate (`1`) item-number reporting | PASSED |
| `test_consecutive_duplicate_detection_and_restart_resume` | Restart resets `processing` -> `queued` and detects `consecutive_text` duplicates | PASSED |
| `test_300_image_batch_with_corrupted_file_and_bounded_memory` | 300-image batch (`worker_count=3`, `use_easyocr=False`) with 1 corrupted file on disk completes 299 valid + 1 failed (`UnidentifiedImageError`) with bounded RSS growth (`< 250 MB`) | PASSED |
| `test_phase3_api_batch_worker_and_exports` | `/api/health`, natural sort, exact-hash duplicate flag, edit, clear, and Tamil Unicode integrity across `TXT`, `CSV` (UTF-8 BOM), `JSON`, `DOCX`, `ZIP` | PASSED |

---

## 2. Headless Playwright End-to-End UI Suite
- **Command**:
  `.\.venv\Scripts\python.exe -m pytest tests/test_e2e_playwright.py -v`
- **Browser**: Microsoft Edge `158.0.4370.61` (`channel="msedge"`, `headless=True`)
- **Result**: **`1 passed in 110.25s (0:01:50)`** (`exit code 0`, `console_errors=[]`, `page_errors=[]`)
- **Verified Flows**:
  - Multi-file upload (`01_q1.jpg`, `02_q1_dup.jpg`, `03_blank.png`) and live progress polling (`3 / 3 (100%)`)
  - Filters (`no-text`, `duplicates`, `all`) and Tamil text search (`இனப்பெருக்கம்`)
  - Global crop sliders (`10.5%` / `13.5%`) + batch re-run
  - All exports downloaded (`TXT`, `CSV` with UTF-8 BOM `\xef\xbb\xbf` & Tamil text intact, `JSON`, `DOCX`, `ZIP`)
  - Review view: Tamil text rendering, zoom (`125%`), rotate, flagged line click, engine switcher, edit & save (`edited` badge), Next/Prev navigation, per-image re-run OCR
  - Mobile viewport (`390x844`) with zero horizontal overflow
  - `Clear All Data` with confirm dialog

---

## 3. Accuracy Benchmark Summary (from `ACCURACY_REPORT.md`)
- **Sample real fixture** (`tests/fixtures/Screenshot_2026-12-08-20-06-24-151_in.gov.tnsedstudent.tnemis.jpg`): Grapheme CER = `0.0000`, WER = `0.0000`, Chrome leaks = `0`.
- **Synthetic screenshots (12 images)**: Pipeline Mean CER = `0.0782`, Mean WER = `0.1149`, Counter accuracy = `100.0%`, Chrome leaks = `0`.
- **Synthetic degraded photos (6 images)**: `photo` preset Mean CER = `0.1337` (WER `0.1789`) vs `screenshot` preset Mean CER = `0.4302` (WER `0.7509`).

---

## 4. Known Limitations
- **Handwriting, severe blur, curved/folded pages, extreme low light, and very small low-DPI text** can still cause missed or misread Tamil characters.
- **No 100% accuracy guarantee**: Always inspect flagged (`needs-review`) items in the Review screen.
- **Synthetic vs. real-world accuracy**: Synthetic benchmark accuracy does not equal real-world accuracy across unseen apps, fonts, or camera conditions.
- **CPU performance**: EasyOCR runs on CPU when no CUDA GPU is present; the 300-image batch test verified Tesseract-only mode (`use_easyocr=False`) to complete within laptop CPU test bounds.
