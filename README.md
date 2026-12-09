# TamilOCR Batch

Local offline web application for extracting **Tamil** (and English / mixed Tamil+English) text from up to **300 images per batch** with conservative post-processing, UI-chrome separation, dual local OCR engines, interactive review, and verified exports.

Images stay on your local machine by default (`127.0.0.1`). Vision AI is **off by default** and requires both an environment variable API key and explicit per-batch user consent.

---

## Features
- **Input Validation & Safety**: Magic-byte + Pillow format verification (`PNG`, `JPG`, `JPEG`, `WEBP`, `BMP`, `TIFF`), EXIF orientation transpose, decompression-bomb protection (`MAX_IMAGE_DIM=12000`, `20 MB/file`, `300 files/batch`), natural filename sorting, SHA-256 duplicate flagging, server-side thumbnails, and safe path resolution.
- **UI-Chrome Separation**: Automatically detects Android status bar, colored app header (`screen_title`), counter pill (`item_number`, e.g., `1 / 267`), and bottom navigation bar (`Content-only` mode by default, with `Include everything visible` toggle plus manual crop sliders and live preview). Excluded items are stored separately in metadata.
- **Dual Local OCR + Arbitration**:
  - `Tesseract` (`tam+eng`, `--oem 1`, multiple PSMs) with `tessdata_best` models
  - `EasyOCR` (`['ta', 'en']`, auto-uses GPU if available, runs cleanly on CPU)
  - Visual blank-fill (`__________`) detection
  - Ranks candidates by confidence, Tamil-script sanity, coverage, and symmetric cross-engine line agreement.
- **Batch Queue & SQLite Persistence**: Bounded worker pool (default `2` workers, processes one image at a time with explicit memory cleanup), progress bar + ETA, failure isolation with per-image Retry, and automatic job resume on restart.
- **Interactive Review UI**: Zoom/pan/rotate image viewer, editable NFC Tamil textarea, clickable low-confidence flagged lines, engine switcher, per-image re-run OCR, `"Needs review only"` stepping, completeness check (`missing` / `duplicate` `n / total` item numbers), consecutive-text duplicate flagging.
- **Verified Exports**: Single `TXT`, combined `TXT`, `CSV` (UTF-8 with BOM `utf-8-sig` for Excel), `JSON`, `DOCX`, and `ZIP`.

---

## Prerequisites & Installation

### 1. Python 3.10+ (tested on Python 3.12.10)
Install Python 3.12 (with **"Add python.exe to PATH"** checked):
```powershell
winget install Python.Python.3.12
```

### 2. Tesseract OCR + `tessdata_best` (`tam` and `eng`)
1. Install Tesseract OCR for Windows (default path: `C:\Program Files\Tesseract-OCR\tesseract.exe`).
2. Download `tam.traineddata`, `eng.traineddata`, and `osd.traineddata` from [`tesseract-ocr/tessdata_best`](https://github.com/tesseract-ocr/tessdata_best) and place them in either:
   - `./tessdata/` inside this project folder (default `TESSDATA_DIR=./tessdata` in `.env.example`), **or**
   - `C:\Program Files\Tesseract-OCR\tessdata\`.

### 3. Virtual Environment & Python Packages
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4. EasyOCR Model Download
On first run with EasyOCR enabled, EasyOCR automatically downloads detection (`craft_mlt_25k.pth`) and recognition (`tamil.pth`, `english_g2.pth`) weights into `./data/easyocr_models/`. *(Note: `app/ocr_engines.py` includes a runtime charset fix for EasyOCR 1.7.2's truncated `tamil_g1` character table.)*

### 5. Configuration (Optional)
Copy `.env.example` to `.env` and adjust as needed (never commit secrets):
```powershell
Copy-Item .env.example .env
```

---

## Running the Web App
```powershell
.\.venv\Scripts\python.exe run.py
```
Open **http://127.0.0.1:5000** in your browser.

---

## Running Evaluation & Tests

### Single-image CLI test
```powershell
.\.venv\Scripts\python.exe cli_ocr.py
```

### Accuracy Benchmark (Sample Fixture + Synthetic Sets + Optional Real Folder)
```powershell
.\.venv\Scripts\python.exe -m eval.benchmark
# Or evaluate your own folder of images paired with same-named .txt ground truths:
.\.venv\Scripts\python.exe -m eval.benchmark --real-dir C:\path\to\labeled_images
```

### Functional & End-to-End Tests
```powershell
# Backend, security, OCR, 300-image batch, restart resume & exports:
.\.venv\Scripts\python.exe -m pytest tests/test_security_and_ocr.py tests/test_batch_and_exports.py tests/test_phase3_smoke.py -v

# Headless Playwright E2E UI tests (uses local Edge/Chromium):
.\.venv\Scripts\python.exe -m pytest tests/test_e2e_playwright.py -v
```

---

## Known Limitations
- **Handwriting, blur, curved/folded pages, extreme low light, and very small low-DPI text** significantly reduce accuracy for both Tesseract and EasyOCR.
- **No 100% accuracy guarantee**: Always inspect items flagged `needs-review` before relying on extracted text.
- **Synthetic vs. Real-World Accuracy**: Synthetic test results in `ACCURACY_REPORT.md` do not equal real-world accuracy on varied camera photos, fonts, or noisy captures.
- **CPU Runtime**: EasyOCR runs on CPU when no CUDA GPU is present (~8–12s per full screenshot vs ~1–2s for Tesseract). You can toggle EasyOCR off in **Settings** for faster large batches when clean digital screenshots already score high with Tesseract.
