"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _resolve_path(raw: str, default: Path) -> Path:
    if not raw:
        return default
    p = Path(raw)
    return p if p.is_absolute() else (BASE_DIR / p).resolve()


@dataclass(frozen=True)
class AppConfig:
    base_dir: Path = BASE_DIR
    host: str = "127.0.0.1"
    port: int = int(os.getenv("FLASK_PORT", "5000"))
    debug: bool = False

    tesseract_cmd: str = os.getenv(
        "TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )
    tessdata_dir: Path = _resolve_path(
        os.getenv("TESSDATA_DIR", ""), BASE_DIR / "tessdata"
    )

    data_dir: Path = _resolve_path(os.getenv("DATA_DIR", ""), BASE_DIR / "data")
    upload_dir: Path = _resolve_path(
        os.getenv("UPLOAD_DIR", ""), BASE_DIR / "data" / "uploads"
    )
    thumb_dir: Path = _resolve_path(
        os.getenv("THUMB_DIR", ""), BASE_DIR / "data" / "thumbnails"
    )
    export_dir: Path = _resolve_path(
        os.getenv("EXPORT_DIR", ""), BASE_DIR / "data" / "exports"
    )
    db_path: Path = _resolve_path(
        os.getenv("DB_PATH", ""), BASE_DIR / "data" / "tamilocr.sqlite3"
    )
    easyocr_dir: Path = _resolve_path(
        os.getenv("EASYOCR_DIR", ""), BASE_DIR / "data" / "easyocr_models"
    )

    max_file_size_mb: int = int(os.getenv("MAX_FILE_SIZE_MB", "20"))
    max_file_size_bytes: int = int(os.getenv("MAX_FILE_SIZE_MB", "20")) * 1024 * 1024
    max_batch_files: int = int(os.getenv("MAX_BATCH_FILES", "300"))
    max_image_dim: int = int(os.getenv("MAX_IMAGE_DIM", "12000"))
    worker_count: int = max(1, min(4, int(os.getenv("WORKER_COUNT", "2"))))
    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "70"))

    vision_ai_provider: str = os.getenv("VISION_AI_PROVIDER", "gemini").strip().lower()
    vision_ai_api_key: str = os.getenv("VISION_AI_API_KEY", "").strip()
    vision_ai_model: str = os.getenv("VISION_AI_MODEL", "gemini-2.5-flash").strip()

    def ensure_dirs(self) -> None:
        for directory in (self.data_dir, self.upload_dir, self.thumb_dir, self.export_dir):
            directory.mkdir(parents=True, exist_ok=True)


def load_config() -> AppConfig:
    cfg = AppConfig()
    cfg.ensure_dirs()
    return cfg
