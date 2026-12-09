"""Input validation, decompression-bomb protection, path safety, and EXIF handling."""

from __future__ import annotations

import hashlib
import io
import os
import re
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageOps

ALLOWED_EXTENSION_TO_FORMAT = {
    ".png": "png",
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".webp": "webp",
    ".bmp": "bmp",
    ".tif": "tiff",
    ".tiff": "tiff",
}

FORMAT_TO_EXTENSION = {
    "png": ".png",
    "jpeg": ".jpg",
    "webp": ".webp",
    "bmp": ".bmp",
    "tiff": ".tiff",
}


class ValidationError(ValueError):
    """Raised when an uploaded image or path fails security/format validation."""


@dataclass
class ValidatedImage:
    original_filename: str
    safe_extension: str
    detected_format: str
    sha256: str
    width: int
    height: int
    size_bytes: int
    image: Image.Image


def detect_signature(data: bytes) -> str | None:
    """Identify image format from magic bytes rather than trusting file extension."""
    if len(data) < 12:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data.startswith(b"BM"):
        return "bmp"
    if data.startswith(b"II*\x00") or data.startswith(b"MM\x00*"):
        return "tiff"
    return None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generate_server_filename(extension: str) -> str:
    ext = extension.lower()
    if ext not in ALLOWED_EXTENSION_TO_FORMAT:
        raise ValidationError("Unsupported file extension.")
    return f"{uuid.uuid4().hex}{ext}"


def resolve_safe_path(base_dir: Path, *parts: str) -> Path:
    """Resolve path inside base_dir, rejecting traversal or null-byte attempts."""
    for part in parts:
        if "\x00" in part:
            raise ValidationError("Invalid path.")
    base_resolved = os.path.realpath(str(base_dir))
    candidate = os.path.realpath(os.path.join(base_resolved, *parts))
    if os.path.commonpath([base_resolved, candidate]) != base_resolved:
        raise ValidationError("Path traversal detected.")
    return Path(candidate)


def natural_sort_key(filename: str) -> Tuple[object, ...]:
    """Sort key preserving numeric/timestamp order (2 before 10)."""
    parts = re.split(r"(\d+)", filename.lower())
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts)


def validate_and_load_image(
    data: bytes,
    filename: str,
    max_bytes: int = 20 * 1024 * 1024,
    max_dim: int = 12000,
) -> ValidatedImage:
    """Validate image bytes, signature, dimensions, and EXIF orientation."""
    if not filename or "\x00" in filename:
        raise ValidationError("Invalid filename.")

    clean_name = Path(filename).name
    ext = Path(clean_name).suffix.lower()
    if ext not in ALLOWED_EXTENSION_TO_FORMAT:
        raise ValidationError(
            f"Unsupported extension '{ext}'. Allowed: PNG, JPG, JPEG, WEBP, BMP, TIFF."
        )

    size_bytes = len(data)
    if size_bytes == 0:
        raise ValidationError("File is empty.")
    if size_bytes > max_bytes:
        raise ValidationError(
            f"File exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB)."
        )

    sig_fmt = detect_signature(data)
    if sig_fmt is None:
        raise ValidationError("File signature is not a valid image.")

    expected_fmt = ALLOWED_EXTENSION_TO_FORMAT[ext]
    if sig_fmt != expected_fmt:
        raise ValidationError(
            f"File content ({sig_fmt}) does not match extension ({ext})."
        )

    old_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_dim * max_dim
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as probe:
                probe.verify()

            with Image.open(io.BytesIO(data)) as opened:
                w, h = opened.size
                if w <= 0 or h <= 0:
                    raise ValidationError("Image has invalid dimensions.")
                if w > max_dim or h > max_dim:
                    raise ValidationError(
                        f"Image dimensions ({w}x{h}) exceed limit of {max_dim} px."
                    )
                oriented = ImageOps.exif_transpose(opened)
                rgb = oriented.convert("RGB")
                rgb.load()
                final_w, final_h = rgb.size
    except ValidationError:
        raise
    except Image.DecompressionBombWarning as exc:
        raise ValidationError("Image exceeds decompression-bomb pixel limit.") from exc
    except Image.DecompressionBombError as exc:
        raise ValidationError("Image exceeds decompression-bomb pixel limit.") from exc
    except Exception as exc:
        raise ValidationError("Corrupted or unreadable image file.") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit

    return ValidatedImage(
        original_filename=clean_name,
        safe_extension=FORMAT_TO_EXTENSION[sig_fmt],
        detected_format=sig_fmt,
        sha256=sha256_bytes(data),
        width=final_w,
        height=final_h,
        size_bytes=size_bytes,
        image=rgb,
    )
