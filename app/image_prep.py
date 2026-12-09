"""Image classification (screenshot vs photo/scan) and conservative variant generation."""

from __future__ import annotations

import os
from typing import Dict, Tuple

import cv2
import numpy as np
import pytesseract
from PIL import Image


def classify_image_type(image: Image.Image) -> Tuple[str, Dict[str, float]]:
    """
    Classify whether an image is a clean digital screenshot or a camera photo/scan.

    Clean screenshots have large flat regions (near-zero gradient) and very low sensor noise.
    """
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Downscale large images for fast classification
    h, w = gray.shape
    if max(h, w) > 1200:
        scale = 1200.0 / max(h, w)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    # Flat pixel ratio: pixels whose difference from local 3x3 median is <= 1
    med = cv2.medianBlur(gray, 3)
    noise_diff = np.abs(gray.astype(np.int16) - med.astype(np.int16))
    flat_ratio = float((noise_diff <= 1).mean())

    # Background smoothness via gradient magnitude
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    smooth_bg_ratio = float((grad < 5.0).mean())
    median_noise = float(np.median(noise_diff))

    is_screenshot = flat_ratio >= 0.78 and smooth_bg_ratio >= 0.65 and median_noise <= 1.0
    preset = "screenshot" if is_screenshot else "photo"
    metrics = {
        "flat_ratio": round(flat_ratio, 4),
        "smooth_bg_ratio": round(smooth_bg_ratio, 4),
        "median_noise": round(median_noise, 4),
    }
    return preset, metrics


def _auto_rotate_osd(
    rgb: np.ndarray, tesseract_cmd: str, tessdata_dir: str
) -> Tuple[np.ndarray, int]:
    """Check 0/90/180/270 orientation via Tesseract OSD for camera photos/scans."""
    try:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        if tessdata_dir:
            os.environ["TESSDATA_PREFIX"] = tessdata_dir
        osd = pytesseract.image_to_osd(rgb, output_type=pytesseract.Output.DICT)
        rotate_deg = int(osd.get("rotate", 0) or 0)
        conf = float(osd.get("orientation_conf", 0.0) or 0.0)
        if conf >= 1.0 and rotate_deg in (90, 180, 270):
            if rotate_deg == 90:
                return cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE), 90
            if rotate_deg == 180:
                return cv2.rotate(rgb, cv2.ROTATE_180), 180
            if rotate_deg == 270:
                return cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE), 270
    except Exception:
        pass
    return rgb, 0


def _deskew_gray(gray: np.ndarray) -> np.ndarray:
    """Estimate small skew angle (<15 deg) and deskew photo/scan."""
    inv = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return gray
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.4 or abs(angle) > 15.0:
        return gray
    h, w = gray.shape
    center = (w // 2, h // 2)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def build_variants(
    image: Image.Image,
    preset: str,
    tesseract_cmd: str = "",
    tessdata_dir: str = "",
) -> Tuple[Dict[str, Image.Image], int]:
    """
    Create OCR input variants while keeping the original untouched.

    - screenshot: original, upscaled_2x, grayscale_contrast (NO binarisation/denoise/deskew)
    - photo: original (auto-rotated if needed), upscaled_2x, grayscale, clahe_deskew, binarized
    """
    rgb = np.array(image.convert("RGB"))
    applied_rotation = 0

    if preset == "photo" and tesseract_cmd and tessdata_dir:
        rgb, applied_rotation = _auto_rotate_osd(rgb, tesseract_cmd, tessdata_dir)

    h, w, _ = rgb.shape
    variants: Dict[str, Image.Image] = {
        "original": Image.fromarray(rgb),
    }

    # Upscale x2 for small option text (cap max dimension at 4800px to stay memory-safe)
    scale = 2.0 if max(h, w) * 2 <= 4800 else min(1.5, 4800.0 / max(h, w))
    if scale > 1.05:
        up = cv2.resize(
            rgb,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        variants["upscaled_2x"] = Image.fromarray(up)

    # Grayscale + gentle contrast boost (helps faint grey unselected options)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if preset == "screenshot":
        # Mild linear contrast stretch without hard thresholding
        contrasted = np.clip(gray.astype(np.float32) * 1.45 - 95.0, 0, 255).astype(np.uint8)
        variants["grayscale_contrast"] = Image.fromarray(contrasted)
        return variants, applied_rotation

    # Photo/scan only variants
    variants["grayscale"] = Image.fromarray(gray)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(denoised)
    deskewed = _deskew_gray(clahe)
    variants["photo_clahe_deskew"] = Image.fromarray(deskewed)

    binarized = cv2.adaptiveThreshold(
        deskewed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )
    variants["photo_binarized"] = Image.fromarray(binarized)
    return variants, applied_rotation
