"""UI-chrome detection and separation for mobile quiz screenshots."""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract
from PIL import Image


COUNTER_RE = re.compile(r"\b(\d{1,4})\s*(?:/|of)\s*(\d{1,4})\b", re.IGNORECASE)


@dataclass
class ChromeResult:
    content_image: Image.Image
    full_image: Image.Image
    mode: str
    top_pct: float
    bottom_pct: float
    auto_detected: bool
    screen_title: Optional[str] = None
    item_number: Optional[Dict[str, Any]] = None
    excluded_text: Dict[str, str] = field(default_factory=dict)


def _is_colored_bar_row(row_rgb: np.ndarray) -> bool:
    """Return True if a horizontal row looks like a solid colored status/header bar."""
    median_rgb = np.median(row_rgb, axis=0)
    max_c = float(median_rgb.max())
    min_c = float(median_rgb.min())
    saturation = (max_c - min_c) / max(1.0, max_c)
    luminance = float(
        0.299 * median_rgb[0] + 0.587 * median_rgb[1] + 0.114 * median_rgb[2]
    )
    is_non_white = luminance < 185 or saturation > 0.20
    dist = np.abs(row_rgb.astype(np.float32) - median_rgb.astype(np.float32)).max(axis=1)
    solid_ratio = float((dist < 36).mean())
    return is_non_white and solid_ratio > 0.50


def detect_chrome_bounds(img_rgb: np.ndarray) -> Tuple[float, float, float, float, bool]:
    """
    Detect top status bar, app header bar, and bottom navigation bar boundaries.

    Returns:
        (status_end_pct, header_end_pct, bottom_start_pct, content_top_pct, auto_detected)
    """
    h, w, _ = img_rgb.shape
    if h < 120 or w < 120:
        return 0.0, 0.0, 100.0, 0.0, False

    aspect = h / float(w)
    max_top_scan = int(h * 0.16)
    bar_rows = [_is_colored_bar_row(img_rgb[y]) for y in range(max_top_scan)]

    # Find contiguous colored bar rows starting near the top (y <= 5)
    header_end_y = 0
    if any(bar_rows[: min(10, len(bar_rows))]):
        y = 0
        # Skip tiny 1-2px anti-aliased top border if present
        while y < min(6, len(bar_rows)) and not bar_rows[y]:
            y += 1
        while y < len(bar_rows) and bar_rows[y]:
            y += 1
        if y >= int(h * 0.03):
            header_end_y = y

    # Split status bar vs app header if tall full-screen screenshot
    status_end_y = 0
    if header_end_y > 0 and aspect >= 1.55:
        # Look for brightness jump or thin separator between status bar (2.5%..5.5%) and header bar
        scan_start = max(1, int(h * 0.022))
        scan_end = min(header_end_y - 1, int(h * 0.062))
        if scan_end > scan_start:
            row_means = img_rgb[scan_start:scan_end].mean(axis=(1, 2))
            diffs = np.abs(np.diff(row_means))
            if len(diffs) > 0 and float(diffs.max()) > 3.0:
                status_end_y = scan_start + int(np.argmax(diffs)) + 1
            else:
                status_end_y = int(h * 0.036)

    # Detect bottom nav bar + Android system buttons on full screenshots
    bottom_start_y = h
    if aspect >= 1.55:
        # Scan upward from 84%..96% for the horizontal divider / nav bar transition
        scan_low = int(h * 0.83)
        scan_high = int(h * 0.94)
        gray = cv2.cvtColor(img_rgb[scan_low:scan_high], cv2.COLOR_RGB2GRAY)
        row_std = gray.std(axis=1)
        row_mean = gray.mean(axis=1)
        # Look for a subtle gray divider or light shaded nav strip
        candidates = np.where((row_std < 18.0) & (row_mean < 246.0) & (row_mean > 180.0))[0]
        if len(candidates) > 0:
            bottom_start_y = scan_low + int(candidates[0])
        else:
            bottom_start_y = int(h * 0.875)

    auto_detected = header_end_y > 0 or bottom_start_y < h
    status_end_pct = round(100.0 * status_end_y / h, 2)
    header_end_pct = round(100.0 * header_end_y / h, 2)
    bottom_start_pct = round(100.0 * bottom_start_y / h, 2)
    return status_end_pct, header_end_pct, bottom_start_pct, header_end_pct, auto_detected


def _ocr_single_line(
    crop_rgb: np.ndarray,
    tesseract_cmd: str,
    tessdata_dir: str,
    psm: int = 7,
    lang: str = "tam+eng",
) -> str:
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    if tessdata_dir:
        os.environ["TESSDATA_PREFIX"] = tessdata_dir
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    # Normalize and invert if white text on dark/teal header
    if float(np.median(gray)) < 155:
        norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        gray = 255 - norm
    upscaled = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    bordered = cv2.copyMakeBorder(upscaled, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    cfg = f"--oem 1 --psm {psm}"
    text = pytesseract.image_to_string(bordered, lang=lang, config=cfg)
    text = unicodedata.normalize("NFC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf").strip()
    return re.sub(r"\s+", " ", text)


def _extract_counter_and_mask(
    content_rgb: np.ndarray,
    tesseract_cmd: str,
    tessdata_dir: str,
    mask_counter: bool,
) -> Tuple[np.ndarray, Optional[Dict[str, Any]], str]:
    """
    Find counter pill (e.g. '1 / 267') in top 16% of content area and optionally mask it.
    Also detects isolated bottom page pill (e.g. boxed '1' near y=70%..95%) and masks if requested.
    """
    h, w, _ = content_rgb.shape
    work = content_rgb.copy()
    item_number: Optional[Dict[str, Any]] = None
    counter_raw = ""

    top_zone_h = max(40, int(h * 0.16))
    top_zone = work[:top_zone_h, :]

    # First check for a colored/dark counter pill (e.g. white text on teal rounded pill '1 / 267')
    hsv_top = cv2.cvtColor(top_zone, cv2.COLOR_RGB2HSV)
    pill_mask = ((hsv_top[:, :, 1] > 45) & (hsv_top[:, :, 2] < 210)) | (hsv_top[:, :, 2] < 100)
    num_lbls, _, stats, _ = cv2.connectedComponentsWithStats(pill_mask.astype(np.uint8), connectivity=8)
    for lbl in range(1, num_lbls):
        px, py, pw, ph, _ = stats[lbl]
        cx = px + pw / 2.0
        if (
            0.08 * w <= pw <= 0.45 * w
            and 22 <= ph <= int(h * 0.08)
            and abs(cx - w / 2.0) <= 0.20 * w
        ):
            inset_x = min(6, pw // 12)
            inset_y = min(4, ph // 8)
            pill_crop = top_zone[py + inset_y : py + ph - inset_y, px + inset_x : px + pw - inset_x]
            pill_txt = _ocr_single_line(pill_crop, tesseract_cmd, tessdata_dir, psm=7, lang="eng")
            match = COUNTER_RE.search(pill_txt)
            if match:
                current_num = int(match.group(1))
                total_num = int(match.group(2))
                if 1 <= current_num <= total_num and total_num >= 2:
                    counter_raw = match.group(0)
                    item_number = {
                        "current": current_num,
                        "total": total_num,
                        "raw": counter_raw,
                    }
                    if mask_counter:
                        pad = 10
                        work[
                            max(0, py - pad) : min(top_zone_h, py + ph + pad),
                            max(0, px - pad) : min(w, px + pw + pad),
                        ] = 255
                    break

    if item_number is None:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        if tessdata_dir:
            os.environ["TESSDATA_PREFIX"] = tessdata_dir
        cfg = "--oem 1 --psm 6"
        data = pytesseract.image_to_data(
            top_zone, lang="eng+tam", config=cfg, output_type=pytesseract.Output.DICT
        )

        # Group tokens by (block, par, line)
        lines: Dict[Tuple[int, int, int], List[int]] = {}
        for i, txt in enumerate(data["text"]):
            if str(txt).strip():
                key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
                lines.setdefault(key, []).append(i)

        for indices in lines.values():
            line_text = " ".join(str(data["text"][i]).strip() for i in indices)
            match = COUNTER_RE.search(line_text)
            if match:
                current_num = int(match.group(1))
                total_num = int(match.group(2))
                if 1 <= current_num <= total_num and total_num >= 2:
                    counter_raw = match.group(0)
                    item_number = {
                        "current": current_num,
                        "total": total_num,
                        "raw": counter_raw,
                    }
                    if mask_counter:
                        xs = [data["left"][i] for i in indices]
                        ys = [data["top"][i] for i in indices]
                        x2s = [data["left"][i] + data["width"][i] for i in indices]
                        y2s = [data["top"][i] + data["height"][i] for i in indices]
                        pad_x = max(24, int(w * 0.04))
                        pad_y = max(12, int(h * 0.015))
                        x1 = max(0, min(xs) - pad_x)
                        y1 = max(0, min(ys) - pad_y)
                        x2 = min(w, max(x2s) + pad_x)
                        y2 = min(top_zone_h, max(y2s) + pad_y)
                        work[y1:y2, x1:x2] = 255
                    break

    # Also detect isolated centered bottom page-number pill (e.g. boxed '1' below y=72%)
    if mask_counter and h >= 500:
        bot_start = int(h * 0.72)
        bot_zone = work[bot_start:, :]
        gray = cv2.cvtColor(bot_zone, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            # Small centered box (width 5%..25% of screen, height 30..140px)
            center_x = bx + bw / 2.0
            if (
                0.05 * w <= bw <= 0.25 * w
                and 30 <= bh <= int(h * 0.10)
                and abs(center_x - w / 2.0) < 0.12 * w
            ):
                pill_crop = bot_zone[by : by + bh, bx : bx + bw]
                pill_txt = _ocr_single_line(pill_crop, tesseract_cmd, tessdata_dir, psm=7)
                if re.fullmatch(r"\d{1,4}", pill_txt):
                    pad = 8
                    y1 = max(bot_start, bot_start + by - pad)
                    y2 = min(h, bot_start + by + bh + pad)
                    x1 = max(0, bx - pad)
                    x2 = min(w, bx + bw + pad)
                    work[y1:y2, x1:x2] = 255

    return work, item_number, counter_raw


def separate_chrome(
    image: Image.Image,
    tesseract_cmd: str,
    tessdata_dir: str,
    mode: str = "content_only",
    crop_top_pct: Optional[float] = None,
    crop_bottom_pct: Optional[float] = None,
) -> ChromeResult:
    """
    Separate UI chrome (status bar, header bar, counter pill, bottom nav) from content.

    In 'content_only' mode: returns cropped content image and stores excluded metadata.
    In 'everything' mode: returns full image untouched while still parsing metadata.
    """
    img_rgb = np.array(image.convert("RGB"))
    h, w, _ = img_rgb.shape

    status_end_pct, header_end_pct, bottom_start_pct, auto_top_pct, auto_detected = (
        detect_chrome_bounds(img_rgb)
    )

    eff_top_pct = float(crop_top_pct) if crop_top_pct is not None else auto_top_pct
    eff_bottom_pct = (
        100.0 - float(crop_bottom_pct) if crop_bottom_pct is not None else bottom_start_pct
    )
    eff_top_pct = max(0.0, min(45.0, eff_top_pct))
    eff_bottom_pct = max(eff_top_pct + 20.0, min(100.0, eff_bottom_pct))

    excluded_text: Dict[str, str] = {}
    screen_title: Optional[str] = None

    # Extract status bar text if present
    status_y = int(round(h * status_end_pct / 100.0))
    header_y = int(round(h * header_end_pct / 100.0))
    bottom_y = int(round(h * eff_bottom_pct / 100.0))

    if status_y > 10:
        status_txt = _ocr_single_line(img_rgb[:status_y, :], tesseract_cmd, tessdata_dir, psm=7)
        if status_txt:
            excluded_text["status_bar"] = status_txt

    if header_y > status_y + 15:
        # Skip left back-arrow icon (~12% of width) for cleaner screen_title
        title_crop = img_rgb[status_y:header_y, int(w * 0.12) : int(w * 0.94)]
        title_txt = _ocr_single_line(title_crop, tesseract_cmd, tessdata_dir, psm=7).strip(" -|_")
        if title_txt:
            screen_title = title_txt
            excluded_text["screen_title"] = title_txt

    if bottom_y < h - 10:
        bottom_txt = _ocr_single_line(img_rgb[bottom_y:, :], tesseract_cmd, tessdata_dir, psm=6)
        if bottom_txt:
            excluded_text["bottom_nav"] = bottom_txt

    top_crop_y = int(round(h * eff_top_pct / 100.0))
    if mode == "everything":
        work_rgb = img_rgb.copy()
        _, item_number, counter_raw = _extract_counter_and_mask(
            work_rgb[top_crop_y:bottom_y, :],
            tesseract_cmd,
            tessdata_dir,
            mask_counter=False,
        )
        if counter_raw:
            excluded_text["counter_pill"] = counter_raw
        return ChromeResult(
            content_image=image.copy(),
            full_image=image,
            mode="everything",
            top_pct=0.0,
            bottom_pct=0.0,
            auto_detected=auto_detected,
            screen_title=screen_title,
            item_number=item_number,
            excluded_text=excluded_text,
        )

    cropped_rgb = img_rgb[top_crop_y:bottom_y, :].copy()
    cleaned_rgb, item_number, counter_raw = _extract_counter_and_mask(
        cropped_rgb,
        tesseract_cmd,
        tessdata_dir,
        mask_counter=True,
    )
    if counter_raw:
        excluded_text["counter_pill"] = counter_raw

    return ChromeResult(
        content_image=Image.fromarray(cleaned_rgb),
        full_image=image,
        mode="content_only",
        top_pct=round(eff_top_pct, 2),
        bottom_pct=round(100.0 - eff_bottom_pct, 2),
        auto_detected=auto_detected,
        screen_title=screen_title,
        item_number=item_number,
        excluded_text=excluded_text,
    )
