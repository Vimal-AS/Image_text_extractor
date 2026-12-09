"""Synthetic Tamil quiz screenshot and degraded photo/scan generator using Pillow + Win32 Uniscribe."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw


# Diverse Tamil & mixed Tamil+English synthetic quiz items (not tuned on real fixture)
SYNTHETIC_ITEMS: List[Dict[str, object]] = [
    {
        "id": "syn_01",
        "item_number": "2 / 267",
        "title": "அறிவோம் தெளிவோம்",
        "question": "தாவரங்களில் ஒளிச்சேர்க்கை நடைபெறும் முக்கிய உறுப்பு __________ ஆகும்.",
        "options": ["1. வேர்", "2. தண்டு", "3. இலை", "4. மலர்"],
        "faint_indices": [0, 1],
        "green_index": 2,
        "red_index": None,
    },
    {
        "id": "syn_02",
        "item_number": "14 / 267",
        "title": "அறிவோம் தெளிவோம்",
        "question": "மனித இதயத்தில் காணப்படும் அறைகளின் எண்ணிக்கை எத்தனை?",
        "options": ["1. இரண்டு அறைகள்", "2. மூன்று அறைகள்", "3. நான்கு அறைகள்"],
        "faint_indices": [0, 2],
        "green_index": 2,
        "red_index": 1,
    },
    {
        "id": "syn_03",
        "item_number": "29 / 267",
        "title": "அறிவோம் தெளிவோம்",
        "question": "செல்லின் ஆற்றல் மையம் என அழைக்கப்படும் நுண்ணுறுப்பு எது? இதில் ATP மூலக்கூறுகள் உற்பத்தி செய்யப்படுகின்றன.",
        "options": ["1. ரைபோசோம்", "2. மைட்டோகாண்ட்ரியா", "3. கோல்கை உறுப்புகள்", "4. லைசோசோம்"],
        "faint_indices": [0, 2, 3],
        "green_index": 1,
        "red_index": None,
    },
    {
        "id": "syn_04",
        "item_number": "45 / 267",
        "title": "அறிவோம் தெளிவோம்",
        "question": "நீரின் வேதியியல் வாய்ப்பாடு __________ ஆகும்.",
        "options": ["1. H2O", "2. CO2"],
        "faint_indices": [],
        "green_index": 0,
        "red_index": None,
    },
    {
        "id": "syn_05",
        "item_number": "63 / 267",
        "title": "அறிவோம் தெளிவோம்",
        "question": "மின்னோட்டத்தின் SI அலகு __________ என அழைக்கப்படுகிறது. இதனை அளவிட அம்மீட்டர் பயன்படுகிறது.",
        "options": ["1. வோல்ட்", "2. ஓம்", "3. ஆம்பியர்", "4. வாட்"],
        "faint_indices": [0, 1, 3],
        "green_index": 2,
        "red_index": None,
    },
    {
        "id": "syn_06",
        "item_number": "88 / 267",
        "title": "அறிவோம் தெளிவோம்",
        "question": "தமிழ் மொழியின் மிகப் பழமையான இலக்கண நூல் எது?",
        "options": ["1. நன்னூல்", "2. தொல்காப்பியம்", "3. திருக்குறள்"],
        "faint_indices": [0, 2],
        "green_index": 1,
        "red_index": 0,
    },
    {
        "id": "syn_07",
        "item_number": "102 / 267",
        "title": "அறிவோம் தெளிவோம்",
        "question": "சூரிய குடும்பத்தில் உள்ள கோள்களில் மிகப் பெரிய கோள் __________ ஆகும்.",
        "options": ["1. செவ்வாய்", "2. வெள்ளி", "3. வியாழன்", "4. சனி"],
        "faint_indices": [0, 1, 3],
        "green_index": 2,
        "red_index": None,
    },
    {
        "id": "syn_08",
        "item_number": "119 / 267",
        "title": "அறிவோம் தெளிவோம்",
        "question": "ரத்த சிவப்பணுக்களில் உள்ள இரும்புச் சத்து கொண்ட நிறமி புரதம் __________ ஆகும்.",
        "options": ["1. இன்சுலின்", "2. ஹீமோகுளோபின்", "3. ஆல்புமின்"],
        "faint_indices": [0, 2],
        "green_index": 1,
        "red_index": None,
    },
    {
        "id": "syn_09",
        "item_number": "155 / 267",
        "title": "அறிவோம் தெளிவோம்",
        "question": "பூமியின் வளிமண்டலத்தில் அதிக அளவில் காணப்படும் வாயு __________ ஆகும்.",
        "options": ["1. ஆக்சிஜன்", "2. நைட்ரஜன்", "3. ஆர்கான்", "4. கார்பன் டை ஆக்சைடு"],
        "faint_indices": [0, 2, 3],
        "green_index": 1,
        "red_index": None,
    },
    {
        "id": "syn_10",
        "item_number": "184 / 267",
        "title": "அறிவோம் தெளிவோம்",
        "question": "மரபியல் தகவல்களைத் தலைமுறை தலைமுறையாகக் கடத்தும் நியூக்ளிக் அமிலம் DNA ஆகும். இதன் இரட்டைச் சுருள் அமைப்பைக் கண்டறிந்தவர்கள் யார்?",
        "options": ["1. மெண்டல் மற்றும் டார்வின்", "2. வாட்சன் மற்றும் கிரிக்"],
        "faint_indices": [0],
        "green_index": 1,
        "red_index": None,
    },
    {
        "id": "syn_11",
        "item_number": "211 / 267",
        "title": "அறிவோம் தெளிவோம்",
        "question": "காந்தப் புலத்தின் வலிமையை அளக்க உதவும் அலகு __________ ஆகும்.",
        "options": ["1. டெஸ்லா", "2. ஹென்ரி", "3. நியூட்டன்", "4. ஜூல்"],
        "faint_indices": [1, 2, 3],
        "green_index": 0,
        "red_index": None,
    },
    {
        "id": "syn_12",
        "item_number": "248 / 267",
        "title": "அறிவோம் தெளிவோம்",
        "question": "ஒலியின் வேகம் திடப்பொருட்களில் __________ இருக்கும்; ஆனால் வெற்றிடத்தில் ஒலி பரவாது.",
        "options": ["1. மிகக் குறைவாக", "2. மிக அதிகமாக", "3. சுழியாக"],
        "faint_indices": [0, 2],
        "green_index": 1,
        "red_index": None,
    },
]


def _render_shaped_text_strip(
    text: str,
    width: int,
    height: int,
    font_size: int,
    fg_rgb: Tuple[int, int, int],
    bg_rgb: Tuple[int, int, int],
    font_name: str = "Nirmala UI",
    bold: bool = False,
    center: bool = False,
) -> Image.Image:
    """
    Render properly shaped Tamil/English text on Windows via GDI DrawTextW (Uniscribe)
    because Pillow on Windows lacks libraqm.
    """
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    hdc = gdi32.CreateCompatibleDC(0)
    bmi = (ctypes.c_uint32 * 11)(40, width, -height, 1 | (32 << 16), 0, 0, 0, 0, 0, 0, 0)
    bits = ctypes.c_void_p()
    hbmp = gdi32.CreateDIBSection(hdc, bmi, 0, ctypes.byref(bits), 0, 0)
    old_bmp = gdi32.SelectObject(hdc, hbmp)

    bg_bgr = bg_rgb[0] | (bg_rgb[1] << 8) | (bg_rgb[2] << 16)
    fg_bgr = fg_rgb[0] | (fg_rgb[1] << 8) | (fg_rgb[2] << 16)
    brush = gdi32.CreateSolidBrush(bg_bgr)
    rect = (ctypes.c_long * 4)(0, 0, width, height)
    user32.FillRect(hdc, rect, brush)

    weight = 700 if bold else 400
    hfont = gdi32.CreateFontW(
        -font_size, 0, 0, 0, weight, 0, 0, 0, 0, 0, 0, 5, 0, font_name
    )
    old_font = gdi32.SelectObject(hdc, hfont)
    gdi32.SetBkMode(hdc, 1)
    gdi32.SetTextColor(hdc, fg_bgr)

    flags = 0x0010 | (0x0001 if center else 0x0000)  # DT_WORDBREAK | (DT_CENTER)
    draw_rect = (ctypes.c_long * 4)(0, 0, width, height)
    user32.DrawTextW(hdc, text, -1, draw_rect, flags)

    buf = (ctypes.c_ubyte * (width * height * 4)).from_address(bits.value)
    arr = np.ctypeslib.as_array(buf).reshape(height, width, 4)[:, :, 2::-1].copy()

    gdi32.SelectObject(hdc, old_font)
    gdi32.SelectObject(hdc, old_bmp)
    gdi32.DeleteObject(hfont)
    gdi32.DeleteObject(brush)
    gdi32.DeleteObject(hbmp)
    gdi32.DeleteDC(hdc)
    return Image.fromarray(arr)


def _measure_text_height(
    text: str, width: int, font_size: int, font_name: str = "Nirmala UI", bold: bool = False
) -> int:
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    hdc = gdi32.CreateCompatibleDC(0)
    hfont = gdi32.CreateFontW(
        -font_size, 0, 0, 0, 700 if bold else 400, 0, 0, 0, 0, 0, 0, 5, 0, font_name
    )
    old_font = gdi32.SelectObject(hdc, hfont)
    rect = (ctypes.c_long * 4)(0, 0, width, 2000)
    h = user32.DrawTextW(hdc, text, -1, rect, 0x0400 | 0x0010)  # DT_CALCRECT | DT_WORDBREAK
    gdi32.SelectObject(hdc, old_font)
    gdi32.DeleteObject(hfont)
    gdi32.DeleteDC(hdc)
    return max(font_size + 12, int(h) + 8)


def _draw_question_with_blank_rule(
    canvas: Image.Image,
    question: str,
    left: int,
    top: int,
    box_width: int,
    font_size: int = 44,
) -> int:
    """Render question text, drawing a solid horizontal line where '__________' appears."""
    # Replace __________ with enough spaces to hold a 190px horizontal underline, or draw line-by-line
    if "__________" not in question:
        qh = _measure_text_height(question, box_width, font_size, bold=True)
        strip = _render_shaped_text_strip(
            question, box_width, qh, font_size, (52, 58, 64), (255, 255, 255), bold=True
        )
        canvas.paste(strip, (left, top))
        return top + qh

    # Split into before and after blank so we can place an exact horizontal rule cleanly
    before, after = question.split("__________", 1)
    y = top
    if before.strip():
        bh = _measure_text_height(before.strip(), box_width, font_size, bold=True)
        b_strip = _render_shaped_text_strip(
            before.strip(), box_width, bh, font_size, (52, 58, 64), (255, 255, 255), bold=True
        )
        canvas.paste(b_strip, (left, y))
        y += bh + 4

    # Draw horizontal rule (blank) on left, followed by remaining text on next/same block
    draw = ImageDraw.Draw(canvas)
    rule_w = 210
    rule_y = y + int(font_size * 0.78)
    draw.line([(left, rule_y), (left + rule_w, rule_y)], fill=(60, 64, 68), width=4)

    after_clean = after.strip()
    if after_clean:
        rem_x = left + rule_w + 18
        rem_w = max(200, box_width - rule_w - 18)
        ah = _measure_text_height(after_clean, rem_w, font_size, bold=True)
        a_strip = _render_shaped_text_strip(
            after_clean, rem_w, ah, font_size, (52, 58, 64), (255, 255, 255), bold=True
        )
        canvas.paste(a_strip, (rem_x, y))
        y += ah
    else:
        y += font_size + 14
    return y


def generate_synthetic_screenshot(item: Dict[str, object]) -> Tuple[Image.Image, Dict[str, object]]:
    """Build a 1080x2400 TN EMIS-style synthetic screenshot and return (image, ground_truth)."""
    w, h = 1080, 2400
    teal = (30, 127, 118)
    bg_light = (247, 249, 249)
    img = Image.new("RGB", (w, h), bg_light)
    draw = ImageDraw.Draw(img)

    # Top Android status bar (0..84px) + teal app header (84..246px)
    draw.rectangle([(0, 0), (w, 246)], fill=teal)
    status_strip = _render_shaped_text_strip(
        "8:12 PM                              VoLTE 4G+  82%",
        w - 80,
        46,
        30,
        (255, 255, 255),
        teal,
    )
    img.paste(status_strip, (40, 22))

    # Back arrow circle + screen title
    draw.ellipse([(28, 120), (118, 210)], fill=(255, 255, 255))
    arrow_strip = _render_shaped_text_strip("<-", 60, 44, 34, teal, (255, 255, 255), bold=True, center=True)
    img.paste(arrow_strip, (43, 143))
    title = str(item["title"])
    title_strip = _render_shaped_text_strip(title, 760, 64, 44, (255, 255, 255), teal)
    img.paste(title_strip, (145, 134))

    # Counter pill (e.g. '2 / 267')
    pill_box = (430, 275, 650, 348)
    draw.rounded_rectangle(pill_box, radius=36, fill=teal)
    pill_txt = str(item["item_number"])
    pill_strip = _render_shaped_text_strip(pill_txt, 200, 48, 34, (255, 255, 255), teal, bold=True, center=True)
    img.paste(pill_strip, (440, 289))

    # Question white card
    question = str(item["question"])
    q_box_w = 900
    est_qh = _measure_text_height(question, q_box_w, 44, bold=True) + 90
    q_top = 315
    q_bottom = q_top + est_qh + 50
    draw.rounded_rectangle([(36, q_top), (w - 36, q_bottom)], radius=24, fill=(255, 255, 255), outline=(232, 236, 238), width=2)
    # Re-paste pill above card top border cleanly
    draw.rounded_rectangle(pill_box, radius=36, fill=teal)
    img.paste(pill_strip, (440, 289))

    _draw_question_with_blank_rule(img, question, 84, q_top + 68, q_box_w, font_size=44)

    # Options cards (2 to 4 options)
    options: List[str] = list(item["options"])  # type: ignore[arg-type]
    faint_indices = set(item.get("faint_indices", []))  # type: ignore[arg-type]
    green_index = item.get("green_index")
    red_index = item.get("red_index")

    cur_y = q_bottom + 42
    for idx, opt_text in enumerate(options):
        opt_h = _measure_text_height(opt_text, 870, 38) + 64
        border_col = (212, 218, 220)
        border_w = 2
        text_col = (72, 76, 80)
        if idx == green_index:
            border_col = (46, 139, 87)
            border_w = 4
            text_col = (34, 118, 66)
        elif idx == red_index:
            border_col = (198, 56, 56)
            border_w = 4
            text_col = (176, 42, 42)
        elif idx in faint_indices:
            text_col = (135, 138, 142)

        draw.rounded_rectangle(
            [(36, cur_y), (w - 36, cur_y + opt_h)],
            radius=22,
            fill=(255, 255, 255),
            outline=border_col,
            width=border_w,
        )
        opt_strip = _render_shaped_text_strip(
            opt_text, 870, opt_h - 44, 38, text_col, (255, 255, 255)
        )
        img.paste(opt_strip, (86, cur_y + 26))
        cur_y += opt_h + 26

    # Bottom navigation bar (y=2100..2400)
    draw.rectangle([(0, 2100), (w, h)], fill=(244, 246, 246))
    draw.line([(0, 2100), (w, 2100)], fill=(220, 224, 226), width=2)
    nav_strip = _render_shaped_text_strip(
        "Home        Courses       QR Code         Quiz        Explore",
        w - 60,
        44,
        28,
        (75, 110, 105),
        (244, 246, 246),
        center=True,
    )
    img.paste(nav_strip, (30, 2185))

    expected_body = f"{question}\n\n" + "\n\n".join(options)
    gt = {
        "id": item["id"],
        "item_number": item["item_number"],
        "screen_title": title,
        "expected_body": expected_body,
    }
    return img, gt


def generate_synthetic_photo(
    base_img: Image.Image,
    mode: str,
) -> Image.Image:
    """Create a synthetic camera photo/scan from a cropped content card."""
    # Crop away phone chrome to simulate photographing a printed/screen card
    w, h = base_img.size
    card = np.array(base_img.crop((0, 330, w, 1950)).convert("RGB"))

    if mode == "rotate_90":
        card = cv2.rotate(card, cv2.ROTATE_90_CLOCKWISE)
    elif mode == "rotate_180":
        card = cv2.rotate(card, cv2.ROTATE_180)
    elif mode == "skew_blur":
        ch, cw, _ = card.shape
        mat = cv2.getRotationMatrix2D((cw // 2, ch // 2), 3.2, 1.0)
        card = cv2.warpAffine(card, mat, (cw, ch), borderValue=(232, 232, 228))
        card = cv2.GaussianBlur(card, (3, 3), 0.9)
    elif mode == "noise_low_contrast":
        # Lower contrast + uneven lighting gradient + sensor noise
        ch, cw, _ = card.shape
        grad = np.linspace(0.68, 0.96, cw, dtype=np.float32)[None, :, None]
        noisy = card.astype(np.float32) * grad * 0.85 + 22.0
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 7.5, size=card.shape).astype(np.float32)
        card = np.clip(noisy + noise, 0, 255).astype(np.uint8)

    return Image.fromarray(card)


def build_synthetic_dataset(out_dir: Path) -> Dict[str, List[Dict[str, object]]]:
    """Generate 12 synthetic screenshots and 6 synthetic degraded photos with ground truth."""
    ss_dir = out_dir / "screenshots"
    ph_dir = out_dir / "photos"
    ss_dir.mkdir(parents=True, exist_ok=True)
    ph_dir.mkdir(parents=True, exist_ok=True)

    ss_manifest: List[Dict[str, object]] = []
    for item in SYNTHETIC_ITEMS:
        img, gt = generate_synthetic_screenshot(item)
        img_path = ss_dir / f"{item['id']}.png"
        txt_path = ss_dir / f"{item['id']}.txt"
        img.save(img_path)
        txt_path.write_text(str(gt["expected_body"]), encoding="utf-8")
        gt["image_path"] = str(img_path)
        ss_manifest.append(gt)

    photo_modes = [
        (0, "skew_blur"),
        (1, "noise_low_contrast"),
        (2, "rotate_90"),
        (4, "rotate_180"),
        (6, "skew_blur"),
        (8, "noise_low_contrast"),
    ]
    ph_manifest: List[Dict[str, object]] = []
    for idx, (item_idx, p_mode) in enumerate(photo_modes, 1):
        item = SYNTHETIC_ITEMS[item_idx]
        base_img, gt = generate_synthetic_screenshot(item)
        ph_img = generate_synthetic_photo(base_img, p_mode)
        ph_id = f"photo_{idx:02d}_{p_mode}"
        img_path = ph_dir / f"{ph_id}.jpg"
        txt_path = ph_dir / f"{ph_id}.txt"
        ph_img.save(img_path, quality=88)
        txt_path.write_text(str(gt["expected_body"]), encoding="utf-8")
        ph_manifest.append(
            {
                "id": ph_id,
                "mode": p_mode,
                "expected_body": gt["expected_body"],
                "image_path": str(img_path),
            }
        )

    manifest = {"screenshots": ss_manifest, "photos": ph_manifest}
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
