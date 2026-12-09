"""OCR engines (Tesseract, EasyOCR, optional Vision AI) and engine arbitration."""

from __future__ import annotations

import base64
import difflib
import io
import os
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract
import requests
from PIL import Image


TAMIL_CHAR_RE = re.compile(r"[\u0B80-\u0BFF]")
TAMIL_COMBINING_RE = re.compile(r"[\u0B82\u0BBE-\u0BCD\u0BD7]")
VISION_PROMPT = (
    "Transcribe exactly the text visible in this image. Do not translate, "
    "explain, summarise, or add anything. Keep line breaks. Output only the text."
)
COMMENTARY_PATTERNS = (
    re.compile(r"^\s*(here is|here's|transcription|translated|translation|note:|explanation)\b", re.I),
    re.compile(r"```"),
    re.compile(r"^\s*\*\*.*\*\*\s*$", re.M),
)

_EASYOCR_LOCK = threading.Lock()
_EASYOCR_READER: Any = None


@dataclass
class LineResult:
    text: str
    confidence: float
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    paragraph_break_before: bool = False


@dataclass
class EngineResult:
    engine: str
    variant: str
    psm: Optional[int]
    text: str
    lines: List[LineResult]
    mean_confidence: float
    sanity_score: float
    agreement_score: float
    total_score: float
    chosen: bool = False
    reason: str = ""
    rejected_reason: str = ""


def detect_blank_lines(image: Image.Image) -> List[Tuple[int, int, int, int]]:
    """
    Detect drawn horizontal blank-fill lines (e.g. '__________') in an image.
    Returns bounding boxes (x1, y1, x2, y2) in image coordinates.
    """
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if h < 40 or w < 80:
        return []

    # Dark pixels on light background
    inv = np.where(gray < 170, 255, 0).astype(np.uint8)
    min_line_w = max(45, int(w * 0.06))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_line_w, 1))
    horiz = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(horiz, connectivity=8)
    blanks: List[Tuple[int, int, int, int]] = []
    for idx in range(1, num_labels):
        x, y, bw, bh, area = stats[idx]
        # True underline: thin vertically (<= 10px), wide horizontally (<= 65% of image width)
        if 1 <= bh <= 10 and min_line_w <= bw <= int(w * 0.65):
            # Ignore full card dividers or border lines at extreme edges
            if x > 5 and (x + bw) < (w - 5) and y > 5 and (y + bh) < (h - 5):
                # Ensure area just above/below isn't a solid rectangle border
                pad_y1 = max(0, y - 14)
                pad_y2 = min(h, y + bh + 14)
                patch = inv[pad_y1:pad_y2, x : x + bw]
                density = float((patch > 0).mean())
                if density < 0.35:
                    blanks.append((int(x), int(y), int(x + bw), int(y + bh)))
    return blanks


def _inject_blanks_into_lines(
    lines: List[LineResult],
    blanks: List[Tuple[int, int, int, int]],
    scale_factor: float = 1.0,
) -> List[LineResult]:
    """Insert '__________' into OCR lines where a drawn underline has no overlapping OCR text."""
    if not blanks or not lines:
        return lines

    # Convert line boxes into original coordinate space
    updated = [
        LineResult(
            text=ln.text,
            confidence=ln.confidence,
            bbox=ln.bbox,
            paragraph_break_before=ln.paragraph_break_before,
        )
        for ln in lines
    ]

    for bx1, by1, bx2, by2 in blanks:
        sbx1 = int(round(bx1 * scale_factor))
        sby1 = int(round(by1 * scale_factor))
        sbx2 = int(round(bx2 * scale_factor))
        sby2 = int(round(by2 * scale_factor))
        b_cy = (sby1 + sby2) / 2.0

        best_idx = -1
        best_dist = 1e9
        for idx, ln in enumerate(updated):
            lx1, ly1, lx2, ly2 = ln.bbox
            if lx2 <= lx1 and ly2 <= ly1:
                continue
            lh = max(12, ly2 - ly1)
            # Underline sits at baseline/bottom of the text line
            if (ly1 - lh * 0.4) <= b_cy <= (ly2 + lh * 0.6):
                dist = abs(b_cy - ly2)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

        if best_idx >= 0:
            ln = updated[best_idx]
            if "___" in ln.text:
                # Normalize any partial OCR underline noise like '___.' or '__...'
                ln.text = re.sub(r"_{2,}[.\-_,]*", "__________", ln.text)
                continue
            # Remove stray partial-underline punctuation tokens like '_.' or '...' at start/end
            cleaned_tokens = [
                t for t in ln.text.split()
                if not re.fullmatch(r"[_\.\-—–~]{1,5}", t)
            ]
            clean_line = " ".join(cleaned_tokens)
            lx1, ly1, lx2, ly2 = ln.bbox
            if sbx2 <= lx1 + 20:
                ln.text = f"__________ {clean_line}".strip()
            elif sbx1 >= lx2 - 20:
                ln.text = f"{clean_line} __________".strip()
            else:
                ln.text = f"__________ {clean_line}".strip()
            ln.bbox = (min(lx1, sbx1), min(ly1, sby1), max(lx2, sbx2), max(ly2, sby2))

    return updated


def _tamil_script_sanity(text: str) -> float:
    """
    Score Tamil script sanity in [0.0, 1.0].
    Penalizes orphaned leading combining marks, consecutive combining signs, and control/junk ratios.
    """
    if not text.strip():
        return 0.0
    nfc = unicodedata.normalize("NFC", text)
    tokens = nfc.split()
    if not tokens:
        return 0.0

    bad_tokens = 0
    for tok in tokens:
        if TAMIL_COMBINING_RE.match(tok[0]):
            bad_tokens += 1
            continue
        if re.search(r"[\u0B82\u0BBE-\u0BCD\u0BD7]{2,}", tok):
            bad_tokens += 1
            continue
        # Weird mixed symbol inside Tamil token
        if TAMIL_CHAR_RE.search(tok) and re.search(r"[|~`^\\<>{}\[\]]", tok):
            bad_tokens += 1

    # Penalize excessive isolated symbol tokens
    symbol_only = sum(
        1 for t in tokens if len(t) == 1 and not t.isalnum() and not TAMIL_CHAR_RE.match(t) and t not in {".", ",", ":", "-", "?"}
    )
    penalty = (bad_tokens + 0.5 * symbol_only) / max(1, len(tokens))
    return max(0.0, min(1.0, 1.0 - penalty * 1.4))


def _lines_to_text(lines: List[LineResult]) -> str:
    out: List[str] = []
    for idx, ln in enumerate(lines):
        if idx > 0 and ln.paragraph_break_before and out and out[-1] != "":
            out.append("")
        out.append(ln.text)
    return "\n".join(out).strip()


def run_tesseract_candidate(
    variant_name: str,
    image: Image.Image,
    psm: int,
    tesseract_cmd: str,
    tessdata_dir: str,
    blanks: List[Tuple[int, int, int, int]],
    base_width: int,
) -> EngineResult:
    """Run Tesseract with --oem 1 and extract line-level confidence & bounding boxes."""
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    if tessdata_dir:
        os.environ["TESSDATA_PREFIX"] = tessdata_dir
    cfg = f"--oem 1 --psm {psm}"
    data = pytesseract.image_to_data(
        image, lang="tam+eng", config=cfg, output_type=pytesseract.Output.DICT
    )

    grouped: Dict[Tuple[int, int, int], List[int]] = {}
    order: List[Tuple[int, int, int]] = []
    for i, raw_tok in enumerate(data["text"]):
        tok = str(raw_tok).strip()
        if not tok:
            continue
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(i)

    lines: List[LineResult] = []
    prev_block_par: Optional[Tuple[int, int]] = None
    prev_y2: Optional[int] = None

    for key in order:
        idxs = grouped[key]
        words: List[str] = []
        confs: List[float] = []
        xs, ys, x2s, y2s = [], [], [], []
        for i in idxs:
            wtxt = str(data["text"][i]).strip()
            conf = float(data["conf"][i])
            if conf < 0:
                continue
            words.append(wtxt)
            confs.append(conf)
            x, y, bw, bh = (
                int(data["left"][i]),
                int(data["top"][i]),
                int(data["width"][i]),
                int(data["height"][i]),
            )
            xs.append(x)
            ys.append(y)
            x2s.append(x + bw)
            y2s.append(y + bh)

        if not words:
            continue

        line_text = " ".join(words)
        mean_conf = sum(confs) / len(confs) if confs else 0.0
        bbox = (min(xs), min(ys), max(x2s), max(y2s))
        cur_bp = (key[0], key[1])
        para_break = False
        if psm != 11 and prev_block_par is not None and cur_bp != prev_block_par:
            para_break = True
        elif prev_y2 is not None and (bbox[1] - prev_y2) > max(28, int((bbox[3] - bbox[1]) * 1.35)):
            para_break = True

        lines.append(
            LineResult(
                text=line_text,
                confidence=round(mean_conf, 2),
                bbox=bbox,
                paragraph_break_before=para_break,
            )
        )
        prev_block_par = cur_bp
        prev_y2 = bbox[3]

    scale_factor = image.size[0] / float(max(1, base_width))
    lines = _inject_blanks_into_lines(lines, blanks, scale_factor=scale_factor)
    text = _lines_to_text(lines)
    mean_c = round(sum(l.confidence for l in lines) / len(lines), 2) if lines else 0.0
    sanity = round(_tamil_script_sanity(text), 4)
    return EngineResult(
        engine="tesseract",
        variant=variant_name,
        psm=psm,
        text=text,
        lines=lines,
        mean_confidence=mean_c,
        sanity_score=sanity,
        agreement_score=0.0,
        total_score=0.0,
    )


def _patch_easyocr_tamil_charset() -> None:
    """Fix EasyOCR 1.7.2 truncated Tamil character list in config.py using ta_char.txt."""
    import easyocr.config as easyocr_cfg

    tamil_cfg = easyocr_cfg.recognition_models.get("gen1", {}).get("tamil_g1")
    if tamil_cfg and tamil_cfg["characters"].endswith("ழ"):
        ta_char_file = os.path.join(os.path.dirname(easyocr_cfg.__file__), "character", "ta_char.txt")
        if os.path.isfile(ta_char_file):
            with open(ta_char_file, "r", encoding="utf-8") as fh:
                ta_chars = "".join(line.strip() for line in fh if line.strip())
            en_prefix = (
                "0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            )
            tamil_cfg["characters"] = en_prefix + ta_chars


def _get_easyocr_reader(model_dir: Optional[str] = None) -> Any:
    global _EASYOCR_READER
    with _EASYOCR_LOCK:
        if _EASYOCR_READER is None:
            _patch_easyocr_tamil_charset()
            import easyocr
            import torch

            use_gpu = bool(torch.cuda.is_available())
            kwargs: Dict[str, Any] = {"gpu": use_gpu, "verbose": False}
            if model_dir:
                os.makedirs(model_dir, exist_ok=True)
                kwargs["model_storage_directory"] = model_dir
            _EASYOCR_READER = easyocr.Reader(["ta", "en"], **kwargs)
        return _EASYOCR_READER


def run_easyocr_candidate(
    variant_name: str,
    image: Image.Image,
    blanks: List[Tuple[int, int, int, int]],
    base_width: int,
    model_dir: Optional[str] = None,
) -> EngineResult:
    """Run EasyOCR ['ta', 'en'] and cluster boxes into reading-order lines."""
    reader = _get_easyocr_reader(model_dir=model_dir)
    arr = np.array(image.convert("RGB"))
    raw = reader.readtext(arr, detail=1, paragraph=False)

    boxes: List[Tuple[int, int, int, int, str, float]] = []
    for bbox_pts, txt, conf in raw:
        clean = str(txt).strip()
        if not clean:
            continue
        xs = [int(p[0]) for p in bbox_pts]
        ys = [int(p[1]) for p in bbox_pts]
        boxes.append((min(xs), min(ys), max(xs), max(ys), clean, float(conf) * 100.0))

    if not boxes:
        return EngineResult(
            engine="easyocr",
            variant=variant_name,
            psm=None,
            text="",
            lines=[],
            mean_confidence=0.0,
            sanity_score=0.0,
            agreement_score=0.0,
            total_score=0.0,
        )

    # Sort top-to-bottom, cluster into horizontal lines using vertical center overlap
    boxes.sort(key=lambda b: ((b[1] + b[3]) / 2.0, b[0]))
    clusters: List[List[Tuple[int, int, int, int, str, float]]] = []
    for box in boxes:
        bx1, by1, bx2, by2, _, _ = box
        b_cy = (by1 + by2) / 2.0
        b_h = max(10, by2 - by1)
        placed = False
        for cl in clusters:
            cl_y1 = min(item[1] for item in cl)
            cl_y2 = max(item[3] for item in cl)
            cl_cy = (cl_y1 + cl_y2) / 2.0
            if abs(b_cy - cl_cy) <= max(b_h, cl_y2 - cl_y1) * 0.55:
                cl.append(box)
                placed = True
                break
        if not placed:
            clusters.append([box])

    lines: List[LineResult] = []
    prev_y2: Optional[int] = None
    for cl in clusters:
        cl.sort(key=lambda b: b[0])
        line_text = " ".join(item[4] for item in cl)
        mean_c = sum(item[5] for item in cl) / len(cl)
        bbox = (
            min(item[0] for item in cl),
            min(item[1] for item in cl),
            max(item[2] for item in cl),
            max(item[3] for item in cl),
        )
        para_break = prev_y2 is not None and (bbox[1] - prev_y2) > max(24, (bbox[3] - bbox[1]) * 0.9)
        lines.append(
            LineResult(
                text=line_text,
                confidence=round(mean_c, 2),
                bbox=bbox,
                paragraph_break_before=para_break,
            )
        )
        prev_y2 = bbox[3]

    scale_factor = image.size[0] / float(max(1, base_width))
    lines = _inject_blanks_into_lines(lines, blanks, scale_factor=scale_factor)
    text = _lines_to_text(lines)
    mean_conf = round(sum(l.confidence for l in lines) / len(lines), 2) if lines else 0.0
    sanity = round(_tamil_script_sanity(text), 4)
    return EngineResult(
        engine="easyocr",
        variant=variant_name,
        psm=None,
        text=text,
        lines=lines,
        mean_confidence=mean_conf,
        sanity_score=sanity,
        agreement_score=0.0,
        total_score=0.0,
    )


def validate_vision_output(vision_text: str, local_reference_text: str) -> Tuple[bool, str]:
    """
    Validate untrusted Vision AI transcription output.
    Reject commentary, translations, markdown, or low overlap with local OCR.
    """
    cleaned = unicodedata.normalize("NFC", vision_text or "").strip()
    if not cleaned:
        return False, "Vision AI returned empty text."

    for pat in COMMENTARY_PATTERNS:
        if pat.search(cleaned):
            return False, "Vision AI output contained commentary or markdown formatting."

    local_clean = unicodedata.normalize("NFC", local_reference_text or "").strip()
    if local_clean:
        local_tamil = len(TAMIL_CHAR_RE.findall(local_clean))
        vision_tamil = len(TAMIL_CHAR_RE.findall(cleaned))
        if local_tamil >= 6 and vision_tamil < max(2, int(local_tamil * 0.3)):
            return False, "Vision AI output appears translated or missing Tamil script."

        ratio = difflib.SequenceMatcher(
            None,
            re.sub(r"\s+", " ", local_clean),
            re.sub(r"\s+", " ", cleaned),
        ).ratio()
        local_words = local_clean.split()
        vision_words = cleaned.split()
        word_ratio = difflib.SequenceMatcher(None, local_words, vision_words).ratio()
        if ratio < 0.35 or (len(local_words) >= 2 and word_ratio < 0.25):
            return (
                False,
                f"Vision AI output has low overlap (char={ratio:.2f}, word={word_ratio:.2f}) with local OCR.",
            )

    return True, "Accepted"


def run_vision_ai(
    image: Image.Image,
    provider: str,
    api_key: str,
    model: str,
    local_reference_text: str,
) -> EngineResult:
    """Run optional Vision AI transcription when explicitly consented and API key is configured."""
    if not api_key:
        return EngineResult(
            engine="vision_ai",
            variant="content",
            psm=None,
            text="",
            lines=[],
            mean_confidence=0.0,
            sanity_score=0.0,
            agreement_score=0.0,
            total_score=0.0,
            rejected_reason="No Vision AI API key configured.",
        )

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    raw_text = ""
    try:
        if provider == "openai":
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model or "gpt-4o-mini",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": VISION_PROMPT},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                                },
                            ],
                        }
                    ],
                    "temperature": 0,
                },
                timeout=45,
            )
            resp.raise_for_status()
            raw_text = resp.json()["choices"][0]["message"]["content"]
        else:
            # Default: Gemini REST API
            mdl = model or "gemini-2.5-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
            resp = requests.post(
                url,
                json={
                    "contents": [
                        {
                            "parts": [
                                {"text": VISION_PROMPT},
                                {"inline_data": {"mime_type": "image/png", "data": b64}},
                            ]
                        }
                    ],
                    "generationConfig": {"temperature": 0.0},
                },
                timeout=45,
            )
            resp.raise_for_status()
            parts = resp.json()["candidates"][0]["content"]["parts"]
            raw_text = "".join(p.get("text", "") for p in parts)
    except Exception as exc:
        return EngineResult(
            engine="vision_ai",
            variant="content",
            psm=None,
            text="",
            lines=[],
            mean_confidence=0.0,
            sanity_score=0.0,
            agreement_score=0.0,
            total_score=0.0,
            rejected_reason=f"Vision AI request failed: {type(exc).__name__}",
        )

    ok, msg = validate_vision_output(raw_text, local_reference_text)
    if not ok:
        return EngineResult(
            engine="vision_ai",
            variant="content",
            psm=None,
            text="",
            lines=[],
            mean_confidence=0.0,
            sanity_score=0.0,
            agreement_score=0.0,
            total_score=0.0,
            rejected_reason=msg,
        )

    lines = [LineResult(text=ln, confidence=90.0) for ln in raw_text.strip().splitlines() if ln.strip()]
    sanity = round(_tamil_script_sanity(raw_text), 4)
    return EngineResult(
        engine="vision_ai",
        variant="content",
        psm=None,
        text=raw_text.strip(),
        lines=lines,
        mean_confidence=90.0,
        sanity_score=sanity,
        agreement_score=1.0,
        total_score=95.0,
        reason="Vision AI validated against local OCR",
    )


def _line_level_agreement(a_lines: List[LineResult], b_lines: List[LineResult]) -> float:
    """Compute symmetric F1-style line-level similarity so missing lines are penalized."""
    a_texts = [re.sub(r"\s+", " ", l.text.strip()) for l in a_lines if l.text.strip()]
    b_texts = [re.sub(r"\s+", " ", l.text.strip()) for l in b_lines if l.text.strip()]
    if not a_texts or not b_texts:
        return 0.0
    prec_sims = [
        max(difflib.SequenceMatcher(None, at, bt).ratio() for bt in b_texts)
        for at in a_texts
    ]
    rec_sims = [
        max(difflib.SequenceMatcher(None, bt, at).ratio() for at in a_texts)
        for bt in b_texts
    ]
    prec = sum(prec_sims) / len(prec_sims)
    rec = sum(rec_sims) / len(rec_sims)
    if prec + rec == 0:
        return 0.0
    return round((2.0 * prec * rec) / (prec + rec), 4)


def choose_best_candidate(candidates: List[EngineResult]) -> EngineResult:
    """
    Rank OCR candidates by confidence, Tamil-script sanity, completeness coverage,
    and symmetric cross-engine agreement.
    """
    non_empty = [c for c in candidates if c.text.strip() and not c.rejected_reason]
    if not non_empty:
        fallback = candidates[0]
        fallback.chosen = True
        fallback.reason = "No text detected across OCR engines."
        return fallback

    # Reference character length from highest-sanity peer to catch dropped blocks/options
    sane_peers = [c for c in non_empty if c.sanity_score >= 0.85]
    max_sane_chars = max((len(c.text.strip()) for c in sane_peers), default=len(non_empty[0].text.strip()))

    distinct_engines = {c.engine for c in non_empty}
    for c in non_empty:
        peers = [p for p in non_empty if (p.engine != c.engine if len(distinct_engines) > 1 else p is not c)]
        if peers:
            c.agreement_score = round(
                max(_line_level_agreement(c.lines, p.lines) for p in peers), 4
            )
        else:
            c.agreement_score = 1.0

        # Coverage ratio relative to fullest sane extraction (prevents truncated output with high conf from winning)
        coverage = min(1.0, len(c.text.strip()) / max(1, max_sane_chars))
        c.total_score = round(
            0.40 * c.mean_confidence
            + 20.0 * c.sanity_score
            + 22.0 * c.agreement_score
            + 18.0 * coverage,
            2,
        )

    best = max(non_empty, key=lambda c: c.total_score)
    best.chosen = True
    psm_info = f" psm={best.psm}" if best.psm is not None else ""
    best.reason = (
        f"Selected {best.engine} ({best.variant}{psm_info}): "
        f"conf={best.mean_confidence:.1f}, sanity={best.sanity_score:.2f}, "
        f"agreement={best.agreement_score:.2f}, score={best.total_score:.1f}"
    )
    return best
