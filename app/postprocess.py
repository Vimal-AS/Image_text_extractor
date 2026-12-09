"""Conservative post-processing, line flagging, noise filtering, and NFC normalization."""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from app.ocr_engines import EngineResult, LineResult


OPTION_START_RE = re.compile(r"^\s*(?:\d{1,2}\s*[.)]|[\(\[]?(?:[a-dA-D]|[ivxIVX]{1,4}|[அ-ஔ])[\)\].:])\s+")
NOISE_LINE_RE = re.compile(r"^[\s|_~=+\-*`^\\/<>\[\]{}().,:;!?'\"•·—–]+$")
TAMIL_CHAR_RE = re.compile(r"[\u0B80-\u0BFF]")
LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
TAMIL_COMBINING_RE = re.compile(r"[\u0B82\u0BBE-\u0BCD\u0BD7]")


@dataclass
class FlaggedLine:
    line_index: int
    text: str
    confidence: float
    needs_review: bool
    reasons: List[str] = field(default_factory=list)


@dataclass
class PostprocessResult:
    text: str
    status: str  # "done" | "no-text" | "needs-review"
    mean_confidence: float
    needs_review: bool
    review_reasons: List[str]
    flagged_lines: List[FlaggedLine]
    hidden_noise_lines: List[str]


def _strip_control_chars(text: str) -> str:
    """Keep only newline, tab, and non-control characters."""
    return "".join(
        ch for ch in text if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C"
    )


def _is_mixed_script_gibberish(line: str) -> bool:
    """Detect suspicious mixed-script noise inside a single word or isolated gibberish."""
    for tok in line.split():
        has_ta = bool(TAMIL_CHAR_RE.search(tok))
        has_lat = bool(LATIN_CHAR_RE.search(tok))
        if has_ta and has_lat:
            # Allow things like "1.இனப்பெருக்கம்" (digits), reject Latin+Tamil fused in one word
            return True
        if TAMIL_COMBINING_RE.match(tok[0]):
            return True
        if re.search(r"[\u0B82\u0BBE-\u0BCD\u0BD7]{2,}", tok):
            return True
    return False


def _merge_wrapped_lines(lines: List[LineResult]) -> List[LineResult]:
    """
    Merge soft-wrapped lines inside the same paragraph while preserving
    option starts, blank paragraph breaks, and terminal sentence endings.
    """
    if not lines:
        return []
    merged: List[LineResult] = []
    for ln in lines:
        txt = ln.text.strip()
        if not txt:
            continue
        if not merged or ln.paragraph_break_before or OPTION_START_RE.match(txt):
            merged.append(
                LineResult(
                    text=txt,
                    confidence=ln.confidence,
                    bbox=ln.bbox,
                    paragraph_break_before=ln.paragraph_break_before,
                )
            )
            continue

        prev = merged[-1]
        prev_txt = prev.text.strip()
        # Keep separate if previous line clearly ended a sentence or is an option/header
        if prev_txt.endswith((".", "?", "!", ":")) or OPTION_START_RE.match(prev_txt):
            # Actually if previous line was an option that wrapped mid-sentence (didn't end with .), merge!
            if prev_txt.endswith((".", "?", "!", ":")):
                merged.append(
                    LineResult(
                        text=txt,
                        confidence=ln.confidence,
                        bbox=ln.bbox,
                        paragraph_break_before=False,
                    )
                )
                continue

        # Merge wrapped continuation
        prev.text = f"{prev_txt} {txt}".strip()
        prev.confidence = round((prev.confidence + ln.confidence) / 2.0, 2)
        prev.bbox = (
            min(prev.bbox[0], ln.bbox[0]),
            min(prev.bbox[1], ln.bbox[1]),
            max(prev.bbox[2], ln.bbox[2]),
            max(prev.bbox[3], ln.bbox[3]),
        )
    return merged


def postprocess_ocr(
    chosen: EngineResult,
    all_candidates: List[EngineResult],
    confidence_threshold: float = 70.0,
    merge_wrapped: bool = True,
    hide_noise: bool = False,
) -> PostprocessResult:
    """
    Normalize OCR output conservatively (NFC only), optionally merge wrapped lines
    and hide pure-noise lines (always tracking hidden lines), and flag uncertain lines.
    """
    if not chosen.text.strip():
        return PostprocessResult(
            text="",
            status="no-text",
            mean_confidence=0.0,
            needs_review=False,
            review_reasons=[],
            flagged_lines=[],
            hidden_noise_lines=[],
        )

    # Normalize lines conservatively
    norm_lines: List[LineResult] = []
    for ln in chosen.lines:
        txt = unicodedata.normalize("NFC", _strip_control_chars(ln.text))
        txt = txt.rstrip()
        if not txt.strip():
            continue
        norm_lines.append(
            LineResult(
                text=txt.strip(),
                confidence=ln.confidence,
                bbox=ln.bbox,
                paragraph_break_before=ln.paragraph_break_before,
            )
        )

    hidden_noise: List[str] = []
    if hide_noise:
        kept: List[LineResult] = []
        for ln in norm_lines:
            if NOISE_LINE_RE.match(ln.text) or (
                len(ln.text) == 1 and not ln.text.isalnum() and not TAMIL_CHAR_RE.match(ln.text)
            ):
                hidden_noise.append(ln.text)
            else:
                kept.append(ln)
        norm_lines = kept

    if not norm_lines:
        return PostprocessResult(
            text="",
            status="no-text",
            mean_confidence=0.0,
            needs_review=False,
            review_reasons=[],
            flagged_lines=[],
            hidden_noise_lines=hidden_noise,
        )

    if merge_wrapped:
        norm_lines = _merge_wrapped_lines(norm_lines)

    # Peer lines from other engines for disagreement checking (apply same merge setting!)
    peer_lines: List[str] = []
    for cand in all_candidates:
        if cand is not chosen and cand.engine != chosen.engine and cand.text.strip():
            cand_norm = [
                LineResult(
                    text=unicodedata.normalize("NFC", _strip_control_chars(l.text)).strip(),
                    confidence=l.confidence,
                    bbox=l.bbox,
                    paragraph_break_before=l.paragraph_break_before,
                )
                for l in cand.lines
                if l.text.strip()
            ]
            if merge_wrapped:
                cand_norm = _merge_wrapped_lines(cand_norm)
            peer_lines.extend(l.text for l in cand_norm if l.text)

    flagged: List[FlaggedLine] = []
    image_reasons: List[str] = []
    out_chunks: List[str] = []

    for idx, ln in enumerate(norm_lines):
        reasons: List[str] = []
        if ln.confidence < confidence_threshold:
            reasons.append(f"Low confidence ({ln.confidence:.1f} < {confidence_threshold:.0f})")
        if _is_mixed_script_gibberish(ln.text):
            reasons.append("Odd mixed-script or malformed Tamil cluster")
        if peer_lines:
            best_sim = max(
                difflib.SequenceMatcher(None, ln.text, pl).ratio() for pl in peer_lines
            )
            if best_sim < 0.65:
                reasons.append(f"Engines disagree (similarity={best_sim:.2f})")

        is_flagged = len(reasons) > 0
        flagged.append(
            FlaggedLine(
                line_index=idx,
                text=ln.text,
                confidence=ln.confidence,
                needs_review=is_flagged,
                reasons=reasons,
            )
        )
        for r in reasons:
            if r not in image_reasons:
                image_reasons.append(r)

        if idx > 0 and ln.paragraph_break_before and out_chunks and out_chunks[-1] != "":
            out_chunks.append("")
        out_chunks.append(ln.text)

    final_text = unicodedata.normalize("NFC", "\n".join(out_chunks).strip())
    mean_conf = round(sum(f.confidence for f in flagged) / len(flagged), 2) if flagged else 0.0
    needs_review = any(f.needs_review for f in flagged) or mean_conf < confidence_threshold
    if mean_conf < confidence_threshold and not any("Low confidence" in r for r in image_reasons):
        image_reasons.append(f"Image mean confidence ({mean_conf:.1f}) below threshold")

    status = "needs-review" if needs_review else "done"
    return PostprocessResult(
        text=final_text,
        status=status,
        mean_confidence=mean_conf,
        needs_review=needs_review,
        review_reasons=image_reasons,
        flagged_lines=flagged,
        hidden_noise_lines=hidden_noise,
    )
