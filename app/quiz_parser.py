"""Conservative quiz-screen structure parser."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional


OPTION_LINE_RE = re.compile(
    r"^\s*((?:\d{1,2}\s*[.)])|(?:[\(\[]?(?:[a-dA-D]|[ivxIVX]{1,4}|[அ-ஔ])[\)\].:]))\s+(.+)$"
)
SOLUTION_HEADER_RE = re.compile(r"^\s*(?:Solution|தீர்வு(?:/விளக்கம்)?)\s*:?\s*$", re.IGNORECASE)


def parse_quiz_structure(
    text: str,
    chrome: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Split extracted text into item_number, screen_title, question, and options
    when quiz structure is clearly detected. If unclear, return structured=False
    and plain text without guessing.
    """
    chrome = chrome or {}
    item_obj = chrome.get("item_number") or {}
    item_number = item_obj.get("raw") if isinstance(item_obj, dict) else None
    screen_title = chrome.get("screen_title")

    nfc = unicodedata.normalize("NFC", text or "").strip()
    if not nfc:
        return {
            "structured": False,
            "item_number": item_number,
            "screen_title": screen_title,
            "question": "",
            "options": [],
            "plain_text": "",
        }

    lines = [ln.rstrip() for ln in nfc.splitlines()]
    first_option_idx: Optional[int] = None
    for idx, ln in enumerate(lines):
        if OPTION_LINE_RE.match(ln):
            first_option_idx = idx
            break

    # If no clear numbered/lettered option line exists, do not guess
    if first_option_idx is None:
        return {
            "structured": False,
            "item_number": item_number,
            "screen_title": screen_title,
            "question": "",
            "options": [],
            "plain_text": nfc,
        }

    question_lines = [ln.strip() for ln in lines[:first_option_idx] if ln.strip()]
    question = "\n".join(question_lines).strip()

    options: List[str] = []
    in_solution = False
    for ln in lines[first_option_idx:]:
        stripped = ln.strip()
        if not stripped:
            continue
        if SOLUTION_HEADER_RE.match(stripped):
            in_solution = True
            continue
        if in_solution:
            continue
        if OPTION_LINE_RE.match(stripped):
            options.append(stripped)
        elif options:
            # Wrapped continuation of the current option
            options[-1] = f"{options[-1]} {stripped}".strip()

    if not question or not options:
        return {
            "structured": False,
            "item_number": item_number,
            "screen_title": screen_title,
            "question": "",
            "options": [],
            "plain_text": nfc,
        }

    return {
        "structured": True,
        "item_number": item_number,
        "screen_title": screen_title,
        "question": question,
        "options": options[:6],
        "plain_text": nfc,
    }
