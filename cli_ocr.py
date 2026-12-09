"""Phase 1 CLI test runner for TamilOCR Batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import load_config
from app.pipeline import PipelineOptions, run_image_pipeline
from app.security import validate_and_load_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TamilOCR Batch pipeline on a single image.")
    parser.add_argument(
        "image_path",
        nargs="?",
        default=str(
            Path("tests")
            / "fixtures"
            / "Screenshot_2026-12-08-20-06-24-151_in.gov.tnsedstudent.tnemis.jpg"
        ),
        help="Path to the input image.",
    )
    parser.add_argument("--mode", choices=["content_only", "everything"], default="content_only")
    parser.add_argument("--preset", choices=["auto", "screenshot", "photo"], default="auto")
    parser.add_argument("--no-easyocr", action="store_true", help="Run Tesseract only.")
    parser.add_argument("--no-merge", action="store_true", help="Do not merge wrapped lines.")
    parser.add_argument("--hide-noise", action="store_true", help="Hide pure-noise lines.")
    args = parser.parse_args()

    cfg = load_config()
    img_path = Path(args.image_path)
    raw = img_path.read_bytes()
    validated = validate_and_load_image(
        raw,
        img_path.name,
        max_bytes=cfg.max_file_size_bytes,
        max_dim=cfg.max_image_dim,
    )

    opts = PipelineOptions(
        chrome_mode=args.mode,
        preset=args.preset,
        use_tesseract=True,
        use_easyocr=not args.no_easyocr,
        confidence_threshold=cfg.confidence_threshold,
        merge_wrapped_lines=not args.no_merge,
        hide_noise=args.hide_noise,
    )
    result = run_image_pipeline(validated.image, cfg, opts)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
