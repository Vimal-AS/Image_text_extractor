"""End-to-end single-image OCR pipeline combining validation, chrome removal, engines, and postprocess."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from app.chrome import ChromeResult, separate_chrome
from app.config import AppConfig
from app.image_prep import build_variants, classify_image_type
from app.ocr_engines import (
    EngineResult,
    choose_best_candidate,
    detect_blank_lines,
    run_easyocr_candidate,
    run_tesseract_candidate,
    run_vision_ai,
)
from app.postprocess import PostprocessResult, postprocess_ocr


@dataclass
class PipelineOptions:
    chrome_mode: str = "content_only"  # "content_only" | "everything"
    crop_top_pct: Optional[float] = None
    crop_bottom_pct: Optional[float] = None
    preset: str = "auto"  # "auto" | "screenshot" | "photo"
    use_tesseract: bool = True
    use_easyocr: bool = True
    use_vision_ai: bool = False
    vision_consent: bool = False
    confidence_threshold: float = 70.0
    merge_wrapped_lines: bool = True
    hide_noise: bool = False
    forced_engine: Optional[str] = None  # optional override: "tesseract" | "easyocr" | "vision_ai"


def run_image_pipeline(
    image: Image.Image,
    cfg: AppConfig,
    opts: Optional[PipelineOptions] = None,
) -> Dict[str, Any]:
    """Run full OCR pipeline on an already-validated, EXIF-corrected PIL Image."""
    opts = opts or PipelineOptions(confidence_threshold=cfg.confidence_threshold)

    chrome: ChromeResult = separate_chrome(
        image=image,
        tesseract_cmd=cfg.tesseract_cmd,
        tessdata_dir=str(cfg.tessdata_dir),
        mode=opts.chrome_mode,
        crop_top_pct=opts.crop_top_pct,
        crop_bottom_pct=opts.crop_bottom_pct,
    )

    detected_preset, prep_metrics = classify_image_type(chrome.content_image)
    active_preset = detected_preset if opts.preset == "auto" else opts.preset

    variants, applied_rotation = build_variants(
        chrome.content_image,
        preset=active_preset,
        tesseract_cmd=cfg.tesseract_cmd,
        tessdata_dir=str(cfg.tessdata_dir),
    )

    blanks = detect_blank_lines(variants["original"])
    base_width = variants["original"].size[0]
    candidates: List[EngineResult] = []

    if opts.use_tesseract:
        if active_preset == "screenshot":
            tess_jobs = [
                ("upscaled_2x", 6),
                ("upscaled_2x", 4),
                ("grayscale_contrast", 6),
                ("original", 11),
            ]
        else:
            tess_jobs = [
                ("photo_clahe_deskew", 3),
                ("photo_clahe_deskew", 6),
                ("upscaled_2x", 4),
                ("photo_binarized", 6),
            ]
        for v_name, psm in tess_jobs:
            if v_name not in variants:
                continue
            candidates.append(
                run_tesseract_candidate(
                    variant_name=v_name,
                    image=variants[v_name],
                    psm=psm,
                    tesseract_cmd=cfg.tesseract_cmd,
                    tessdata_dir=str(cfg.tessdata_dir),
                    blanks=blanks,
                    base_width=base_width,
                )
            )

    if opts.use_easyocr:
        easy_dir = str(cfg.easyocr_dir)
        # Use original for large images (much faster on CPU) and upscaled_2x only for smaller crops
        if active_preset == "photo" and "photo_clahe_deskew" in variants:
            easy_variant = "photo_clahe_deskew"
        elif base_width < 900 and "upscaled_2x" in variants:
            easy_variant = "upscaled_2x"
        else:
            easy_variant = "original"
        candidates.append(
            run_easyocr_candidate(
                variant_name=easy_variant,
                image=variants[easy_variant],
                blanks=blanks,
                base_width=base_width,
                model_dir=easy_dir,
            )
        )

    local_best = choose_best_candidate(candidates) if candidates else None

    if opts.use_vision_ai and opts.vision_consent and cfg.vision_ai_api_key:
        ref_text = local_best.text if local_best else ""
        vision_res = run_vision_ai(
            image=variants["original"],
            provider=cfg.vision_ai_provider,
            api_key=cfg.vision_ai_api_key,
            model=cfg.vision_ai_model,
            local_reference_text=ref_text,
        )
        candidates.append(vision_res)
        if not vision_res.rejected_reason and vision_res.text:
            for c in candidates:
                c.chosen = False
            vision_res.chosen = True
            chosen = vision_res
        else:
            chosen = local_best or vision_res
    else:
        chosen = local_best

    if opts.forced_engine and candidates:
        matching = [c for c in candidates if c.engine == opts.forced_engine and c.text.strip() and not c.rejected_reason]
        if matching:
            for c in candidates:
                c.chosen = False
            chosen = max(matching, key=lambda c: c.total_score or c.mean_confidence)
            chosen.chosen = True
            chosen.reason = f"Manually selected engine '{opts.forced_engine}'"

    if chosen is None:
        return {
            "status": "failed",
            "text": "",
            "error": "No OCR engine enabled.",
        }

    post: PostprocessResult = postprocess_ocr(
        chosen=chosen,
        all_candidates=candidates,
        confidence_threshold=opts.confidence_threshold,
        merge_wrapped=opts.merge_wrapped_lines,
        hide_noise=opts.hide_noise,
    )

    return {
        "status": post.status,
        "text": post.text,
        "mean_confidence": post.mean_confidence,
        "needs_review": post.needs_review,
        "review_reasons": post.review_reasons,
        "flagged_lines": [asdict(fl) for fl in post.flagged_lines],
        "hidden_noise_lines": post.hidden_noise_lines,
        "chosen_engine": chosen.engine,
        "chosen_variant": chosen.variant,
        "chosen_psm": chosen.psm,
        "selection_reason": chosen.reason,
        "preset_detected": detected_preset,
        "preset_used": active_preset,
        "prep_metrics": prep_metrics,
        "applied_rotation": applied_rotation,
        "chrome": {
            "mode": chrome.mode,
            "top_pct": chrome.top_pct,
            "bottom_pct": chrome.bottom_pct,
            "auto_detected": chrome.auto_detected,
            "screen_title": chrome.screen_title,
            "item_number": chrome.item_number,
            "excluded_text": chrome.excluded_text,
        },
        "engines": [
            {
                "engine": c.engine,
                "variant": c.variant,
                "psm": c.psm,
                "text": c.text,
                "mean_confidence": c.mean_confidence,
                "sanity_score": c.sanity_score,
                "agreement_score": c.agreement_score,
                "total_score": c.total_score,
                "chosen": c.chosen,
                "reason": c.reason,
                "rejected_reason": c.rejected_reason,
            }
            for c in candidates
        ],
    }
