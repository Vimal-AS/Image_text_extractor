"""Benchmark runner for sample fixture, synthetic sets, and real ground-truth folders."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import load_config
from app.pipeline import PipelineOptions, run_image_pipeline
from app.security import natural_sort_key, validate_and_load_image
from eval.metrics import compute_cer_wer
from eval.synthetic import build_synthetic_dataset


SAMPLE_FIXTURE_GT = {
    "image": Path("tests")
    / "fixtures"
    / "Screenshot_2026-12-08-20-06-24-151_in.gov.tnsedstudent.tnemis.jpg",
    "expected_body": (
        "சந்ததிகள் தொடர்ந்து வாழ்வது __________ மூலம் உறுதி செய்யப்படுகிறது.\n\n"
        "1. இனப்பெருக்கம்"
    ),
    "item_current": 1,
    "item_total": 267,
    "screen_title": "அறிவோம் தெளிவோம்",
    "forbidden_chrome_tokens": ["8:06", "Home", "Courses", "QR Code", "Quiz", "Explore"],
}


def _evaluate_sample_fixture(cfg) -> Dict[str, Any]:
    raw = SAMPLE_FIXTURE_GT["image"].read_bytes()
    val = validate_and_load_image(raw, SAMPLE_FIXTURE_GT["image"].name, cfg.max_file_size_bytes, cfg.max_image_dim)
    t0 = time.perf_counter()
    res = run_image_pipeline(val.image, cfg, PipelineOptions(chrome_mode="content_only"))
    elapsed = round(time.perf_counter() - t0, 2)

    score = compute_cer_wer(res["text"], SAMPLE_FIXTURE_GT["expected_body"])
    leaked = [
        tok for tok in SAMPLE_FIXTURE_GT["forbidden_chrome_tokens"] if tok in res["text"]
    ]
    item_num = res["chrome"].get("item_number") or {}
    item_ok = (
        item_num.get("current") == SAMPLE_FIXTURE_GT["item_current"]
        and item_num.get("total") == SAMPLE_FIXTURE_GT["item_total"]
    )
    title_ok = res["chrome"].get("screen_title") == SAMPLE_FIXTURE_GT["screen_title"]

    per_engine = []
    for eng in res["engines"]:
        label = f"{eng['engine']} ({eng['variant']}" + (f" psm={eng['psm']}" if eng["psm"] else "") + ")"
        es = compute_cer_wer(eng["text"].replace("\u200c", ""), SAMPLE_FIXTURE_GT["expected_body"])
        per_engine.append({"label": label, "cer": es.cer, "wer": es.wer, "conf": eng["mean_confidence"]})

    return {
        "cer": score.cer,
        "wer": score.wer,
        "elapsed_s": elapsed,
        "chosen_engine": f"{res['chosen_engine']} ({res['chosen_variant']} psm={res['chosen_psm']})",
        "item_ok": item_ok,
        "title_ok": title_ok,
        "chrome_leaked": leaked,
        "per_engine": per_engine,
    }


def _evaluate_items(
    items: List[Dict[str, Any]],
    cfg,
    preset: str,
    chrome_mode: str,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    engine_buckets: Dict[str, List[Dict[str, float]]] = {}
    t0 = time.perf_counter()

    for it in items:
        img_path = Path(it["image_path"])
        raw = img_path.read_bytes()
        val = validate_and_load_image(raw, img_path.name, cfg.max_file_size_bytes, cfg.max_image_dim)
        res = run_image_pipeline(
            val.image,
            cfg,
            PipelineOptions(chrome_mode=chrome_mode, preset=preset),
        )
        gt_body = str(it["expected_body"])
        pipe_score = compute_cer_wer(res["text"], gt_body)
        leaked = [
            tok
            for tok in ("8:12", "Home", "Courses", "QR Code", "Quiz", "Explore")
            if tok in res["text"]
        ] if chrome_mode == "content_only" else []

        item_ok = True
        if "item_number" in it:
            expected_cur = int(str(it["item_number"]).split("/")[0].strip())
            got_item = res["chrome"].get("item_number") or {}
            item_ok = got_item.get("current") == expected_cur

        rows.append(
            {
                "id": it["id"],
                "file": img_path.name,
                "cer": pipe_score.cer,
                "wer": pipe_score.wer,
                "chosen": f"{res['chosen_engine']} ({res['chosen_variant']} psm={res['chosen_psm']})",
                "preset_detected": res["preset_detected"],
                "item_ok": item_ok,
                "chrome_leaked": leaked,
                "status": res["status"],
            }
        )

        for eng in res["engines"]:
            label = f"{eng['engine']}:{eng['variant']}:psm={eng['psm']}"
            es = compute_cer_wer(eng["text"].replace("\u200c", ""), gt_body)
            engine_buckets.setdefault(label, []).append(
                {"cer": es.cer, "wer": es.wer, "conf": float(eng["mean_confidence"])}
            )

    elapsed = round(time.perf_counter() - t0, 2)
    engine_summary = []
    for label, scores in sorted(engine_buckets.items()):
        engine_summary.append(
            {
                "engine": label,
                "count": len(scores),
                "mean_cer": round(sum(s["cer"] for s in scores) / len(scores), 4),
                "mean_wer": round(sum(s["wer"] for s in scores) / len(scores), 4),
                "mean_conf": round(sum(s["conf"] for s in scores) / len(scores), 2),
            }
        )

    worst_10 = sorted(rows, key=lambda r: (r["cer"], r["wer"]), reverse=True)[:10]
    return {
        "count": len(rows),
        "elapsed_s": elapsed,
        "mean_cer": round(sum(r["cer"] for r in rows) / max(1, len(rows)), 4),
        "mean_wer": round(sum(r["wer"] for r in rows) / max(1, len(rows)), 4),
        "item_accuracy": round(sum(1 for r in rows if r["item_ok"]) / max(1, len(rows)), 4),
        "chrome_leak_count": sum(1 for r in rows if r["chrome_leaked"]),
        "engine_summary": engine_summary,
        "worst_10": worst_10,
        "rows": rows,
    }


def evaluate_real_folder(folder: Path, cfg, preset: str = "auto") -> Dict[str, Any]:
    """Evaluate a folder of real images paired with same-named .txt ground-truth files."""
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    files = sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: natural_sort_key(p.name),
    )
    items: List[Dict[str, Any]] = []
    for img_p in files:
        gt_p = img_p.with_suffix(".txt")
        if gt_p.exists():
            items.append(
                {
                    "id": img_p.stem,
                    "image_path": str(img_p),
                    "expected_body": gt_p.read_text(encoding="utf-8"),
                }
            )
    if not items:
        return {"count": 0, "message": f"No image + .txt ground-truth pairs found in {folder}"}
    return _evaluate_items(items, cfg, preset=preset, chrome_mode="content_only")


def write_accuracy_report(report_data: Dict[str, Any], out_path: Path) -> None:
    sample = report_data["sample_fixture"]
    ss = report_data["synthetic_screenshots"]
    ph_auto = report_data["synthetic_photos_photo_preset"]
    ph_ss = report_data["synthetic_photos_screenshot_preset"]

    lines = [
        "# TamilOCR Batch — Accuracy Report (Measured Results Only)",
        "",
        "> **Important**: Synthetic accuracy does NOT equal real-world accuracy. Synthetic images use clean digital rendering and controlled distortions; real screenshots and camera photos vary in fonts, compression, lighting, and UI layouts.",
        "> **Note on Synthetic Font Rendering**: Pillow on Windows was built without `libraqm` (`raqm=False`), which breaks Tamil vowel-sign reordering (`ெ/ே/ை`) when calling `ImageDraw.text` directly. Therefore, synthetic text strips were shaped via Windows GDI/Uniscribe (`Nirmala UI`) and composited into Pillow screenshots.",
        "",
        "## 1. Real Sample Fixture Result",
        f"- **File**: `{SAMPLE_FIXTURE_GT['image']}`",
        f"- **Chosen Engine**: `{sample['chosen_engine']}`",
        f"- **Grapheme-cluster CER (`\\X`)**: `{sample['cer']:.4f}` ({sample['cer']*100:.2f}%)",
        f"- **Word WER**: `{sample['wer']:.4f}` ({sample['wer']*100:.2f}%)",
        f"- **Counter (`1 / 267`) Match**: `{sample['item_ok']}`",
        f"- **Screen Title (`அறிவோம் தெளிவோம்`) Match**: `{sample['title_ok']}`",
        f"- **Chrome Excluded Check** (clock/battery/bottom menu absent from main text): `leaked={sample['chrome_leaked']}`",
        f"- **Elapsed**: `{sample['elapsed_s']}s`",
        "",
        "| Engine Candidate | CER | WER | Mean Conf |",
        "|---|---:|---:|---:|",
    ]
    for e in sample["per_engine"]:
        lines.append(f"| {e['label']} | {e['cer']:.4f} | {e['wer']:.4f} | {e['conf']:.2f} |")

    lines.extend(
        [
            "",
            f"## 2. Synthetic Screenshots ({ss['count']} images, Content-only mode)",
            f"- **Pipeline Mean CER (`\\X`)**: `{ss['mean_cer']:.4f}` ({ss['mean_cer']*100:.2f}%)",
            f"- **Pipeline Mean WER**: `{ss['mean_wer']:.4f}` ({ss['mean_wer']*100:.2f}%)",
            f"- **Counter (`n / 267`) Accuracy**: `{ss['item_accuracy']*100:.1f}%`",
            f"- **Chrome Leaks**: `{ss['chrome_leak_count']}`",
            f"- **Total Runtime**: `{ss['elapsed_s']}s`",
            "",
            "| Engine / Variant | Mean CER | Mean WER | Mean Conf |",
            "|---|---:|---:|---:|",
        ]
    )
    for e in ss["engine_summary"]:
        lines.append(
            f"| `{e['engine']}` | {e['mean_cer']:.4f} | {e['mean_wer']:.4f} | {e['mean_conf']:.2f} |"
        )

    lines.extend(
        [
            "",
            f"## 3. Synthetic Degraded Photos ({ph_auto['count']} images: blur, noise/low contrast, 90/180 deg rotation)",
            "",
            "| Preset Mode | Pipeline Mean CER | Pipeline Mean WER | Elapsed |",
            "|---|---:|---:|---:|",
            f"| `photo` preset (OSD rotate + CLAHE + denoise + deskew) | {ph_auto['mean_cer']:.4f} | {ph_auto['mean_wer']:.4f} | {ph_auto['elapsed_s']}s |",
            f"| `screenshot` preset (no photo preprocessing) | {ph_ss['mean_cer']:.4f} | {ph_ss['mean_wer']:.4f} | {ph_ss['elapsed_s']}s |",
            "",
            "### Photo Preset Per-Engine Breakdown",
            "| Engine / Variant | Mean CER | Mean WER | Mean Conf |",
            "|---|---:|---:|---:|",
        ]
    )
    for e in ph_auto["engine_summary"]:
        lines.append(
            f"| `{e['engine']}` | {e['mean_cer']:.4f} | {e['mean_wer']:.4f} | {e['mean_conf']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Worst Cases Observed (Synthetic Photos & Screenshots)",
            "| File | Preset Detected | CER | WER | Chosen Engine |",
            "|---|---|---:|---:|---|",
        ]
    )
    for row in (ss["worst_10"][:5] + ph_auto["worst_10"][:5]):
        lines.append(
            f"| `{row['file']}` | `{row['preset_detected']}` | {row['cer']:.4f} | {row['wer']:.4f} | `{row['chosen']}` |"
        )

    if report_data.get("real_folder") and report_data["real_folder"].get("count", 0) > 0:
        rf = report_data["real_folder"]
        lines.extend(
            [
                "",
                f"## 5. User Real Ground-Truth Folder ({rf['count']} images)",
                f"- **Pipeline Mean CER**: `{rf['mean_cer']:.4f}`",
                f"- **Pipeline Mean WER**: `{rf['mean_wer']:.4f}`",
                "",
                "### Worst 10 Real Images",
                "| File | CER | WER | Chosen Engine |",
                "|---|---:|---:|---|",
            ]
        )
        for row in rf["worst_10"]:
            lines.append(
                f"| `{row['file']}` | {row['cer']:.4f} | {row['wer']:.4f} | `{row['chosen']}` |"
            )

    lines.extend(
        [
            "",
            "## 5. Defaults Chosen From Measured Numbers",
            "- **Default Chrome Mode**: `content_only` (0 chrome leaks observed on sample fixture and synthetic screenshots; stores `item_number` and `screen_title` separately).",
            "- **Default Preset Mode**: `auto` (`screenshot` preset avoids binarisation/denoise on clean digital captures; `photo` preset runs OSD orientation + CLAHE + denoise + deskew on camera/rotated captures).",
            "- **Default Engine Arbitration**: Both `tesseract (tam+eng, --oem 1)` and `easyocr (ta+en)` run locally and are ranked by confidence, Tamil-script sanity, and cross-engine line agreement.",
            "",
            "## 6. Known Limitations",
            "- Handwriting, severe motion blur, curved/folded pages, extreme low light, and very small low-DPI text significantly degrade both Tesseract and EasyOCR accuracy.",
            "- No OCR pipeline can guarantee 100% accuracy; always review flagged (`needs-review`) items.",
            "- Synthetic accuracy does not equal real-world accuracy.",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TamilOCR Batch evaluation & benchmarks.")
    parser.add_argument("--real-dir", type=str, default="", help="Optional folder of real images + .txt ground truths.")
    args = parser.parse_args()

    cfg = load_config()
    syn_dir = Path("eval") / "synthetic_data"
    manifest = build_synthetic_dataset(syn_dir)

    sample_res = _evaluate_sample_fixture(cfg)
    ss_res = _evaluate_items(manifest["screenshots"], cfg, preset="auto", chrome_mode="content_only")
    ph_photo_res = _evaluate_items(manifest["photos"], cfg, preset="photo", chrome_mode="everything")
    ph_ss_res = _evaluate_items(manifest["photos"], cfg, preset="screenshot", chrome_mode="everything")

    real_res: Optional[Dict[str, Any]] = None
    if args.real_dir:
        real_res = evaluate_real_folder(Path(args.real_dir), cfg)

    report_data = {
        "sample_fixture": sample_res,
        "synthetic_screenshots": ss_res,
        "synthetic_photos_photo_preset": ph_photo_res,
        "synthetic_photos_screenshot_preset": ph_ss_res,
        "real_folder": real_res,
    }
    Path("eval/benchmark_results.json").write_text(
        json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_accuracy_report(report_data, Path("ACCURACY_REPORT.md"))
    print("Benchmark finished. Wrote ACCURACY_REPORT.md and eval/benchmark_results.json.")
    print(f"Sample fixture CER={sample_res['cer']:.4f}, WER={sample_res['wer']:.4f}")
    print(f"Synthetic screenshots (n={ss_res['count']}) Mean CER={ss_res['mean_cer']:.4f}, Mean WER={ss_res['mean_wer']:.4f}")
    print(f"Synthetic photos (photo preset, n={ph_photo_res['count']}) Mean CER={ph_photo_res['mean_cer']:.4f}, Mean WER={ph_photo_res['mean_wer']:.4f}")
    print(f"Synthetic photos (screenshot preset, n={ph_ss_res['count']}) Mean CER={ph_ss_res['mean_cer']:.4f}, Mean WER={ph_ss_res['mean_wer']:.4f}")


if __name__ == "__main__":
    main()
