# TamilOCR Batch — Accuracy Report (Measured Results Only)

> **Important**: Synthetic accuracy does NOT equal real-world accuracy. Synthetic images use clean digital rendering and controlled distortions; real screenshots and camera photos vary in fonts, compression, lighting, and UI layouts.
> **Note on Synthetic Font Rendering**: Pillow on Windows was built without `libraqm` (`raqm=False`), which breaks Tamil vowel-sign reordering (`ெ/ே/ை`) when calling `ImageDraw.text` directly. Therefore, synthetic text strips were shaped via Windows GDI/Uniscribe (`Nirmala UI`) and composited into Pillow screenshots.

## 1. Real Sample Fixture Result
- **File**: `tests\fixtures\Screenshot_2026-12-08-20-06-24-151_in.gov.tnsedstudent.tnemis.jpg`
- **Chosen Engine**: `tesseract (original psm=11)`
- **Grapheme-cluster CER (`\X`)**: `0.0000` (0.00%)
- **Word WER**: `0.0000` (0.00%)
- **Counter (`1 / 267`) Match**: `True`
- **Screen Title (`அறிவோம் தெளிவோம்`) Match**: `True`
- **Chrome Excluded Check** (clock/battery/bottom menu absent from main text): `leaked=[]`
- **Elapsed**: `31.32s`

| Engine Candidate | CER | WER | Mean Conf |
|---|---:|---:|---:|
| tesseract (upscaled_2x psm=6) | 0.0000 | 0.0000 | 87.33 |
| tesseract (upscaled_2x psm=4) | 0.0000 | 0.0000 | 87.33 |
| tesseract (grayscale_contrast psm=6) | 0.0000 | 0.0000 | 83.58 |
| tesseract (original psm=11) | 0.0000 | 0.0000 | 95.33 |
| easyocr (original) | 0.0169 | 0.1111 | 75.36 |

## 2. Synthetic Screenshots (12 images, Content-only mode)
- **Pipeline Mean CER (`\X`)**: `0.0782` (7.82%)
- **Pipeline Mean WER**: `0.1149` (11.49%)
- **Counter (`n / 267`) Accuracy**: `100.0%`
- **Chrome Leaks**: `0`
- **Total Runtime**: `214.59s`

| Engine / Variant | Mean CER | Mean WER | Mean Conf |
|---|---:|---:|---:|
| `easyocr:original:psm=None` | 0.1215 | 0.1604 | 72.54 |
| `tesseract:grayscale_contrast:psm=6` | 0.1648 | 0.2106 | 86.67 |
| `tesseract:original:psm=11` | 0.1567 | 0.2016 | 92.02 |
| `tesseract:upscaled_2x:psm=4` | 0.1056 | 0.1487 | 90.42 |
| `tesseract:upscaled_2x:psm=6` | 0.1656 | 0.2178 | 86.39 |

## 3. Synthetic Degraded Photos (6 images: blur, noise/low contrast, 90/180 deg rotation)

| Preset Mode | Pipeline Mean CER | Pipeline Mean WER | Elapsed |
|---|---:|---:|---:|
| `photo` preset (OSD rotate + CLAHE + denoise + deskew) | 0.1337 | 0.1789 | 124.29s |
| `screenshot` preset (no photo preprocessing) | 0.4302 | 0.7509 | 133.9s |

### Photo Preset Per-Engine Breakdown
| Engine / Variant | Mean CER | Mean WER | Mean Conf |
|---|---:|---:|---:|
| `easyocr:photo_clahe_deskew:psm=None` | 0.4262 | 0.5549 | 76.31 |
| `tesseract:photo_binarized:psm=6` | 0.4507 | 0.6501 | 65.61 |
| `tesseract:photo_clahe_deskew:psm=3` | 0.4347 | 0.4556 | 56.78 |
| `tesseract:photo_clahe_deskew:psm=6` | 0.3178 | 0.5037 | 67.15 |
| `tesseract:upscaled_2x:psm=4` | 0.1473 | 0.2255 | 87.41 |

## 4. Worst Cases Observed (Synthetic Photos & Screenshots)
| File | Preset Detected | CER | WER | Chosen Engine |
|---|---|---:|---:|---|
| `syn_02.png` | `screenshot` | 0.3333 | 0.4000 | `tesseract (upscaled_2x psm=4)` |
| `syn_05.png` | `screenshot` | 0.1158 | 0.1667 | `tesseract (original psm=11)` |
| `syn_07.png` | `screenshot` | 0.1039 | 0.1176 | `tesseract (original psm=11)` |
| `syn_09.png` | `screenshot` | 0.1000 | 0.1111 | `tesseract (original psm=11)` |
| `syn_11.png` | `screenshot` | 0.0946 | 0.1250 | `tesseract (original psm=11)` |
| `photo_04_rotate_180.jpg` | `screenshot` | 0.6105 | 0.7778 | `easyocr (photo_clahe_deskew psm=None)` |
| `photo_06_noise_low_contrast.jpg` | `photo` | 0.1000 | 0.1111 | `tesseract (photo_clahe_deskew psm=3)` |
| `photo_05_skew_blur.jpg` | `screenshot` | 0.0779 | 0.1176 | `tesseract (photo_clahe_deskew psm=6)` |
| `photo_01_skew_blur.jpg` | `screenshot` | 0.0137 | 0.0667 | `tesseract (photo_clahe_deskew psm=3)` |
| `photo_02_noise_low_contrast.jpg` | `photo` | 0.0000 | 0.0000 | `tesseract (photo_clahe_deskew psm=3)` |

## 5. Defaults Chosen From Measured Numbers
- **Default Chrome Mode**: `content_only` (0 chrome leaks observed on sample fixture and synthetic screenshots; stores `item_number` and `screen_title` separately).
- **Default Preset Mode**: `auto` (`screenshot` preset avoids binarisation/denoise on clean digital captures; `photo` preset runs OSD orientation + CLAHE + denoise + deskew on camera/rotated captures).
- **Default Engine Arbitration**: Both `tesseract (tam+eng, --oem 1)` and `easyocr (ta+en)` run locally and are ranked by confidence, Tamil-script sanity, and cross-engine line agreement.

## 6. Known Limitations
- Handwriting, severe motion blur, curved/folded pages, extreme low light, and very small low-DPI text significantly degrade both Tesseract and EasyOCR accuracy.
- No OCR pipeline can guarantee 100% accuracy; always review flagged (`needs-review`) items.
- Synthetic accuracy does not equal real-world accuracy.
