import fs from "node:fs/promises";
import path from "node:path";
import os from "node:os";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import sharp from "sharp";
import { Document, HeadingLevel, Packer, Paragraph, TextRun } from "docx";

const execFileAsync = promisify(execFile);

const TESSERACT_EXE = process.env.TESSERACT_PATH || "C:\\Program Files\\Tesseract-OCR\\tesseract.exe";
const WORK_DIR = process.argv[2] ? path.resolve(process.argv[2]) : process.cwd();
const TESSDATA_DIR = path.join(WORK_DIR, "tessdata");
const IMAGE_EXTENSIONS = new Set([".png", ".jpg", ".jpeg", ".webp", ".bmp"]);
const CONCURRENCY = Math.min(6, Math.max(2, Math.floor(os.cpus().length / 2) || 2));

/**
 * Preprocess a screenshot for cleaner Tamil + English OCR:
 * - Auto-crops mobile status bar & bottom navigation bar on tall full-screen captures
 * - Converts to grayscale and increases contrast so faint grey options remain readable
 */
async function preprocessImage(imagePath) {
  const image = sharp(imagePath);
  const metadata = await image.metadata();
  const width = metadata.width || 0;
  const height = metadata.height || 0;

  let pipeline = sharp(imagePath);

  if (width > 0 && height > 0 && height / width >= 1.85) {
    const topCrop = Math.round(height * 0.095);
    const bottomCrop = Math.round(height * 0.12);
    const cropHeight = height - topCrop - bottomCrop;
    if (cropHeight > 100) {
      pipeline = pipeline.extract({ left: 0, top: topCrop, width, height: cropHeight });
    }
  }

  // Upscale smaller crops slightly and stretch contrast without hard thresholding
  const targetWidth = width > 0 && width < 1000 ? Math.round(width * 1.5) : null;
  if (targetWidth) {
    pipeline = pipeline.resize({ width: targetWidth });
  }

  return pipeline
    .grayscale()
    .linear(1.55, -110)
    .png()
    .toBuffer();
}

/**
 * Run Tesseract OCR on an image buffer via temporary PNG file.
 */
async function runTesseract(imageBuffer, tempFilePath) {
  await fs.writeFile(tempFilePath, imageBuffer);
  try {
    const { stdout } = await execFileAsync(
      TESSERACT_EXE,
      [
        tempFilePath,
        "stdout",
        "--tessdata-dir",
        TESSDATA_DIR,
        "-l",
        "tam+eng",
        "--psm",
        "3",
      ],
      { maxBuffer: 10 * 1024 * 1024, encoding: "utf8" }
    );
    return cleanOcrText(stdout);
  } finally {
    await fs.unlink(tempFilePath).catch(() => {});
  }
}

/**
 * Normalize whitespace and remove stray blank lines from OCR output.
 */
function cleanOcrText(raw) {
  return raw
    .replace(/\r\n/g, "\n")
    .replace(/\u200c/g, "")
    .split("\n")
    .map((line) => line.trimEnd())
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/**
 * Process items with bounded concurrency while preserving original order.
 */
async function mapConcurrent(items, limit, worker) {
  const results = new Array(items.length);
  let nextIndex = 0;

  async function runWorker() {
    while (true) {
      const current = nextIndex++;
      if (current >= items.length) return;
      results[current] = await worker(items[current], current);
    }
  }

  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, () => runWorker()));
  return results;
}

/**
 * Build and write the Word (.docx) document and a plain-text companion (.txt).
 */
async function saveOutputs(entries) {
  const children = [
    new Paragraph({
      text: "Tamil OCR Extracted Text",
      heading: HeadingLevel.TITLE,
      spacing: { after: 120 },
    }),
    new Paragraph({
      children: [
        new TextRun({
          text: `Total screenshots processed: ${entries.length}`,
          italics: true,
          color: "555555",
          font: "Nirmala UI",
          size: 20,
        }),
      ],
      spacing: { after: 300 },
    }),
  ];

  const textSections = [];

  for (const entry of entries) {
    children.push(
      new Paragraph({
        text: `Screenshot ${entry.index}: ${entry.filename}`,
        heading: HeadingLevel.HEADING_2,
        spacing: { before: 260, after: 120 },
      })
    );

    const lines = (entry.text || "[No text detected]").split("\n");
    for (const line of lines) {
      children.push(
        new Paragraph({
          children: [
            new TextRun({
              text: line,
              font: "Nirmala UI",
              size: 22,
            }),
          ],
          spacing: { after: line === "" ? 120 : 60 },
        })
      );
    }

    textSections.push(`=== Screenshot ${entry.index}: ${entry.filename} ===\n${entry.text || "[No text detected]"}`);
  }

  const doc = new Document({
    sections: [{ children }],
  });

  const buffer = await Packer.toBuffer(doc);
  let docxPath = path.join(WORK_DIR, "Tamil_Extracted_Text.docx");
  try {
    await fs.writeFile(docxPath, buffer);
  } catch (err) {
    if (err.code === "EBUSY" || err.code === "EPERM") {
      const stamp = new Date().toISOString().replace(/[:.]/g, "-");
      docxPath = path.join(WORK_DIR, `Tamil_Extracted_Text_${stamp}.docx`);
      await fs.writeFile(docxPath, buffer);
    } else {
      throw err;
    }
  }

  const txtPath = docxPath.replace(/\.docx$/i, ".txt");
  await fs.writeFile(txtPath, textSections.join("\n\n"), "utf8");
  return { docxPath, txtPath };
}

async function main() {
  // Verify prerequisites
  await fs.access(TESSERACT_EXE);
  await fs.access(path.join(TESSDATA_DIR, "tam.traineddata"));

  const dirEntries = await fs.readdir(WORK_DIR, { withFileTypes: true });
  const files = dirEntries
    .filter((entry) => entry.isFile() && IMAGE_EXTENSIONS.has(path.extname(entry.name).toLowerCase()))
    .map((entry) => entry.name)
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" }));

  if (files.length === 0) {
    console.log(`No image files found in ${WORK_DIR}`);
    return;
  }

  console.log(`Found ${files.length} images. Running Tamil+English OCR (concurrency=${CONCURRENCY})...`);
  const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), "tamil-ocr-"));
  let completed = 0;

  try {
    const results = await mapConcurrent(files, CONCURRENCY, async (filename, idx) => {
      const imagePath = path.join(WORK_DIR, filename);
      const tempPng = path.join(tempDir, `img_${idx}.png`);
      try {
        const processed = await preprocessImage(imagePath);
        const text = await runTesseract(processed, tempPng);
        completed++;
        console.log(`[${completed}/${files.length}] Processed: ${filename}`);
        return { index: idx + 1, filename, text };
      } catch (err) {
        completed++;
        console.error(`[${completed}/${files.length}] Failed (${filename}): ${err.message}`);
        return { index: idx + 1, filename, text: `[OCR Error: ${err.message}]` };
      }
    });

    const { docxPath, txtPath } = await saveOutputs(results);
    console.log(`\nDone! Saved:\n- Word Doc: ${docxPath}\n- Text Backup: ${txtPath}`);
  } finally {
    await fs.rm(tempDir, { recursive: true, force: true }).catch(() => {});
  }
}

main().catch((err) => {
  console.error("Fatal error:", err);
  process.exit(1);
});
