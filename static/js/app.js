"use strict";

const state = {
  selectedFiles: [],
  batches: [],
  currentBatchId: null,
  currentBatchData: null,
  filter: "all",
  search: "",
  currentImageId: null,
  currentImageDetail: null,
  needsReviewOnly: false,
  pollTimer: null,
  viewer: { scale: 1, rotate: 0, panX: 0, panY: 0, dragging: false, startX: 0, startY: 0 },
  health: null,
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function clearNode(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function showToast(msg) {
  const bar = document.getElementById("toast-bar");
  bar.textContent = msg;
  bar.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => bar.classList.add("hidden"), 3200);
}

function switchView(name) {
  for (const v of ["upload", "batch", "review", "settings"]) {
    document.getElementById(`view-${v}`).classList.toggle("hidden", v !== name);
    document.getElementById(`view-${v}`).classList.toggle("active", v === name);
    document.getElementById(`tab-${v}`).classList.toggle("active", v === name);
  }
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

function readSettingsFromUI() {
  const topRaw = document.getElementById("set-crop-top").value.trim();
  const botRaw = document.getElementById("set-crop-bottom").value.trim();
  return {
    chrome_mode: document.getElementById("set-chrome-mode").value,
    preset: document.getElementById("set-preset").value,
    confidence_threshold: Number(document.getElementById("set-conf-threshold").value || 70),
    worker_count: Number(document.getElementById("set-worker-count").value || 2),
    crop_top_pct: topRaw === "" ? null : Number(topRaw),
    crop_bottom_pct: botRaw === "" ? null : Number(botRaw),
    use_tesseract: document.getElementById("set-tesseract").checked,
    use_easyocr: document.getElementById("set-easyocr").checked,
    merge_wrapped_lines: document.getElementById("set-merge").checked,
    hide_noise: document.getElementById("set-hide-noise").checked,
    use_vision_ai: document.getElementById("set-vision-ai").checked,
    vision_consent: document.getElementById("set-vision-consent").checked,
  };
}

function saveSettingsLocal() {
  try {
    localStorage.setItem("tamilocr_settings", JSON.stringify(readSettingsFromUI()));
  } catch (_) {}
}

function loadSettingsLocal() {
  try {
    const raw = localStorage.getItem("tamilocr_settings");
    if (!raw) return;
    const s = JSON.parse(raw);
    if (s.chrome_mode) document.getElementById("set-chrome-mode").value = s.chrome_mode;
    if (s.preset) document.getElementById("set-preset").value = s.preset;
    if (s.confidence_threshold !== undefined) document.getElementById("set-conf-threshold").value = s.confidence_threshold;
    if (s.worker_count !== undefined) document.getElementById("set-worker-count").value = s.worker_count;
    if (s.crop_top_pct !== null && s.crop_top_pct !== undefined) document.getElementById("set-crop-top").value = s.crop_top_pct;
    if (s.crop_bottom_pct !== null && s.crop_bottom_pct !== undefined) document.getElementById("set-crop-bottom").value = s.crop_bottom_pct;
    if (s.use_tesseract !== undefined) document.getElementById("set-tesseract").checked = s.use_tesseract;
    if (s.use_easyocr !== undefined) document.getElementById("set-easyocr").checked = s.use_easyocr;
    if (s.merge_wrapped_lines !== undefined) document.getElementById("set-merge").checked = s.merge_wrapped_lines;
    if (s.hide_noise !== undefined) document.getElementById("set-hide-noise").checked = s.hide_noise;
  } catch (_) {}
}

async function checkHealth() {
  const pill = document.getElementById("health-pill");
  const visionHint = document.getElementById("vision-status-hint");
  const visionChk = document.getElementById("set-vision-ai");
  const consentChk = document.getElementById("set-vision-consent");
  try {
    const h = await apiJson("/api/health");
    state.health = h;
    const tessReady = h.tesseract_available && h.tessdata_tam && h.tessdata_eng;
    pill.textContent = tessReady ? "Tesseract (tam+eng) + EasyOCR Ready" : "Check Tesseract / tessdata";
    document.getElementById("limits-hint").textContent =
      `Supports PNG, JPG, JPEG, WEBP, BMP, TIFF · Max ${h.limits.max_batch_files} files/batch · Max ${h.limits.max_file_size_mb} MB/file · Max ${h.limits.max_image_dim} px.`;

    if (!h.vision_ai_configured) {
      visionChk.checked = false;
      visionChk.disabled = true;
      consentChk.checked = false;
      consentChk.disabled = true;
      visionHint.textContent = "Disabled: VISION_AI_API_KEY is not set in .env. Local engines work offline without it.";
    } else {
      visionChk.disabled = false;
      consentChk.disabled = false;
      visionHint.textContent = `Configured provider: ${h.vision_ai_provider}. Requires explicit consent per batch before uploading images externally.`;
    }
  } catch (err) {
    pill.textContent = "Backend unavailable";
  }
}

function addSelectedFiles(fileList) {
  const incoming = Array.from(fileList || []);
  const combined = [...state.selectedFiles, ...incoming];
  state.selectedFiles = combined;
  renderSelectedSummary();
}

function renderSelectedSummary() {
  const box = document.getElementById("selected-summary");
  const txt = document.getElementById("selected-count-text");
  if (state.selectedFiles.length === 0) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  txt.textContent = `${state.selectedFiles.length} file(s) selected`;
}

async function refreshBatchesList() {
  const container = document.getElementById("batches-list");
  clearNode(container);
  try {
    const data = await apiJson("/api/batches");
    state.batches = data.batches || [];
    if (state.batches.length === 0) {
      container.appendChild(el("p", "hint", "No batches yet. Upload screenshots above to begin."));
      return;
    }
    for (const b of state.batches) {
      const row = el("div", "batch-row");
      const info = el("div");
      info.appendChild(el("strong", null, b.name));
      info.appendChild(
        el(
          "div",
          "hint",
          `${b.total_count} images · Done: ${b.done_count || 0} · Review: ${b.review_count || 0} · Failed: ${b.failed_count || 0} · Status: ${b.status}`
        )
      );
      const btns = el("div", "action-group");
      const openBtn = el("button", "btn btn-primary", "Open Batch");
      openBtn.type = "button";
      openBtn.addEventListener("click", () => openBatch(b.id));
      const delBtn = el("button", "btn-danger-outline", "Delete");
      delBtn.type = "button";
      delBtn.addEventListener("click", async () => {
        if (!window.confirm(`Delete batch "${b.name}"?`)) return;
        await apiJson(`/api/batches/${b.id}`, { method: "DELETE" });
        if (state.currentBatchId === b.id) {
          state.currentBatchId = null;
          state.currentBatchData = null;
        }
        await refreshBatchesList();
        showToast("Batch deleted.");
      });
      btns.appendChild(openBtn);
      btns.appendChild(delBtn);
      row.appendChild(info);
      row.appendChild(btns);
      container.appendChild(row);
    }
  } catch (err) {
    container.appendChild(el("p", "hint", `Failed to load batches: ${err.message}`));
  }
}

async function startBatchUpload() {
  if (state.selectedFiles.length === 0) return;
  const maxFiles = state.health?.limits?.max_batch_files || 300;
  if (state.selectedFiles.length > maxFiles) {
    showToast(`Limit exceeded: maximum ${maxFiles} files per batch.`);
    return;
  }

  const settings = readSettingsFromUI();
  if (settings.use_vision_ai && !settings.vision_consent) {
    showToast("Please check the Vision AI external upload consent box first.");
    return;
  }

  const form = new FormData();
  const batchName = document.getElementById("batch-name-input").value.trim();
  if (batchName) form.append("name", batchName);
  form.append("settings", JSON.stringify(settings));
  for (const f of state.selectedFiles) {
    form.append("files", f, f.name);
  }

  const errBox = document.getElementById("upload-errors-box");
  const errList = document.getElementById("upload-errors-list");
  clearNode(errList);
  errBox.classList.add("hidden");

  const startBtn = document.getElementById("btn-start-batch");
  startBtn.disabled = true;
  startBtn.textContent = "Uploading...";
  try {
    const res = await fetch("/api/batches", { method: "POST", body: form });
    const data = await res.json().catch(() => ({}));
    if (data.validation_errors && data.validation_errors.length > 0) {
      errBox.classList.remove("hidden");
      for (const ve of data.validation_errors) {
        errList.appendChild(el("li", null, `${ve.filename}: ${ve.error}`));
      }
    }
    if (!res.ok) {
      throw new Error(data.error || `Upload failed (${res.status})`);
    }
    state.selectedFiles = [];
    document.getElementById("file-picker").value = "";
    document.getElementById("folder-picker").value = "";
    renderSelectedSummary();
    showToast(`Uploaded ${data.accepted_count} file(s). OCR started.`);
    await refreshBatchesList();
    await openBatch(data.batch_id);
  } catch (err) {
    showToast(err.message);
  } finally {
    startBtn.disabled = false;
    startBtn.textContent = "Start OCR Batch";
  }
}

async function openBatch(batchId) {
  state.currentBatchId = batchId;
  switchView("batch");
  await fetchCurrentBatch();
  startBatchPolling();
}

function startBatchPolling() {
  clearInterval(state.pollTimer);
  state.pollTimer = setInterval(async () => {
    if (!state.currentBatchId) return;
    if (document.getElementById("view-batch").classList.contains("hidden")) return;
    await fetchCurrentBatch();
    if (state.currentBatchData && state.currentBatchData.stats.pending === 0 && ["done", "failed"].includes(state.currentBatchData.batch.status)) {
      clearInterval(state.pollTimer);
    }
  }, 2000);
}

function updateGlobalCropShades() {
  const topVal = document.getElementById("global-crop-top").value;
  const botVal = document.getElementById("global-crop-bottom").value;
  document.getElementById("global-crop-top-val").textContent = topVal;
  document.getElementById("global-crop-bottom-val").textContent = botVal;
  const autoOn = document.getElementById("global-crop-auto").checked;
  document.getElementById("global-crop-top-shade").style.height = autoOn ? "0%" : `${topVal}%`;
  document.getElementById("global-crop-bottom-shade").style.height = autoOn ? "0%" : `${botVal}%`;
}

async function fetchCurrentBatch() {
  if (!state.currentBatchId) return;
  const params = new URLSearchParams();
  params.set("filter", state.filter);
  if (state.search.trim()) params.set("q", state.search.trim());

  const data = await apiJson(`/api/batches/${state.currentBatchId}?${params.toString()}`);
  state.currentBatchData = data;
  renderBatchView(data);
}

function renderBatchView(data) {
  const { batch, stats, completeness, images } = data;
  document.getElementById("batch-title").textContent = batch.name;
  document.getElementById("batch-meta").textContent =
    `Total: ${stats.total} · Done: ${stats.done} · Needs Review: ${stats.needs_review} · No Text: ${stats.no_text} · Failed: ${stats.failed} · Duplicates: ${stats.duplicates}`;

  const finished = stats.total - stats.pending;
  const pct = stats.total > 0 ? Math.round((finished / stats.total) * 100) : 0;
  document.getElementById("batch-progress-bar").style.width = `${pct}%`;
  document.getElementById("batch-progress-text").textContent = `${finished} / ${stats.total} (${pct}%)`;
  const isBatchDone = stats.pending === 0 && (batch.status === "done" || batch.status === "failed");
  document.getElementById("batch-eta-text").textContent =
    isBatchDone ? "Completed" : stats.eta_seconds != null ? `ETA: ~${stats.eta_seconds}s` : "Calculating ETA...";

  // Export links
  for (const fmt of ["txt", "csv", "json", "docx", "zip"]) {
    document.getElementById(`exp-${fmt}`).href = `/api/batches/${batch.id}/export/${fmt}`;
  }

  // Completeness box
  const compBox = document.getElementById("completeness-box");
  clearNode(compBox);
  if (completeness && completeness.has_counters) {
    compBox.classList.remove("hidden");
    const missPreview =
      completeness.missing_items.length > 0
        ? completeness.missing_items.slice(0, 20).join(", ") +
          (completeness.missing_items.length > 20 ? ` ... (+${completeness.missing_items.length - 20} more)` : "")
        : "None";
    const dupPreview =
      completeness.duplicate_items.length > 0
        ? completeness.duplicate_items.map((d) => `#${d.item_number} (${d.files.join(", ")})`).join("; ")
        : "None";
    compBox.appendChild(
      el(
        "div",
        null,
        `Counter Completeness (${completeness.found_count} / ${completeness.expected_total} unique items): Missing [${completeness.missing_items.length}]: ${missPreview}`
      )
    );
    compBox.appendChild(el("div", null, `Duplicate Item Numbers: ${dupPreview}`));
  } else {
    compBox.classList.add("hidden");
  }

  // Crop preview image (first image thumbnail)
  if (images.length > 0) {
    const prevImg = document.getElementById("global-crop-preview-img");
    const targetSrc = `/api/images/${images[0].id}/thumb`;
    if (!prevImg.src.endsWith(targetSrc)) prevImg.src = targetSrc;
  }

  // Render thumbnail grid
  const grid = document.getElementById("thumb-grid");
  clearNode(grid);
  if (images.length === 0) {
    grid.appendChild(el("p", "hint", "No images match the current filter/search."));
    return;
  }

  for (const img of images) {
    const card = el("article", "thumb-card");
    const imgWrap = el("div", "thumb-img-wrap");
    const im = document.createElement("img");
    im.src = `/api/images/${img.id}/thumb`;
    im.alt = img.original_filename;
    im.loading = "lazy";
    imgWrap.appendChild(im);
    imgWrap.addEventListener("click", () => openReviewImage(img.id));

    const body = el("div", "thumb-body");
    body.appendChild(el("div", "thumb-name", img.original_filename));

    const badges = el("div", "badge-row");
    badges.appendChild(el("span", `badge ${img.status}`, img.status));
    if (img.mean_confidence > 0) {
      badges.appendChild(el("span", "badge", `${Math.round(img.mean_confidence)}%`));
    }
    if (img.is_edited) {
      badges.appendChild(el("span", "badge edited", "edited"));
    }
    if (img.duplicate_reason) {
      badges.appendChild(el("span", "badge duplicate", `dup: ${img.duplicate_of_filename}`));
    }
    if (img.chrome && img.chrome.item_number && img.chrome.item_number.raw) {
      badges.appendChild(el("span", "badge", img.chrome.item_number.raw));
    }
    body.appendChild(badges);

    const snippetText =
      img.status === "failed"
        ? `Error: ${img.error_message || "Failed"}`
        : img.status === "no-text"
        ? "No text found"
        : img.active_text || (img.status === "queued" ? "Queued..." : "Processing...");
    body.appendChild(el("div", "thumb-snippet", snippetText));

    const actions = el("div", "thumb-actions");
    const reviewBtn = el("button", "btn btn-secondary", "Review");
    reviewBtn.type = "button";
    reviewBtn.addEventListener("click", () => openReviewImage(img.id));
    actions.appendChild(reviewBtn);

    if (img.status === "failed") {
      const retryBtn = el("button", "btn btn-primary", "Retry");
      retryBtn.type = "button";
      retryBtn.addEventListener("click", async () => {
        await apiJson(`/api/images/${img.id}/retry`, { method: "POST" });
        showToast(`Retrying ${img.original_filename}`);
        await fetchCurrentBatch();
        startBatchPolling();
      });
      actions.appendChild(retryBtn);
    } else if (img.active_text) {
      const copyBtn = el("button", "btn btn-ghost", "Copy");
      copyBtn.type = "button";
      copyBtn.addEventListener("click", async () => {
        await navigator.clipboard.writeText(img.active_text);
        showToast("Copied text.");
      });
      actions.appendChild(copyBtn);
    }

    const delBtn = el("button", "btn btn-ghost", "Delete");
    delBtn.type = "button";
    delBtn.addEventListener("click", async () => {
      if (!window.confirm(`Delete ${img.original_filename}?`)) return;
      await apiJson(`/api/images/${img.id}`, { method: "DELETE" });
      await fetchCurrentBatch();
      showToast("Image deleted.");
    });
    actions.appendChild(delBtn);

    body.appendChild(actions);
    card.appendChild(imgWrap);
    card.appendChild(body);
    grid.appendChild(card);
  }
}

function applyViewerTransform() {
  const im = document.getElementById("rev-image");
  const v = state.viewer;
  im.style.transform = `translate(${v.panX}px, ${v.panY}px) scale(${v.scale}) rotate(${v.rotate}deg)`;
  document.getElementById("btn-zoom-reset").textContent = `${Math.round(v.scale * 100)}%`;
}

function resetViewerTransform() {
  state.viewer.scale = 1;
  state.viewer.rotate = 0;
  state.viewer.panX = 0;
  state.viewer.panY = 0;
  applyViewerTransform();
}

function getReviewList() {
  const imgs = state.currentBatchData?.images || [];
  if (state.needsReviewOnly) {
    return imgs.filter((i) => i.needs_review || i.status === "failed");
  }
  return imgs;
}

async function openReviewImage(imageId) {
  state.currentImageId = imageId;
  switchView("review");
  resetViewerTransform();

  const data = await apiJson(`/api/images/${imageId}`);
  state.currentImageDetail = data.image;
  renderReviewDetail(data.image);
}

function renderReviewDetail(img) {
  const list = getReviewList();
  const idx = list.findIndex((i) => i.id === img.id);
  document.getElementById("rev-position").textContent =
    idx >= 0 ? `${idx + 1} / ${list.length}` : "1 / 1";

  document.getElementById("rev-filename").textContent = img.original_filename;
  document.getElementById("rev-image").src = `/api/images/${img.id}/file?t=${encodeURIComponent(img.updated_at)}`;
  document.getElementById("btn-rev-dl-txt").href = `/api/images/${img.id}/export/txt`;

  const chrome = img.chrome || {};
  const itemRaw = chrome.item_number?.raw || "--";
  const title = chrome.screen_title || "--";
  document.getElementById("rev-chrome-meta").textContent =
    `Preset: ${img.preset_used || "--"} (detected ${img.preset_detected || "--"}) · Mode: ${chrome.mode || "--"} · Crop top ${chrome.top_pct ?? 0}% / bottom ${chrome.bottom_pct ?? 0}% · Item: ${itemRaw} · Title: ${title}`;

  const badges = document.getElementById("rev-badges");
  clearNode(badges);
  badges.appendChild(el("span", `badge ${img.status}`, img.status));
  badges.appendChild(el("span", "badge", `Conf: ${Math.round(img.mean_confidence)}%`));
  if (img.is_edited) badges.appendChild(el("span", "badge edited", "edited"));
  if (img.duplicate_reason) badges.appendChild(el("span", "badge duplicate", `dup of ${img.duplicate_of_filename}`));

  document.getElementById("rev-selection-reason").textContent = img.selection_reason || "";
  const ta = document.getElementById("rev-textarea");
  ta.value = img.active_text || "";

  // Flagged lines (click to jump & highlight inside textarea)
  const flaggedBox = document.getElementById("rev-flagged-lines");
  clearNode(flaggedBox);
  const flagged = img.flagged_lines || [];
  if (flagged.length === 0) {
    flaggedBox.appendChild(el("p", "hint", "No line diagnostics."));
  } else {
    for (const fl of flagged) {
      const btn = el("button", `flagged-item ${fl.needs_review ? "warn" : ""}`);
      btn.type = "button";
      const label = fl.needs_review
        ? `[${Math.round(fl.confidence)}%] ${fl.text} — ${(fl.reasons || []).join("; ")}`
        : `[${Math.round(fl.confidence)}%] ${fl.text}`;
      btn.textContent = label;
      btn.addEventListener("click", () => {
        const val = ta.value;
        const pos = val.indexOf(fl.text);
        ta.focus();
        if (pos >= 0) {
          ta.setSelectionRange(pos, pos + fl.text.length);
        }
      });
      flaggedBox.appendChild(btn);
    }
  }

  // Engine switcher
  const engBox = document.getElementById("rev-engines-list");
  clearNode(engBox);
  const engines = img.engines || [];
  engines.forEach((eng, eIdx) => {
    const isChosen =
      eng.engine === img.chosen_engine &&
      eng.variant === img.chosen_variant &&
      (eng.psm ?? null) === (img.chosen_psm ?? null);
    const btn = el("button", `engine-item ${isChosen ? "active" : ""}`);
    btn.type = "button";
    const psmTxt = eng.psm != null ? ` psm=${eng.psm}` : "";
    const statusTxt = eng.rejected_reason ? ` [REJECTED: ${eng.rejected_reason}]` : "";
    btn.textContent = `${eng.engine} (${eng.variant}${psmTxt}) · conf=${Math.round(eng.mean_confidence)}% · score=${eng.total_score}${statusTxt}`;
    btn.addEventListener("click", async () => {
      if (eng.rejected_reason) {
        showToast(eng.rejected_reason);
        return;
      }
      const updated = await apiJson(`/api/images/${img.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ selected_engine_index: eIdx }),
      });
      state.currentImageDetail = updated.image;
      renderReviewDetail(updated.image);
      showToast(`Switched to ${eng.engine} (${eng.variant})`);
    });
    engBox.appendChild(btn);
  });

  // Hidden noise lines
  const noiseWrap = document.getElementById("rev-hidden-noise-wrap");
  const noisePre = document.getElementById("rev-hidden-noise");
  const hiddenNoise = img.hidden_noise_lines || [];
  if (hiddenNoise.length > 0) {
    noiseWrap.classList.remove("hidden");
    noisePre.textContent = hiddenNoise.join("\n");
  } else {
    noiseWrap.classList.add("hidden");
  }

  // Sync per-image re-run controls
  const ov = img.overrides || {};
  document.getElementById("rev-opt-mode").value = ov.chrome_mode || chrome.mode || "content_only";
  document.getElementById("rev-opt-preset").value = ov.preset || "auto";
  document.getElementById("rev-opt-top").value = ov.crop_top_pct ?? "";
  document.getElementById("rev-opt-bottom").value = ov.crop_bottom_pct ?? "";
}

async function stepReview(delta) {
  const list = getReviewList();
  if (list.length === 0) {
    showToast("No items match the current review filter.");
    return;
  }
  const curIdx = list.findIndex((i) => i.id === state.currentImageId);
  const nextIdx = curIdx < 0 ? 0 : (curIdx + delta + list.length) % list.length;
  await openReviewImage(list[nextIdx].id);
}

function wireEvents() {
  // Navigation tabs
  document.getElementById("tab-upload").addEventListener("click", () => switchView("upload"));
  document.getElementById("tab-batch").addEventListener("click", () => {
    if (!state.currentBatchId && state.batches.length > 0) {
      openBatch(state.batches[0].id);
    } else {
      switchView("batch");
    }
  });
  document.getElementById("tab-review").addEventListener("click", () => {
    if (state.currentImageId) {
      switchView("review");
    } else if (state.currentBatchData?.images?.length) {
      openReviewImage(state.currentBatchData.images[0].id);
    } else {
      showToast("Open a batch and select an image to review.");
    }
  });
  document.getElementById("tab-settings").addEventListener("click", () => switchView("settings"));

  // Clear all data
  document.getElementById("btn-clear-all").addEventListener("click", async () => {
    if (!window.confirm("Delete ALL batches, uploaded images, thumbnails, and results?")) return;
    await apiJson("/api/data/clear", { method: "POST" });
    state.currentBatchId = null;
    state.currentBatchData = null;
    state.currentImageId = null;
    await refreshBatchesList();
    switchView("upload");
    showToast("All data cleared.");
  });

  // Upload pickers & drag-drop
  const dropZone = document.getElementById("drop-zone");
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    addSelectedFiles(e.dataTransfer.files);
  });

  document.getElementById("file-picker").addEventListener("change", (e) => addSelectedFiles(e.target.files));
  document.getElementById("folder-picker").addEventListener("change", (e) => addSelectedFiles(e.target.files));
  document.getElementById("btn-clear-selection").addEventListener("click", () => {
    state.selectedFiles = [];
    document.getElementById("file-picker").value = "";
    document.getElementById("folder-picker").value = "";
    renderSelectedSummary();
  });
  document.getElementById("btn-start-batch").addEventListener("click", startBatchUpload);
  document.getElementById("btn-refresh-batches").addEventListener("click", refreshBatchesList);

  // Batch filters & search
  for (const btn of document.querySelectorAll(".filter-btn")) {
    btn.addEventListener("click", async () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.filter = btn.dataset.filter;
      await fetchCurrentBatch();
    });
  }
  document.getElementById("batch-search").addEventListener("input", async (e) => {
    state.search = e.target.value;
    await fetchCurrentBatch();
  });

  // Global crop sliders
  document.getElementById("global-crop-auto").addEventListener("change", updateGlobalCropShades);
  document.getElementById("global-crop-top").addEventListener("input", () => {
    document.getElementById("global-crop-auto").checked = false;
    updateGlobalCropShades();
  });
  document.getElementById("global-crop-bottom").addEventListener("input", () => {
    document.getElementById("global-crop-auto").checked = false;
    updateGlobalCropShades();
  });
  document.getElementById("btn-apply-batch-crop").addEventListener("click", async () => {
    if (!state.currentBatchId) return;
    const autoOn = document.getElementById("global-crop-auto").checked;
    const body = {
      crop_top_pct: autoOn ? null : Number(document.getElementById("global-crop-top").value),
      crop_bottom_pct: autoOn ? null : Number(document.getElementById("global-crop-bottom").value),
    };
    await apiJson(`/api/batches/${state.currentBatchId}/settings`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    await apiJson(`/api/batches/${state.currentBatchId}/rerun`, { method: "POST" });
    showToast("Applied crop settings and re-queued batch.");
    await fetchCurrentBatch();
    startBatchPolling();
  });

  document.getElementById("btn-rerun-batch").addEventListener("click", async () => {
    if (!state.currentBatchId) return;
    await apiJson(`/api/batches/${state.currentBatchId}/rerun`, { method: "POST" });
    showToast("Re-running batch...");
    await fetchCurrentBatch();
    startBatchPolling();
  });

  document.getElementById("btn-delete-batch").addEventListener("click", async () => {
    if (!state.currentBatchId) return;
    if (!window.confirm("Delete current batch and all its images?")) return;
    await apiJson(`/api/batches/${state.currentBatchId}`, { method: "DELETE" });
    state.currentBatchId = null;
    state.currentBatchData = null;
    await refreshBatchesList();
    switchView("upload");
    showToast("Batch deleted.");
  });

  // Review screen actions & viewer zoom/pan/rotate
  document.getElementById("btn-rev-prev").addEventListener("click", () => stepReview(-1));
  document.getElementById("btn-rev-next").addEventListener("click", () => stepReview(1));
  document.getElementById("chk-needs-review-only").addEventListener("change", (e) => {
    state.needsReviewOnly = e.target.checked;
  });

  document.getElementById("btn-rev-copy").addEventListener("click", async () => {
    await navigator.clipboard.writeText(document.getElementById("rev-textarea").value);
    showToast("Copied text.");
  });

  document.getElementById("btn-rev-save").addEventListener("click", async () => {
    if (!state.currentImageId) return;
    const newText = document.getElementById("rev-textarea").value;
    const res = await apiJson(`/api/images/${state.currentImageId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ edited_text: newText, needs_review: false }),
    });
    state.currentImageDetail = res.image;
    renderReviewDetail(res.image);
    await fetchCurrentBatch();
    showToast("Edit saved.");
  });

  document.getElementById("btn-rev-delete").addEventListener("click", async () => {
    if (!state.currentImageId) return;
    if (!window.confirm("Delete this image?")) return;
    await apiJson(`/api/images/${state.currentImageId}`, { method: "DELETE" });
    state.currentImageId = null;
    await fetchCurrentBatch();
    switchView("batch");
    showToast("Image deleted.");
  });

  document.getElementById("btn-rev-rerun").addEventListener("click", async () => {
    if (!state.currentImageId) return;
    const topRaw = document.getElementById("rev-opt-top").value.trim();
    const botRaw = document.getElementById("rev-opt-bottom").value.trim();
    const overrides = {
      chrome_mode: document.getElementById("rev-opt-mode").value,
      preset: document.getElementById("rev-opt-preset").value,
      crop_top_pct: topRaw === "" ? null : Number(topRaw),
      crop_bottom_pct: botRaw === "" ? null : Number(botRaw),
      merge_wrapped_lines: document.getElementById("rev-opt-merge").checked,
      hide_noise: document.getElementById("rev-opt-noise").checked,
      reset_edit: true,
    };
    await apiJson(`/api/images/${state.currentImageId}/rerun`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(overrides),
    });
    showToast("Re-running OCR on this image...");
    // Poll briefly until finished
    const targetId = state.currentImageId;
    for (let i = 0; i < 45; i++) {
      await new Promise((r) => setTimeout(r, 1000));
      const d = await apiJson(`/api/images/${targetId}`);
      if (!["queued", "processing"].includes(d.image.status)) {
        if (state.currentImageId === targetId) {
          state.currentImageDetail = d.image;
          renderReviewDetail(d.image);
        }
        await fetchCurrentBatch();
        showToast("Re-run complete.");
        break;
      }
    }
  });

  document.getElementById("btn-zoom-in").addEventListener("click", () => {
    state.viewer.scale = Math.min(4, state.viewer.scale + 0.25);
    applyViewerTransform();
  });
  document.getElementById("btn-zoom-out").addEventListener("click", () => {
    state.viewer.scale = Math.max(0.5, state.viewer.scale - 0.25);
    applyViewerTransform();
  });
  document.getElementById("btn-zoom-reset").addEventListener("click", resetViewerTransform);
  document.getElementById("btn-rotate-left").addEventListener("click", () => {
    state.viewer.rotate = (state.viewer.rotate - 90) % 360;
    applyViewerTransform();
  });
  document.getElementById("btn-rotate-right").addEventListener("click", () => {
    state.viewer.rotate = (state.viewer.rotate + 90) % 360;
    applyViewerTransform();
  });

  const canvas = document.getElementById("viewer-canvas");
  canvas.addEventListener("mousedown", (e) => {
    state.viewer.dragging = true;
    state.viewer.startX = e.clientX - state.viewer.panX;
    state.viewer.startY = e.clientY - state.viewer.panY;
  });
  window.addEventListener("mousemove", (e) => {
    if (!state.viewer.dragging) return;
    state.viewer.panX = e.clientX - state.viewer.startX;
    state.viewer.panY = e.clientY - state.viewer.startY;
    applyViewerTransform();
  });
  window.addEventListener("mouseup", () => {
    state.viewer.dragging = false;
  });

  // Keyboard shortcuts for Prev/Next in Review screen (Alt+ArrowLeft / Alt+ArrowRight)
  window.addEventListener("keydown", (e) => {
    if (document.getElementById("view-review").classList.contains("hidden")) return;
    if (e.altKey && e.key === "ArrowLeft") {
      e.preventDefault();
      stepReview(-1);
    } else if (e.altKey && e.key === "ArrowRight") {
      e.preventDefault();
      stepReview(1);
    }
  });

  // Persist Settings changes
  for (const id of [
    "set-chrome-mode",
    "set-preset",
    "set-conf-threshold",
    "set-worker-count",
    "set-crop-top",
    "set-crop-bottom",
    "set-tesseract",
    "set-easyocr",
    "set-merge",
    "set-hide-noise",
  ]) {
    document.getElementById(id).addEventListener("change", saveSettingsLocal);
  }
}

async function init() {
  loadSettingsLocal();
  wireEvents();
  updateGlobalCropShades();
  await checkHealth();
  await refreshBatchesList();
}

init();
