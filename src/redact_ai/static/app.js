(() => {
  "use strict";

  const state = {
    docId: null,
    filename: "",
    pageCount: 0,
    pages: [],
    currentPage: 0,
    zoomPct: 100,
    boxes: [],
    filterText: "",
    drawing: null,
  };

  const els = {
    aiPill: document.getElementById("ai-status-pill"),
    aiText: document.getElementById("ai-status-text"),
    btnHelp: document.getElementById("btn-help"),
    helpDialog: document.getElementById("help-dialog"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("pdf-file-input"),
    docLabel: document.getElementById("doc-label"),
    docMeta: document.getElementById("doc-meta"),
    detectForm: document.getElementById("detect-form"),
    exactTerms: document.getElementById("exact-terms"),
    regexPatterns: document.getElementById("regex-patterns"),
    optCaseSensitive: document.getElementById("opt-case-sensitive"),
    optEnableOcr: document.getElementById("opt-enable-ocr"),
    presetsList: document.getElementById("presets-list"),
    aiInstruction: document.getElementById("ai-instruction"),
    btnDetect: document.getElementById("btn-detect"),
    btnPrevPage: document.getElementById("btn-prev-page"),
    btnNextPage: document.getElementById("btn-next-page"),
    pageIndicator: document.getElementById("page-indicator"),
    zoomRange: document.getElementById("zoom-range"),
    zoomVal: document.getElementById("zoom-val"),
    statusBanner: document.getElementById("status-banner"),
    emptyState: document.getElementById("empty-state"),
    pageStage: document.getElementById("page-stage"),
    pageImg: document.getElementById("page-img"),
    overlaySvg: document.getElementById("overlay-svg"),
    activeCount: document.getElementById("active-count"),
    btnAllOn: document.getElementById("btn-all-on"),
    btnAllOff: document.getElementById("btn-all-off"),
    btnClearBoxes: document.getElementById("btn-clear-boxes"),
    boxFilter: document.getElementById("box-filter"),
    boxesList: document.getElementById("boxes-list"),
    optScrubMeta: document.getElementById("opt-scrub-meta"),
    btnApplyDownload: document.getElementById("btn-apply-download"),
    btnPurgeRam: document.getElementById("btn-purge-ram"),
  };

  function showBanner(msg, kind = "info") {
    if (!msg) {
      els.statusBanner.hidden = true;
      els.statusBanner.textContent = "";
      return;
    }
    els.statusBanner.hidden = false;
    els.statusBanner.dataset.kind = kind;
    els.statusBanner.textContent = msg;
  }

  async function initConfig() {
    try {
      const resp = await fetch("/api/config");
      const data = await resp.json();

      els.presetsList.replaceChildren();
      for (const preset of data.presets || []) {
        const id = `preset-${preset.id}`;
        const label = document.createElement("label");
        label.className = "check-row";
        label.setAttribute("for", id);

        const input = document.createElement("input");
        input.type = "checkbox";
        input.id = id;
        input.value = preset.id;
        input.name = "preset";
        input.className = "visually-hidden";
        if (preset.id === "ssn_nas") {
          input.checked = true;
        }

        const span = document.createElement("span");
        span.textContent = preset.label;

        label.append(input, span);
        els.presetsList.appendChild(label);
      }

      if (data.ai && data.ai.reachable) {
        els.aiPill.dataset.online = "true";
        els.aiText.textContent = `Homelab AI Online (${data.ai.host})`;
      } else {
        els.aiPill.dataset.online = "false";
        els.aiText.textContent = `Local Mode (AI offline @ ${data.ai ? data.ai.host : "LAN"})`;
      }
    } catch (err) {
      els.aiPill.dataset.online = "false";
      els.aiText.textContent = "Config error";
    }
  }

  async function uploadPdfFile(file) {
    if (!file) return;
    showBanner(`Loading ${file.name} into local RAM…`);

    try {
      // Raw body (not multipart) so the server never spools the PDF to disk.
      const resp = await fetch("/api/upload", {
        method: "POST",
        body: file,
        headers: {
          "Content-Type": "application/pdf",
          "X-Filename": encodeURIComponent(file.name),
        },
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || "Upload failed");
      }
      const data = await resp.json();
      state.docId = data.doc_id;
      state.filename = data.filename;
      state.pageCount = data.page_count;
      state.pages = data.pages || [];
      state.currentPage = 0;
      state.boxes = [];

      els.docLabel.textContent = data.filename;
      const scannedCount = state.pages.filter((p) => !p.has_native_text).length;
      els.docMeta.textContent = `${data.page_count} page(s)${scannedCount ? ` · ${scannedCount} scanned/image page(s)` : " · digital text"}`;

      els.btnDetect.disabled = false;
      els.btnPurgeRam.disabled = false;
      els.emptyState.hidden = true;
      els.pageStage.hidden = false;

      renderPageView();
      renderBoxesList();
      showBanner(`Loaded ${data.filename}. Select rules or drag on the page to add redactions.`);
    } catch (err) {
      showBanner(err.message, "error");
    }
  }

  function applyZoomWidth() {
    const pageMeta = state.pages[state.currentPage];
    if (!pageMeta) return;
    // Base display width: 1.25 px per PDF point at 100% zoom
    const pxWidth = Math.round(pageMeta.width * 1.25 * (state.zoomPct / 100));
    els.pageStage.style.width = `${pxWidth}px`;
  }

  function renderPageView() {
    if (!state.docId || state.pageCount === 0) return;
    const p = state.currentPage;
    const meta = state.pages[p];

    els.pageIndicator.textContent = `Page ${p + 1} / ${state.pageCount}`;
    els.btnPrevPage.disabled = p <= 0;
    els.btnNextPage.disabled = p >= state.pageCount - 1;

    els.pageImg.width = Math.round(meta.width * 2);
    els.pageImg.height = Math.round(meta.height * 2);
    els.pageImg.src = `/api/doc/${state.docId}/page/${p}/image?dpi=150`;

    els.overlaySvg.setAttribute("viewBox", `0 0 ${meta.width} ${meta.height}`);
    applyZoomWidth();
    renderSvgOverlay();
  }

  function renderSvgOverlay() {
    els.overlaySvg.replaceChildren();
    const pageBoxes = state.boxes.filter((b) => b.page === state.currentPage);

    for (const box of pageBoxes) {
      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      rect.setAttribute("x", String(Math.min(box.x0, box.x1)));
      rect.setAttribute("y", String(Math.min(box.y0, box.y1)));
      rect.setAttribute("width", String(Math.max(1, Math.abs(box.x1 - box.x0))));
      rect.setAttribute("height", String(Math.max(1, Math.abs(box.y1 - box.y0))));
      rect.setAttribute("rx", "1.5");
      rect.setAttribute("class", "redact-rect");
      rect.dataset.enabled = box.enabled ? "true" : "false";
      rect.dataset.boxId = box.id;

      rect.addEventListener("click", (ev) => {
        ev.stopPropagation();
        box.enabled = !box.enabled;
        renderSvgOverlay();
        renderBoxesList();
      });

      els.overlaySvg.appendChild(rect);
    }

    if (state.drawing) {
      const d = state.drawing;
      const draft = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      draft.setAttribute("x", String(Math.min(d.x0, d.x1)));
      draft.setAttribute("y", String(Math.min(d.y0, d.y1)));
      draft.setAttribute("width", String(Math.abs(d.x1 - d.x0)));
      draft.setAttribute("height", String(Math.abs(d.y1 - d.y0)));
      draft.setAttribute("class", "draft-rect");
      els.overlaySvg.appendChild(draft);
    }
  }

  function updateExportState() {
    const active = state.boxes.filter((b) => b.enabled).length;
    els.activeCount.textContent = String(active);
    els.btnApplyDownload.disabled = !state.docId || active === 0;
  }

  function renderBoxesList() {
    els.boxesList.replaceChildren();
    updateExportState();

    const q = state.filterText.trim().toLowerCase();
    const filtered = state.boxes.filter((b) => {
      if (!q) return true;
      return (
        (b.text || "").toLowerCase().includes(q) ||
        (b.category || "").toLowerCase().includes(q) ||
        `p.${b.page + 1}`.includes(q) ||
        `page ${b.page + 1}`.includes(q)
      );
    });

    for (const box of filtered) {
      const li = document.createElement("li");
      li.className = "box-item";
      li.dataset.enabled = box.enabled ? "true" : "false";

      const main = document.createElement("div");
      main.className = "box-item-main";
      main.addEventListener("click", () => {
        if (state.currentPage !== box.page) {
          state.currentPage = box.page;
          renderPageView();
        }
      });

      const title = document.createElement("div");
      title.className = "box-item-text";
      title.textContent = box.text || "[Manual Area]";

      const meta = document.createElement("div");
      meta.className = "box-item-meta";
      meta.textContent = `Page ${box.page + 1} · ${box.category}`;

      main.append(title, meta);

      const actions = document.createElement("div");
      actions.className = "box-item-actions";

      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = "btn btn-xs";
      toggleBtn.textContent = box.enabled ? "On" : "Off";
      toggleBtn.setAttribute("aria-label", `Toggle redaction ${box.text || "manual box"}`);
      toggleBtn.addEventListener("click", () => {
        box.enabled = !box.enabled;
        renderSvgOverlay();
        renderBoxesList();
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-xs btn-ghost";
      delBtn.textContent = "✕";
      delBtn.setAttribute("aria-label", `Remove redaction ${box.text || "manual box"}`);
      delBtn.addEventListener("click", () => {
        state.boxes = state.boxes.filter((item) => item.id !== box.id);
        renderSvgOverlay();
        renderBoxesList();
      });

      actions.append(toggleBtn, delBtn);
      li.append(main, actions);
      els.boxesList.appendChild(li);
    }
  }

  function clientToPdfCoords(ev) {
    const meta = state.pages[state.currentPage];
    if (!meta) return { x: 0, y: 0 };
    const bounds = els.overlaySvg.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (ev.clientX - bounds.left) / Math.max(bounds.width, 1)));
    const ry = Math.max(0, Math.min(1, (ev.clientY - bounds.top) / Math.max(bounds.height, 1)));
    return {
      x: Math.round(rx * meta.width * 100) / 100,
      y: Math.round(ry * meta.height * 100) / 100,
    };
  }

  // Manual box drawing on SVG overlay
  els.overlaySvg.addEventListener("pointerdown", (ev) => {
    if (!state.docId || ev.button !== 0) return;
    if (ev.target && ev.target.classList && ev.target.classList.contains("redact-rect")) {
      return;
    }
    const pt = clientToPdfCoords(ev);
    state.drawing = { x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y };
    els.overlaySvg.setPointerCapture(ev.pointerId);
  });

  els.overlaySvg.addEventListener("pointermove", (ev) => {
    if (!state.drawing) return;
    const pt = clientToPdfCoords(ev);
    state.drawing.x1 = pt.x;
    state.drawing.y1 = pt.y;
    renderSvgOverlay();
  });

  els.overlaySvg.addEventListener("pointerup", (ev) => {
    if (!state.drawing) return;
    const d = state.drawing;
    state.drawing = null;
    try {
      els.overlaySvg.releasePointerCapture(ev.pointerId);
    } catch (_) {}

    const w = Math.abs(d.x1 - d.x0);
    const h = Math.abs(d.y1 - d.y0);
    if (w >= 4 && h >= 4) {
      state.boxes.push({
        id: `m-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
        page: state.currentPage,
        x0: Math.min(d.x0, d.x1),
        y0: Math.min(d.y0, d.y1),
        x1: Math.max(d.x0, d.x1),
        y1: Math.max(d.y0, d.y1),
        text: "[Manual Box]",
        category: "Manual",
        source: "manual",
        enabled: true,
      });
      renderBoxesList();
    }
    renderSvgOverlay();
  });

  // Detection form submit
  els.detectForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    if (!state.docId) return;

    const exactTerms = els.exactTerms.value
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
    const regexPatterns = els.regexPatterns.value
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
    const presetIds = Array.from(
      els.presetsList.querySelectorAll('input[name="preset"]:checked')
    ).map((el) => el.value);
    const aiInstruction = els.aiInstruction.value.trim() || null;

    if (!exactTerms.length && !regexPatterns.length && !presetIds.length && !aiInstruction) {
      showBanner("Select at least one preset, exact text, regex, or AI rule.", "error");
      return;
    }

    els.btnDetect.disabled = true;
    showBanner(
      aiInstruction
        ? "Scanning PDF (PyMuPDF + RapidOCR + stateless Homelab Qwen3.6-35B)…"
        : "Scanning PDF locally…"
    );

    try {
      const resp = await fetch(`/api/doc/${state.docId}/detect`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          exact_terms: exactTerms,
          regex_patterns: regexPatterns,
          preset_ids: presetIds,
          ai_instruction: aiInstruction,
          case_sensitive: els.optCaseSensitive.checked,
          enable_ocr: els.optEnableOcr.checked,
        }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || "Detection failed");
      }
      const data = await resp.json();
      // Hand-drawn boxes live only in the browser: keep them across detection runs.
      const manualBoxes = state.boxes.filter((b) => b.source === "manual");
      state.boxes = manualBoxes.concat(data.boxes || []);
      state.pages = data.pages || state.pages;

      renderSvgOverlay();
      renderBoxesList();

      if (data.warnings && data.warnings.length) {
        showBanner(
          `Found ${state.boxes.length} box(es) in ${data.elapsed_ms} ms. Warning: ${data.warnings.join(" | ")}`,
          "error"
        );
      } else {
        showBanner(`Detected ${state.boxes.length} redaction box(es) in ${data.elapsed_ms} ms.`);
      }
    } catch (err) {
      showBanner(err.message, "error");
    } finally {
      els.btnDetect.disabled = false;
    }
  });

  // Apply & Download
  els.btnApplyDownload.addEventListener("click", async () => {
    if (!state.docId) return;
    els.btnApplyDownload.disabled = true;
    showBanner("Burning permanent redactions, scrubbing metadata, and verifying text stream…");

    try {
      const resp = await fetch(`/api/doc/${state.docId}/redact`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          boxes: state.boxes,
          scrub_metadata: els.optScrubMeta.checked,
          fill_color: "#000000",
        }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        const leaks = Array.isArray(err.leaks) && err.leaks.length ? ` ${err.leaks.join(" | ")}` : "";
        throw new Error((err.detail || "Redaction failed") + leaks);
      }

      const appliedCount = resp.headers.get("X-Redactions-Applied") || "0";
      const unverifiedPages = resp.headers.get("X-Unverified-Pages") || "";
      const blob = await resp.blob();

      const stem = state.filename.replace(/\.pdf$/i, "");
      const outName = `${stem}.redacted.pdf`;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = outName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);

      showBanner(
        `Downloaded ${outName} (${appliedCount} region(s) permanently purged · Text stream verified CLEAN${
          unverifiedPages ? ` · check scanned/manual boxes visually on page(s) ${unverifiedPages}` : ""
        }).`
      );
    } catch (err) {
      showBanner(err.message, "error");
    } finally {
      updateExportState();
    }
  });

  // Purge RAM
  els.btnPurgeRam.addEventListener("click", async () => {
    if (!state.docId) return;
    const id = state.docId;
    await fetch(`/api/doc/${id}`, { method: "DELETE" }).catch(() => {});
    state.docId = null;
    state.filename = "";
    state.pageCount = 0;
    state.pages = [];
    state.boxes = [];
    els.pageStage.hidden = true;
    els.emptyState.hidden = false;
    els.btnDetect.disabled = true;
    els.btnPurgeRam.disabled = true;
    els.btnPrevPage.disabled = true;
    els.btnNextPage.disabled = true;
    els.pageIndicator.textContent = "No PDF loaded";
    els.docLabel.textContent = "Drop PDF here or click to open";
    els.docMeta.textContent = "Digital or scanned tax slips (stays in local RAM)";
    renderBoxesList();
    showBanner("Purged PDF bytes from server RAM.");
  });

  // Controls wiring
  els.fileInput.addEventListener("change", () => {
    if (els.fileInput.files && els.fileInput.files[0]) {
      uploadPdfFile(els.fileInput.files[0]);
      els.fileInput.value = "";
    }
  });

  els.dropzone.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    els.dropzone.classList.add("drag-over");
  });
  els.dropzone.addEventListener("dragleave", () => {
    els.dropzone.classList.remove("drag-over");
  });
  els.dropzone.addEventListener("drop", (ev) => {
    ev.preventDefault();
    els.dropzone.classList.remove("drag-over");
    const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (file) uploadPdfFile(file);
  });

  els.btnPrevPage.addEventListener("click", () => {
    if (state.currentPage > 0) {
      state.currentPage -= 1;
      renderPageView();
    }
  });
  els.btnNextPage.addEventListener("click", () => {
    if (state.currentPage < state.pageCount - 1) {
      state.currentPage += 1;
      renderPageView();
    }
  });

  els.zoomRange.addEventListener("input", () => {
    state.zoomPct = Number(els.zoomRange.value) || 100;
    els.zoomVal.textContent = `${state.zoomPct}%`;
    if (!CSS.supports("accent-color", "auto")) {
      const pct = ((state.zoomPct - 60) / (180 - 60)) * 100;
      els.zoomRange.style.setProperty("--progress", `${pct}%`);
    }
    applyZoomWidth();
  });

  els.btnAllOn.addEventListener("click", () => {
    state.boxes.forEach((b) => (b.enabled = true));
    renderSvgOverlay();
    renderBoxesList();
  });
  els.btnAllOff.addEventListener("click", () => {
    state.boxes.forEach((b) => (b.enabled = false));
    renderSvgOverlay();
    renderBoxesList();
  });
  els.btnClearBoxes.addEventListener("click", () => {
    state.boxes = [];
    renderSvgOverlay();
    renderBoxesList();
  });

  els.boxFilter.addEventListener("input", () => {
    state.filterText = els.boxFilter.value || "";
    renderBoxesList();
  });

  els.btnHelp.addEventListener("click", () => {
    els.helpDialog.showModal();
  });

  initConfig();
})();
