/* Interfaz mínima de la estación PC10.
 * Login HTTP Basic, subida de imagen, llamada a /predict y dibujo de cajas.
 * Sin build step: un solo archivo servido por FastAPI.
 */
(() => {
  "use strict";

  const MAX_BYTES = 10 * 1024 * 1024;
  const HISTORY_LIMIT = 15;
  const state = {
    credentials: null,
    file: null,
    previewUrl: null,
    result: null,
    reviewThreshold: 0.2,
    entry: null, // pieza actual en el historial
    history: [],
  };

  const $ = (id) => document.getElementById(id);

  const el = {
    healthBadge: $("healthBadge"),
    logoutBtn: $("logoutBtn"),
    loginPanel: $("loginPanel"),
    loginForm: $("loginForm"),
    user: $("user"),
    pass: $("pass"),
    loginError: $("loginError"),
    workspace: $("workspace"),
    dropzone: $("dropzone"),
    fileInput: $("fileInput"),
    browseBtn: $("browseBtn"),
    imageWrap: $("imageWrap"),
    preview: $("preview"),
    overlay: $("overlay"),
    analyzeBtn: $("analyzeBtn"),
    resetBtn: $("resetBtn"),
    status: $("status"),
    modelPill: $("modelPill"),
    modePill: $("modePill"),
    resultEmpty: $("resultEmpty"),
    resultCard: $("resultCard"),
    verdict: $("verdict"),
    confidence: $("confidence"),
    detectionsCount: $("detectionsCount"),
    inferenceMs: $("inferenceMs"),
    imageSize: $("imageSize"),
    warning: $("warning"),
    jsonOutput: $("jsonOutput"),
    downloadBtn: $("downloadBtn"),
    modelInfo: $("modelInfo"),
    reviewBox: $("reviewBox"),
    reviewScore: $("reviewScore"),
    qaBox: $("qaBox"),
    qaConfirmBtn: $("qaConfirmBtn"),
    qaCorrectBtn: $("qaCorrectBtn"),
    qaStatus: $("qaStatus"),
    refreshStatsBtn: $("refreshStatsBtn"),
    stTotal: $("stTotal"),
    stDefecto: $("stDefecto"),
    stRate: $("stRate"),
    stReview: $("stReview"),
    stConfirm: $("stConfirm"),
    stCorrect: $("stCorrect"),
    historyEmpty: $("historyEmpty"),
    historyWrap: $("historyWrap"),
    historyBody: $("historyBody"),
  };

  const other = (verdict) => (verdict === "DEFECTO" ? "OK" : "DEFECTO");

  // Score máximo de la foto: con DEFECTO es la confianza; con OK es 1 - confianza.
  const maxScore = (result) =>
    result.verdict === "DEFECTO" ? result.confidence : 1 - result.confidence;

  const needsReview = (result) =>
    result.verdict === "OK" && maxScore(result) >= state.reviewThreshold;

  async function sha256Hex(file) {
    // crypto.subtle solo existe en contextos seguros (https o localhost).
    if (!window.crypto || !window.crypto.subtle) return null;
    const digest = await window.crypto.subtle.digest("SHA-256", await file.arrayBuffer());
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
  }

  const authHeader = () =>
    "Basic " + btoa(`${state.credentials.user}:${state.credentials.pass}`);

  const setBadge = (text, kind) => {
    el.healthBadge.textContent = text;
    el.healthBadge.className = `badge badge-${kind}`;
  };

  const setStatus = (text, kind) => {
    el.status.textContent = text || "";
    el.status.className = `status${kind ? ` ${kind}` : ""}`;
  };

  const formatPct = (value) =>
    typeof value === "number" ? `${(value * 100).toFixed(1)} %` : "—";

  const formatMs = (value) =>
    typeof value === "number" ? `${value.toFixed(0)} ms` : "—";

  async function checkHealth() {
    try {
      const response = await fetch("/health", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      setBadge("API: en línea", "ok");
      return true;
    } catch (error) {
      setBadge("API: sin conexión", "error");
      return false;
    }
  }

  async function loadInfo() {
    try {
      const response = await fetch("/info", {
        headers: { Authorization: authHeader() },
        cache: "no-store",
      });
      if (response.status === 401) {
        logout("Credenciales rechazadas por el servidor.");
        return;
      }
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const info = await response.json();
      renderInfo(info);
    } catch (error) {
      el.modelInfo.innerHTML = "";
      addInfo("Estado", `no disponible (${error.message})`);
    }
  }

  function addInfo(label, value) {
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = value == null || value === "" ? "—" : String(value);
    el.modelInfo.append(dt, dd);
  }

  function renderInfo(info) {
    el.modelInfo.innerHTML = "";
    addInfo("Equipo", info.team);
    addInfo("Estación", info.station);
    addInfo("Versión API", info.version);
    addInfo("Modelo", `${info.model} (${info.base_model})`);
    addInfo("Modo", info.mode);
    addInfo("Umbral", info.conf_threshold);
    if (typeof info.review_threshold === "number") {
      state.reviewThreshold = info.review_threshold;
      addInfo("Revisión manual", `score ${info.review_threshold}–${info.conf_threshold}`);
    }
    addInfo("Datos", info.data_version);
    addInfo("Entrenado", info.trained_on || "—");
    el.modelPill.textContent = `modelo ${info.model}`;
    el.modePill.textContent = `modo ${info.mode}`;
  }

  function logout(message) {
    state.credentials = null;
    state.file = null;
    state.result = null;
    el.workspace.classList.add("hidden");
    el.loginPanel.classList.remove("hidden");
    el.logoutBtn.classList.add("hidden");
    el.loginError.textContent = message || "";
    el.pass.value = "";
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
  }

  async function login(user, pass) {
    if (!user || !pass) {
      el.loginError.textContent = "Ingresa usuario y contraseña.";
      return;
    }
    state.credentials = { user, pass };
    try {
      const response = await fetch("/info", {
        headers: { Authorization: authHeader() },
        cache: "no-store",
      });
      if (response.status === 401) {
        state.credentials = null;
        el.loginError.textContent = "Usuario o contraseña incorrectos.";
        return;
      }
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const info = await response.json();
      renderInfo(info);
      el.loginError.textContent = "";
      el.loginPanel.classList.add("hidden");
      el.workspace.classList.remove("hidden");
      el.logoutBtn.classList.remove("hidden");
      setStatus("Listo. Sube una foto del machete completo.");
      loadStats();
    } catch (error) {
      state.credentials = null;
      el.loginError.textContent = `No se pudo conectar: ${error.message}`;
    }
  }

  function pickFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setStatus("El archivo debe ser una imagen JPG o PNG.", "error");
      return;
    }
    if (file.size > MAX_BYTES) {
      setStatus("La imagen supera el límite de 10 MB.", "error");
      return;
    }
    state.file = file;
    state.result = null;
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = URL.createObjectURL(file);
    el.preview.src = state.previewUrl;
    el.imageWrap.classList.remove("hidden");
    el.analyzeBtn.disabled = false;
    el.resetBtn.disabled = false;
    el.resultCard.classList.add("hidden");
    el.resultEmpty.classList.remove("hidden");
    el.resultEmpty.textContent = "Imagen cargada. Pulsa «Analizar imagen».";
    clearOverlay();
    setStatus(`Archivo listo: ${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`);
  }

  async function loadSample(name) {
    try {
      setStatus(`Cargando ejemplo ${name}…`);
      const response = await fetch(`/samples/${encodeURIComponent(name)}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const blob = await response.blob();
      pickFile(new File([blob], name, { type: blob.type || "image/jpeg" }));
    } catch (error) {
      setStatus(`No se pudo cargar el ejemplo: ${error.message}`, "error");
    }
  }

  function clearOverlay() {
    const ctx = el.overlay.getContext("2d");
    ctx.clearRect(0, 0, el.overlay.width, el.overlay.height);
    el.overlay.width = 0;
    el.overlay.height = 0;
  }

  function drawDetections(result) {
    el.overlay.width = el.preview.clientWidth;
    el.overlay.height = el.preview.clientHeight;
    const ctx = el.overlay.getContext("2d");
    ctx.clearRect(0, 0, el.overlay.width, el.overlay.height);

    const detections = result.detections || [];
    if (!detections.length) return;

    const [srcW, srcH] = result.image_size;
    const sx = el.overlay.width / srcW;
    const sy = el.overlay.height / srcH;

    for (const detection of detections) {
      const [x, y, w, h] = detection.bbox;
      const px = x * sx;
      const py = y * sy;
      const pw = w * sx;
      const ph = h * sy;
      ctx.lineWidth = Math.max(2, el.overlay.width / 320);
      ctx.strokeStyle = "#ff5252";
      ctx.strokeRect(px, py, pw, ph);

      const label = `${(detection.score * 100).toFixed(0)} %`;
      ctx.font = `${Math.max(12, el.overlay.width / 45)}px "Segoe UI", sans-serif`;
      const textW = ctx.measureText(label).width + 10;
      const textH = Math.max(18, el.overlay.width / 32);
      const ty = py - textH < 0 ? py : py - textH;
      ctx.fillStyle = "#ff5252";
      ctx.fillRect(px, ty, textW, textH);
      ctx.fillStyle = "#1a1206";
      ctx.fillText(label, px + 5, ty + textH * 0.72);
    }
  }

  function renderResult(result) {
    state.result = result;
    el.resultEmpty.classList.add("hidden");
    el.resultCard.classList.remove("hidden");

    const isDefect = result.verdict === "DEFECTO";
    const review = needsReview(result);
    el.verdict.textContent = review ? "OK · REVISAR" : result.verdict;
    el.verdict.className = `verdict ${
      isDefect ? "verdict-defecto" : review ? "verdict-review" : "verdict-ok"
    }`;
    el.reviewBox.classList.toggle("hidden", !review);
    el.reviewScore.textContent = maxScore(result).toFixed(2);
    resetQa(result.verdict);
    el.confidence.textContent = formatPct(result.confidence);
    el.detectionsCount.textContent = String((result.detections || []).length);
    el.inferenceMs.textContent = formatMs(result.inference_ms);
    el.imageSize.textContent = `${result.image_size[0]} × ${result.image_size[1]}`;
    el.warning.classList.toggle("hidden", !isDefect);
    el.jsonOutput.textContent = JSON.stringify(result, null, 2);
    drawDetections(result);
  }

  function resetInspection() {
    state.file = null;
    state.result = null;
    el.fileInput.value = "";
    el.preview.removeAttribute("src");
    el.imageWrap.classList.add("hidden");
    el.analyzeBtn.disabled = true;
    el.resetBtn.disabled = true;
    el.resultCard.classList.add("hidden");
    el.resultEmpty.classList.remove("hidden");
    el.resultEmpty.textContent = "Aún no hay una inspección.";
    clearOverlay();
    setStatus("");
    state.entry = null;
  }

  async function analyze() {
    if (!state.file || !state.credentials) return;
    el.analyzeBtn.disabled = true;
    setStatus("Analizando imagen… el modelo tarda ~0.4 s en CPU.");

    const body = new FormData();
    body.append("file", state.file, state.file.name);

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { Authorization: authHeader() },
        body,
      });

      if (response.status === 401) {
        logout("La sesión expiró. Vuelve a conectar.");
        return;
      }
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try {
          const payload = await response.json();
          if (payload && payload.detail) detail = payload.detail;
        } catch (_) {
          /* respuesta sin JSON */
        }
        throw new Error(detail);
      }

      const result = await response.json();
      renderResult(result);
      const review = needsReview(result);
      setStatus(
        result.verdict === "DEFECTO"
          ? "Defecto detectado. Revisa el mango completo antes de decidir."
          : review
            ? "Sin defecto claro, pero en zona gris: inspección manual."
            : "Sin defectos detectados por el modelo.",
        result.verdict === "DEFECTO" ? "error" : review ? "" : "ok"
      );
      addToHistory(result, review);
      loadStats();
    } catch (error) {
      setStatus(`Error al analizar: ${error.message}`, "error");
    } finally {
      el.analyzeBtn.disabled = false;
    }
  }

  // ---- Decisión de QA (humano en el bucle) ----

  function resetQa(verdict) {
    el.qaConfirmBtn.textContent = `✓ Confirmar ${verdict}`;
    el.qaCorrectBtn.textContent = `✗ Corregir: es ${other(verdict)}`;
    el.qaConfirmBtn.disabled = false;
    el.qaCorrectBtn.disabled = false;
    el.qaStatus.textContent = "";
    el.qaStatus.className = "status";
  }

  async function sendQa(confirm) {
    const entry = state.entry;
    if (!entry || entry.qa || !state.credentials) return;
    const decision = confirm ? entry.verdict : other(entry.verdict);
    el.qaConfirmBtn.disabled = true;
    el.qaCorrectBtn.disabled = true;

    try {
      const response = await fetch("/feedback", {
        method: "POST",
        headers: { Authorization: authHeader(), "Content-Type": "application/json" },
        body: JSON.stringify({
          image_sha256: entry.sha,
          model_verdict: entry.verdict,
          qa_decision: decision,
          max_score: Number(entry.score.toFixed(4)),
        }),
      });
      if (response.status === 401) {
        logout("La sesión expiró. Vuelve a conectar.");
        return;
      }
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      entry.qa = decision;
      entry.corrected = !confirm;
      el.qaStatus.textContent = confirm
        ? `Registrado: QA confirma ${decision}.`
        : `Registrado: QA corrige a ${decision}. Esta foto servirá para reentrenar.`;
      el.qaStatus.className = `status ${confirm ? "ok" : "error"}`;
      renderHistory();
      loadStats();
    } catch (error) {
      el.qaStatus.textContent = `No se pudo registrar: ${error.message}`;
      el.qaStatus.className = "status error";
      el.qaConfirmBtn.disabled = false;
      el.qaCorrectBtn.disabled = false;
    }
  }

  // ---- Historial de la sesión y resumen del turno ----

  async function addToHistory(result, review) {
    const file = state.file;
    const entry = {
      time: new Date(),
      name: file ? file.name : "—",
      verdict: result.verdict,
      score: maxScore(result),
      review,
      sha: null,
      qa: null,
      corrected: false,
    };
    state.entry = entry;
    state.history.unshift(entry);
    state.history.length = Math.min(state.history.length, HISTORY_LIMIT);
    renderHistory();
    if (file) entry.sha = await sha256Hex(file);
  }

  function tag(text, kind) {
    const span = document.createElement("span");
    span.className = `tag tag-${kind}`;
    span.textContent = text;
    return span;
  }

  function renderHistory() {
    const has = state.history.length > 0;
    el.historyEmpty.classList.toggle("hidden", has);
    el.historyWrap.classList.toggle("hidden", !has);
    el.historyBody.replaceChildren(
      ...state.history.map((entry) => {
        const row = document.createElement("tr");
        const cells = [
          entry.time.toLocaleTimeString("es-SV", { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
          entry.name,
          entry.review
            ? tag("OK · REVISAR", "review")
            : tag(entry.verdict, entry.verdict === "DEFECTO" ? "defecto" : "ok"),
          entry.score.toFixed(2),
          entry.qa
            ? tag(entry.corrected ? `Corregido → ${entry.qa}` : `Confirmado ${entry.qa}`,
                entry.corrected ? "review" : "ok")
            : tag("Pendiente", "pending"),
        ];
        for (const value of cells) {
          const td = document.createElement("td");
          if (value instanceof Node) td.append(value);
          else td.textContent = value;
          row.append(td);
        }
        return row;
      })
    );
  }

  async function loadStats() {
    if (!state.credentials) return;
    try {
      const response = await fetch("/stats", {
        headers: { Authorization: authHeader() },
        cache: "no-store",
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const s = await response.json();
      el.stTotal.textContent = s.total;
      el.stDefecto.textContent = s.defecto;
      el.stRate.textContent = s.total ? `${((s.defecto / s.total) * 100).toFixed(0)} %` : "—";
      el.stReview.textContent = s.revision_manual ?? "—";
      el.stConfirm.textContent = s.qa_confirmadas ?? "—";
      el.stCorrect.textContent =
        s.qa_falsos_negativos == null ? "—" : s.qa_falsos_negativos + s.qa_falsos_positivos;
    } catch (_) {
      /* el resumen es informativo: si falla, se deja como está */
    }
  }

  function downloadJson() {
    if (!state.result) return;
    const blob = new Blob([JSON.stringify(state.result, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `imacasa_${state.result.verdict.toLowerCase()}_${Date.now()}.json`;
    document.body.append(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  el.loginForm.addEventListener("submit", (event) => {
    event.preventDefault();
    login(el.user.value.trim(), el.pass.value);
  });

  el.logoutBtn.addEventListener("click", () => logout(""));

  el.browseBtn.addEventListener("click", () => el.fileInput.click());
  el.fileInput.addEventListener("change", () => pickFile(el.fileInput.files[0]));

  el.dropzone.addEventListener("dragover", (event) => {
    event.preventDefault();
    el.dropzone.classList.add("drag-over");
  });
  el.dropzone.addEventListener("dragleave", () =>
    el.dropzone.classList.remove("drag-over")
  );
  el.dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    el.dropzone.classList.remove("drag-over");
    pickFile(event.dataTransfer.files[0]);
  });

  for (const button of document.querySelectorAll("[data-sample]")) {
    button.addEventListener("click", () => loadSample(button.dataset.sample));
  }

  el.analyzeBtn.addEventListener("click", analyze);
  el.resetBtn.addEventListener("click", resetInspection);
  el.downloadBtn.addEventListener("click", downloadJson);
  el.qaConfirmBtn.addEventListener("click", () => sendQa(true));
  el.qaCorrectBtn.addEventListener("click", () => sendQa(false));
  el.refreshStatsBtn.addEventListener("click", loadStats);

  window.addEventListener("resize", () => {
    if (state.result) drawDetections(state.result);
  });

  checkHealth();
})();
