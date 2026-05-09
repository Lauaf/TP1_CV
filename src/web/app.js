const state = {
  lastResponse: null,
  logEntries: [],
  busyCount: 0,
};

const healthDot = document.getElementById("health-dot");
const healthText = document.getElementById("health-text");
const detectorText = document.getElementById("detector-text");
const embedderText = document.getElementById("embedder-text");
const storeText = document.getElementById("store-text");
const healthDetail = document.getElementById("health-detail");
const lastTaskPill = document.getElementById("last-task-pill");
const resultCanvas = document.getElementById("result-canvas");
const resultPreview = document.getElementById("result-preview");
const resultVideo = document.getElementById("result-video");
const resultPlaceholder = document.getElementById("result-placeholder");
const responseOutput = document.getElementById("response-output");
const logList = document.getElementById("log-list");
const metricOperation = document.getElementById("metric-operation");
const metricLabel = document.getElementById("metric-label");
const metricValue = document.getElementById("metric-value");
const metricDetail = document.getElementById("metric-detail");
const folderSelection = document.getElementById("folder-selection");

function getLockableElements() {
  return document.querySelectorAll("[data-lockable], input");
}

function setBusy(active, label = "Procesando") {
  state.busyCount += active ? 1 : -1;
  if (state.busyCount < 0) {
    state.busyCount = 0;
  }

  const busy = state.busyCount > 0;
  document.body.classList.toggle("busy-indicator", busy);

  for (const element of getLockableElements()) {
    element.disabled = busy;
  }

  if (busy) {
    lastTaskPill.textContent = label;
  }
}

function setMetrics({
  operation = "-",
  label = "-",
  value = "-",
  detail = "Sin actividad reciente.",
}) {
  metricOperation.textContent = operation;
  metricLabel.textContent = label;
  metricValue.textContent = value;
  metricDetail.textContent = detail;
}

function resetVisuals() {
  resultVideo.pause();
  resultVideo.style.display = "none";
  resultVideo.removeAttribute("src");
  resultVideo.load();
  resultPreview.style.display = "none";
  resultPreview.removeAttribute("src");
  resultCanvas.style.display = "none";
  const context = resultCanvas.getContext("2d");
  context.clearRect(0, 0, resultCanvas.width, resultCanvas.height);
  resultPlaceholder.style.display = "grid";
}

function showCanvas() {
  resultCanvas.style.display = "block";
  resultPreview.style.display = "none";
  resultVideo.style.display = "none";
  resultPlaceholder.style.display = "none";
}

function showVideo(url) {
  resultCanvas.style.display = "none";
  resultPreview.style.display = "none";
  resultVideo.style.display = "block";
  resultVideo.src = url;
  resultVideo.load();
  resultPlaceholder.style.display = "none";
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  let payload = null;

  try {
    payload = await response.json();
  } catch (error) {
    payload = null;
  }

  if (!response.ok) {
    throw new Error(payload?.detail || payload?.reason || `HTTP ${response.status}`);
  }

  return payload;
}

async function fetchBlob(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`No se pudo cargar ${url}.`);
  }
  return response.blob();
}

function updateResponse(payload) {
  state.lastResponse = payload;
  responseOutput.textContent = JSON.stringify(payload, null, 2);
}

function addLog(title, detail) {
  state.logEntries.unshift({
    title,
    detail,
    timestamp: new Date().toLocaleTimeString("es-AR"),
  });
  renderLog();
}

function renderLog() {
  logList.innerHTML = "";
  if (!state.logEntries.length) {
    const empty = document.createElement("div");
    empty.className = "log-empty";
    empty.textContent = "Las acciones ejecutadas aparecen aqui.";
    logList.appendChild(empty);
    return;
  }

  for (const entry of state.logEntries.slice(0, 10)) {
    const item = document.createElement("div");
    item.className = "log-entry";

    const title = document.createElement("strong");
    title.textContent = `${entry.timestamp} | ${entry.title}`;

    const detail = document.createElement("p");
    detail.textContent = entry.detail;

    item.appendChild(title);
    item.appendChild(detail);
    logList.appendChild(item);
  }
}

function filterImageFiles(files) {
  return Array.from(files || []).filter((file) => {
    if (file.type && file.type.startsWith("image/")) {
      return true;
    }
    return /\.(png|jpe?g|bmp|webp)$/i.test(file.name);
  });
}

function sortFiles(files) {
  return [...files].sort((left, right) =>
    (left.webkitRelativePath || left.name).localeCompare(right.webkitRelativePath || right.name),
  );
}

function describeBatchSelection(files) {
  const firstPath = files[0]?.webkitRelativePath || files[0]?.name || "";
  const folderName = firstPath.includes("/") ? firstPath.split("/")[0] : "carpeta seleccionada";
  return `${files.length} imagen(es) listas desde ${folderName}.`;
}

function toOptionalFloat(value) {
  const normalized = String(value || "").trim();
  if (!normalized) {
    return null;
  }
  const parsed = Number.parseFloat(normalized);
  return Number.isFinite(parsed) ? parsed : null;
}

function toOptionalInt(value) {
  const normalized = String(value || "").trim();
  if (!normalized) {
    return null;
  }
  const parsed = Number.parseInt(normalized, 10);
  return Number.isInteger(parsed) ? parsed : null;
}

function normalizePredictControls(form) {
  return {
    similarity_threshold: toOptionalFloat(form.similarity_threshold.value),
    min_face_area_ratio: toOptionalFloat(form.min_face_area_ratio.value),
    max_faces: toOptionalInt(form.max_faces.value),
    primary_face_only: form.primary_face_only.checked,
    prefer_landmarked_faces: form.prefer_landmarked_faces.checked,
    show_unknown: form.show_unknown.checked,
  };
}

async function checkHealth() {
  try {
    const payload = await fetchJson("/health");
    healthDot.classList.add("online");
    healthText.textContent = "Activo";
    detectorText.textContent = payload.detector || "-";
    embedderText.textContent = payload.embedder || "-";
    storeText.textContent = payload.store || "json";
    healthDetail.textContent = `${payload.detector} + ${payload.embedder} listos para usar.`;
  } catch (error) {
    healthDot.classList.remove("online");
    healthText.textContent = "Caido";
    detectorText.textContent = "-";
    embedderText.textContent = "-";
    storeText.textContent = "-";
    healthDetail.textContent = error.message;
  }
}

async function resetStore() {
  const payload = await fetchJson("/demo/reset-store", { method: "POST" });
  updateResponse(payload);
  resetVisuals();
  setMetrics({
    operation: "Reset",
    label: "Base",
    value: "0 registros",
    detail: payload.store_path,
  });
  lastTaskPill.textContent = "base / reset";
  addLog("Base reiniciada", payload.store_path);
}

async function waitForJob(jobId) {
  for (;;) {
    const payload = await fetchJson(`/status/${jobId}`);
    lastTaskPill.textContent = `${jobId.slice(0, 8)} / ${payload.status}`;

    if (payload.status === "done") {
      return payload;
    }

    if (payload.status === "failed") {
      throw new Error(payload.reason || "La tarea fallo.");
    }

    await new Promise((resolve) => setTimeout(resolve, 900));
  }
}

async function uploadFile(file) {
  const formData = new FormData();
  formData.append("file", file, file.webkitRelativePath || file.name);
  const payload = await fetchJson("/upload", {
    method: "POST",
    body: formData,
  });
  return payload.path;
}

async function uploadManyFiles(files, label) {
  const uploadedPaths = [];
  const sortedFiles = sortFiles(filterImageFiles(files));
  for (let index = 0; index < sortedFiles.length; index += 1) {
    const file = sortedFiles[index];
    lastTaskPill.textContent = `Subiendo ${label} ${index + 1}/${sortedFiles.length}`;
    uploadedPaths.push(await uploadFile(file));
  }
  return uploadedPaths;
}

function loadImageFromBlob(blob) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const image = new Image();
    image.onload = () => {
      URL.revokeObjectURL(url);
      resolve(image);
    };
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("No se pudo decodificar la imagen."));
    };
    image.src = url;
  });
}

async function drawPredictionPreview(sourceImageUrl, predictionPayload, { showUnknown = false } = {}) {
  const blob = await fetchBlob(sourceImageUrl);
  const image = await loadImageFromBlob(blob);
  const context = resultCanvas.getContext("2d");
  resultCanvas.width = image.naturalWidth;
  resultCanvas.height = image.naturalHeight;
  context.clearRect(0, 0, resultCanvas.width, resultCanvas.height);
  context.drawImage(image, 0, 0);

  const detections = showUnknown
    ? predictionPayload.detections || []
    : (predictionPayload.detections || []).filter(
        (detection) => detection.label && detection.label !== "unknown",
      );

  if (!detections.length) {
    showCanvas();
    return;
  }

  const minSide = Math.max(1, Math.min(resultCanvas.width, resultCanvas.height));
  const strokeWidth = Math.max(3, Math.round(minSide * 0.005));
  const fontSize = Math.max(16, Math.round(minSide * 0.022));
  context.lineWidth = strokeWidth;
  context.font = `600 ${fontSize}px "Segoe UI", sans-serif`;
  context.textBaseline = "top";

  for (const detection of detections) {
    const [x1, y1, x2, y2] = detection.bbox;
    const known = detection.label && detection.label !== "unknown";
    const boxColor = known ? "#1bd768" : "#ff6b6b";
    const labelText = `${detection.label} (${Number(detection.score || 0).toFixed(2)})`;

    context.strokeStyle = boxColor;
    context.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const textWidth = context.measureText(labelText).width;
    const tagHeight = fontSize + 10;
    const tagWidth = textWidth + 16;
    const tagX = x1;
    const tagY = Math.max(0, y1 - tagHeight - strokeWidth);

    context.fillStyle = boxColor;
    context.fillRect(tagX, tagY, tagWidth, tagHeight);
    context.fillStyle = "#07111e";
    context.fillText(labelText, tagX + 8, tagY + 5);
  }

  showCanvas();
}

async function resolveCompletedJob(statusPayload, renderOptions = {}) {
  if (!statusPayload.artifact_url) {
    updateResponse(statusPayload);
    resetVisuals();
    return { kind: "status", payload: statusPayload };
  }

  if (statusPayload.source_image_url) {
    const predictionPayload = await fetchJson(statusPayload.artifact_url);
    updateResponse(predictionPayload);
    await drawPredictionPreview(statusPayload.source_image_url, predictionPayload, renderOptions);
    return { kind: "predict", payload: predictionPayload };
  }

  const artifactResponse = await fetch(statusPayload.artifact_url);
  if (!artifactResponse.ok) {
    throw new Error("No se pudo cargar el artefacto final.");
  }

  const contentType = artifactResponse.headers.get("content-type") || "";
  if (contentType.includes("application/json") || statusPayload.artifact_url.endsWith(".json")) {
    const payload = await artifactResponse.json();
    updateResponse(payload);
    if (payload.source_type === "video") {
      resetVisuals();
      if (statusPayload.link && statusPayload.link !== "none") {
        showVideo(statusPayload.link);
      }
      return { kind: "video", payload, mediaUrl: statusPayload.link };
    }
    resetVisuals();
    return { kind: "json", payload };
  }

  updateResponse(statusPayload);
  resetVisuals();
  return { kind: "image", payload: statusPayload };
}

async function submitInsert({ identity, file }) {
  const imagePath = await uploadFile(file);
  const payload = await fetchJson("/insert", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      identity,
      image_path: imagePath,
      metadata: { source: "web-ui" },
    }),
  });

  updateResponse(payload);
  addLog("Registro enviado", `${identity} | ${file.name}`);

  const statusPayload = await waitForJob(payload.job_id);
  const resolved = await resolveCompletedJob(statusPayload);

  setMetrics({
    operation: "Registro",
    label: identity,
    value: "1 imagen",
    detail: "Registro individual finalizado.",
  });

  addLog("Registro finalizado", `${identity} registrado desde ${file.name}.`);
  return resolved;
}

async function submitInsertBatch({ identity, files }) {
  const selectedFiles = filterImageFiles(files);
  if (!selectedFiles.length) {
    throw new Error("No hay imagenes validas para registrar.");
  }

  const imagePaths = await uploadManyFiles(selectedFiles, identity);
  const payload = await fetchJson("/insert-batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      identity,
      image_paths: imagePaths,
      metadata: { source: "web-ui-batch" },
    }),
  });

  updateResponse(payload);
  addLog("Lote enviado", `${identity} | ${selectedFiles.length} imagen(es)`);

  const statusPayload = await waitForJob(payload.job_id);
  const resolved = await resolveCompletedJob(statusPayload);
  const batchPayload = resolved.payload || {};

  setMetrics({
    operation: "Registro por lote",
    label: identity,
    value: `${batchPayload.registered_count || 0} rostro(s)`,
    detail:
      batchPayload.failed_count > 0
        ? `${batchPayload.failed_count} imagen(es) fallidas.`
        : `${selectedFiles.length} imagen(es) procesadas sin errores.`,
  });

  addLog(
    "Lote finalizado",
    `${identity}: ${batchPayload.registered_count || 0} registros, ${batchPayload.failed_count || 0} fallidas.`,
  );
  return resolved;
}

function buildPredictPayload(sourcePath, controls, sourceType = "image") {
  const payload = {
    source_path: sourcePath,
    source_type: sourceType,
    primary_face_only: controls.primary_face_only,
    prefer_landmarked_faces: controls.prefer_landmarked_faces,
  };

  if (controls.similarity_threshold !== null) {
    payload.similarity_threshold = controls.similarity_threshold;
  }
  if (controls.min_face_area_ratio !== null) {
    payload.min_face_area_ratio = controls.min_face_area_ratio;
  }
  if (controls.max_faces !== null) {
    payload.max_faces = controls.max_faces;
  }
  return payload;
}

async function submitPredict({ file, controls, sourceType = "image" }) {
  const sourcePath = await uploadFile(file);
  const payload = await fetchJson("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(buildPredictPayload(sourcePath, controls, sourceType)),
  });

  updateResponse(payload);
  addLog(
    sourceType === "video" ? "Video enviado" : "Inferencia enviada",
    `${file.name} | max_faces=${controls.max_faces ?? "auto"}`,
  );

  const statusPayload = await waitForJob(payload.job_id);
  const resolved = await resolveCompletedJob(statusPayload, {
    showUnknown: controls.show_unknown,
  });
  const predictionPayload = resolved.payload || {};

  if (sourceType === "video" || resolved.kind === "video") {
    const people = predictionPayload.detected_people || [];
    setMetrics({
      operation: "Video",
      label: people.length ? people.join(", ") : "sin coincidencias",
      value: `${predictionPayload.frames_processed || 0} frames`,
      detail:
        `${predictionPayload.frames_with_faces || 0} frames con rostros, ` +
        `${people.length} identidad(es) conocidas.`,
    });
    addLog(
      "Video finalizado",
      people.length
        ? `Identidades detectadas: ${people.join(", ")}.`
        : "No se detectaron identidades conocidas.",
    );
    return resolved;
  }

  const detections = predictionPayload.detections || [];
  const knownDetections = detections.filter((item) => item.label && item.label !== "unknown");
  const topKnown = [...knownDetections].sort((left, right) => right.score - left.score)[0];

  setMetrics({
    operation: "Prediccion",
    label: topKnown?.label || "unknown",
    value: topKnown ? Number(topKnown.score || 0).toFixed(4) : `${detections.length} cara(s)`,
    detail:
      `${detections.length} cara(s) evaluadas, ${knownDetections.length} reconocidas.` +
      ` umbral=${controls.similarity_threshold ?? "base"}, area_min=${controls.min_face_area_ratio ?? "base"}`,
  });

  addLog(
    "Prediccion finalizada",
    topKnown
      ? `${topKnown.label} con score ${Number(topKnown.score || 0).toFixed(4)}`
      : "Sin coincidencias conocidas.",
  );
  return resolved;
}

async function runLocked(label, callback) {
  try {
    setBusy(true, label);
    await callback();
  } catch (error) {
    updateResponse({ error: error.message });
    addLog("Error", error.message);
  } finally {
    setBusy(false);
  }
}

function bindForms() {
  const registerForm = document.getElementById("register-form");
  const folderInput = registerForm.folder_images;
  const predictForm = document.getElementById("predict-form");
  const predictVideoButton = document.getElementById("predict-video-btn");

  registerForm.addEventListener("submit", (event) => {
    event.preventDefault();

    runLocked("Registrando imagen", async () => {
      const identity = registerForm.identity.value.trim();
      const file = registerForm.image.files[0];

      if (!identity) {
        throw new Error("Completa el nombre / etiqueta.");
      }

      if (!file) {
        throw new Error("Selecciona una imagen para registrar.");
      }

      await submitInsert({ identity, file });
      registerForm.image.value = "";
    });
  });

  folderInput.addEventListener("change", () => {
    const files = filterImageFiles(folderInput.files);
    folderSelection.textContent = files.length
      ? describeBatchSelection(files)
      : "Selecciona una carpeta con multiples fotos del mismo perfil.";
  });

  document.getElementById("register-folder-btn").addEventListener("click", () => {
    runLocked("Registrando carpeta", async () => {
      const identity = registerForm.identity.value.trim();
      const files = filterImageFiles(folderInput.files);

      if (!identity) {
        throw new Error("Completa el nombre / etiqueta.");
      }

      if (!files.length) {
        throw new Error("Selecciona una carpeta con imagenes.");
      }

      await submitInsertBatch({ identity, files });
      folderInput.value = "";
      folderSelection.textContent = "Selecciona una carpeta con multiples fotos del mismo perfil.";
    });
  });

  predictForm.addEventListener("submit", (event) => {
    event.preventDefault();

    runLocked("Ejecutando inferencia", async () => {
      const file = predictForm.image.files[0];
      if (!file) {
        throw new Error("Selecciona una imagen para predecir.");
      }

      const controls = normalizePredictControls(predictForm);
      await submitPredict({ file, controls });
      predictForm.image.value = "";
    });
  });

  predictVideoButton.addEventListener("click", () => {
    runLocked("Procesando video", async () => {
      const file = predictForm.video.files[0];
      if (!file) {
        throw new Error("Selecciona un video para procesar.");
      }

      const controls = normalizePredictControls(predictForm);
      await submitPredict({ file, controls, sourceType: "video" });
      predictForm.video.value = "";
    });
  });
}

function bindUtilityActions() {
  document.getElementById("reset-store-btn").addEventListener("click", () => {
    runLocked("Reiniciando base", () => resetStore());
  });

  document.getElementById("copy-response-btn").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(responseOutput.textContent);
      addLog("Copiado", "La respuesta JSON se copio al portapapeles.");
    } catch (error) {
      addLog("Error", "No se pudo copiar la respuesta.");
    }
  });

  document.getElementById("clear-log-btn").addEventListener("click", () => {
    state.logEntries = [];
    renderLog();
  });
}

async function init() {
  renderLog();
  resetVisuals();
  setMetrics({});
  await checkHealth();
  bindForms();
  bindUtilityActions();
}

init().catch((error) => {
  updateResponse({ error: error.message });
  addLog("Error de inicio", error.message);
});
