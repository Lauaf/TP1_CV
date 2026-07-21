from __future__ import annotations

import json
import os
from typing import Any

import cv2
import gradio as gr
import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()

API_BASE = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
# Los links de descarga van al navegador del usuario, que no puede resolver el
# hostname interno de Docker (BACKEND_URL=http://backend:8000); usan esta base
# publica en su lugar.
PUBLIC_API_BASE = os.environ.get("PUBLIC_BACKEND_URL", "http://localhost:8000").rstrip("/")


def _client() -> httpx.Client:
    return httpx.Client(timeout=120.0)


def _abs_url(rel: str | None, base: str = API_BASE) -> str | None:
    if not rel:
        return None
    if rel.startswith("http://") or rel.startswith("https://"):
        return rel
    return f"{base}{rel}" if rel.startswith("/") else f"{base}/{rel}"


def upload_numpy_image(image: np.ndarray | None) -> str:
    if image is None:
        raise ValueError("Falta la imagen.")
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr)
    if not ok:
        raise RuntimeError("No se pudo codificar la imagen.")
    data = buf.tobytes()
    files = {"file": ("upload.jpg", data, "image/jpeg")}
    with _client() as client:
        response = client.post(f"{API_BASE}/upload", files=files)
        response.raise_for_status()
        body = response.json()
    return str(body["path"])


def upload_local_file(path: str) -> str:
    file_path = (path or "").strip()
    if not file_path:
        raise ValueError("Falta una imagen.")
    suffix = os.path.splitext(file_path)[1].lower() or ".jpg"
    content_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
        ".gif": "image/gif",
    }.get(suffix, "application/octet-stream")
    with open(file_path, "rb") as handle:
        data = handle.read()
    files = {"file": (os.path.basename(file_path), data, content_type)}
    with _client() as client:
        response = client.post(f"{API_BASE}/upload", files=files)
        response.raise_for_status()
        body = response.json()
    return str(body["path"])


# Keypoints de 5 puntos en el espacio del recorte.
_KP_EDGES_5 = ((0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4))

_KP_COLORS_BGR = (
    (40, 40, 220),
    (220, 40, 40),
    (60, 220, 60),
    (220, 220, 60),
    (220, 60, 220),
)


def _keypoints_crop_to_full(
    keypoints: dict[str, Any], x1: int, y1: int
) -> dict[int, tuple[int, int]]:
    out: dict[int, tuple[int, int]] = {}
    for key, val in keypoints.items():
        if not isinstance(key, str) or not key.startswith("k"):
            continue
        try:
            idx = int(key[1:])
        except ValueError:
            continue
        if not isinstance(val, (list, tuple)) or len(val) < 2:
            continue
        px = int(round(float(val[0]))) + x1
        py = int(round(float(val[1]))) + y1
        out[idx] = (px, py)
    return out


def draw_boxes_on_bgr(image_bgr: np.ndarray, result: dict[str, Any]) -> np.ndarray:
    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    for det in result.get("detections", []):
        x1, y1, x2, y2 = (int(v) for v in det["bbox"])
        label = det.get("label", "?")
        score = det.get("score", 0.0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (80, 220, 80), 2)
        txt = f"{label} ({score})"
        cv2.putText(
            vis,
            txt,
            (x1, max(0, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (80, 220, 80),
            2,
        )
        raw_kp = det.get("keypoints") or {}
        if not isinstance(raw_kp, dict) or not raw_kp:
            continue
        pts = _keypoints_crop_to_full(raw_kp, x1, y1)
        edges = _KP_EDGES_5 if max(pts.keys(), default=-1) <= 4 else ()
        line_color = (200, 230, 255)
        for a, b in edges:
            pa, pb = pts.get(a), pts.get(b)
            if pa is None or pb is None:
                continue
            cv2.line(vis, pa, pb, line_color, 1, cv2.LINE_AA)
        for i, (px, py) in sorted(pts.items()):
            px = max(0, min(px, w - 1))
            py = max(0, min(py, h - 1))
            col = _KP_COLORS_BGR[i % len(_KP_COLORS_BGR)]
            cv2.circle(vis, (px, py), 4, col, -1, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"k{i}",
                (px + 4, py - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def decode_image_bytes(content: bytes) -> np.ndarray | None:
    arr = np.frombuffer(content, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def start_predict(image: np.ndarray | None) -> tuple[str, str]:
    try:
        path = upload_numpy_image(image)
        with _client() as client:
            response = client.post(
                f"{API_BASE}/predict",
                json={"source_path": path, "source_type": "image"},
            )
            response.raise_for_status()
            job_id = response.json()["job_id"]
        msg = (
            f"Trabajo encolado. **job_id:** `{job_id}`\n\n"
            f"Backend configurado: `{PUBLIC_API_BASE}`\n\n"
            "Pulsa **Consultar resultado de este job** o usa la pestana **Estado y resultados**."
        )
        return job_id, msg
    except httpx.HTTPStatusError as exc:
        return "", f"Error HTTP: {exc.response.status_code} - {exc.response.text[:500]}"
    except Exception as exc:
        return "", f"Error: {exc}"


def start_predict_video(video_path: str | None) -> tuple[str, str]:
    try:
        path = (video_path or "").strip()
        if not path:
            return "", "Selecciona un video."
        uploaded_path = upload_local_file(path)
        with _client() as client:
            response = client.post(
                f"{API_BASE}/predict",
                json={"source_path": uploaded_path, "source_type": "video"},
            )
            response.raise_for_status()
            job_id = response.json()["job_id"]
        msg = (
            f"Video encolado. **job_id:** `{job_id}`\n\n"
            f"Backend configurado: `{PUBLIC_API_BASE}`\n\n"
            "El procesamiento de video puede tardar mas que una imagen. "
            "Usa **Consultar resultado de este job** o la pestana **Estado y resultados**."
        )
        return job_id, msg
    except httpx.HTTPStatusError as exc:
        return "", f"Error HTTP: {exc.response.status_code} - {exc.response.text[:500]}"
    except Exception as exc:
        return "", f"Error: {exc}"


def start_register(identity: str, image: np.ndarray | None) -> tuple[str, str]:
    try:
        name = (identity or "").strip()
        if not name:
            return "", "Indica un nombre de identidad."
        path = upload_numpy_image(image)
        with _client() as client:
            response = client.post(
                f"{API_BASE}/insert",
                json={"identity": name, "image_path": path, "metadata": {"source": "frontend"}},
            )
            response.raise_for_status()
            job_id = response.json()["job_id"]
        msg = (
            f"Registro encolado. **job_id:** `{job_id}`\n\n"
            "Consulta el estado en **Estado y resultados**."
        )
        return job_id, msg
    except httpx.HTTPStatusError as exc:
        return "", f"Error HTTP: {exc.response.status_code} - {exc.response.text[:500]}"
    except Exception as exc:
        return "", f"Error: {exc}"


def start_register_batch(identity: str, file_paths: list[str] | None) -> tuple[str, str]:
    try:
        name = (identity or "").strip()
        if not name:
            return "", "Indica un nombre de identidad."
        if not file_paths:
            return "", "Selecciona al menos una imagen."

        uploaded_paths = [upload_local_file(path) for path in file_paths]
        with _client() as client:
            response = client.post(
                f"{API_BASE}/insert-batch",
                json={
                    "identity": name,
                    "image_paths": uploaded_paths,
                    "metadata": {"source": "frontend-batch"},
                },
            )
            response.raise_for_status()
            job_id = response.json()["job_id"]
        msg = (
            f"Registro por lote encolado. **job_id:** `{job_id}`\n\n"
            f"Imagenes enviadas: **{len(uploaded_paths)}**.\n\n"
            "Consulta el estado en **Estado y resultados**."
        )
        return job_id, msg
    except httpx.HTTPStatusError as exc:
        return "", f"Error HTTP: {exc.response.status_code} - {exc.response.text[:500]}"
    except Exception as exc:
        return "", f"Error: {exc}"


def consult_status(job_id: str) -> tuple[np.ndarray | None, str, str, str]:
    raw = (job_id or "").strip()
    if not raw:
        return None, "", "", "Ingresa un job_id."

    try:
        with _client() as client:
            response = client.get(f"{API_BASE}/status/{raw}")
            if response.status_code == 404:
                return None, "", "", "job_id no encontrado."
            response.raise_for_status()
            status_payload = response.json()
    except httpx.HTTPError as exc:
        return None, "", "", f"No se pudo consultar el estado: {exc}"

    status = status_payload.get("status")
    if status == "inProgress":
        return None, "", "", "**Estado:** en progreso..."

    if status == "failed":
        reason = status_payload.get("reason") or "sin detalle"
        return None, "", "", f"**Estado:** fallido\n\n`{reason}`"

    artifact_url = status_payload.get("artifact_url")
    source_image_url = status_payload.get("source_image_url")
    link = status_payload.get("link") or ""
    media_url = _abs_url(link) if link not in ("", "none") else None

    links_lines = []
    if media_url:
        links_lines.append(f"- [Descargar medio procesado]({_abs_url(link, PUBLIC_API_BASE)})")
    artifact_download = _abs_url(artifact_url)
    source_download = _abs_url(source_image_url)
    if artifact_download:
        links_lines.append(f"- [Descargar artefacto]({_abs_url(artifact_url, PUBLIC_API_BASE)})")
    if source_download:
        links_lines.append(f"- [Descargar imagen origen]({_abs_url(source_image_url, PUBLIC_API_BASE)})")
    links_md = "\n".join(links_lines) if links_lines else ""

    if not artifact_url and link not in ("", "none"):
        return (
            None,
            "",
            links_md,
            f"**Estado:** hecho, sin URL publica para: `{link}`",
        )

    if not artifact_url:
        return None, "", links_md, "**Estado:** hecho, pero sin enlace de descarga."

    try:
        with _client() as client:
            artifact_response = client.get(_abs_url(artifact_url) or "")
            artifact_response.raise_for_status()
            content = artifact_response.content
            content_type = artifact_response.headers.get("content-type", "")
    except httpx.HTTPError as exc:
        return None, "", links_md, f"Error al bajar el artefacto: {exc}"

    looks_json = bool(artifact_url and str(artifact_url).lower().rstrip("/").endswith(".json"))
    if looks_json or "json" in content_type:
        try:
            data = json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, "", links_md, "No se pudo parsear el JSON de resultado."

        if "registered_count" in data and "identity" in data:
            pretty = json.dumps(data, ensure_ascii=False, indent=2)
            extra = (
                f"**Identidad:** {data.get('identity')}\n\n"
                f"**Registradas:** {data.get('registered_count', 0)}\n\n"
                f"**Fallidas:** {data.get('failed_count', 0)}\n\n"
                f"{links_md}"
            )
            return None, pretty, extra, "**Estado:** completado (registro por lote)."

        pretty = json.dumps(data, ensure_ascii=False, indent=2)
        people = ", ".join(data.get("detected_people") or []) or "(ninguno)"
        extra = f"**Personas detectadas:** {people}\n\n{links_md}"
        if data.get("source_type") == "video":
            frames = data.get("frames_processed", 0)
            return None, pretty, extra, f"**Estado:** completado (video, {frames} frames procesados)."

        if media_url:
            with _client() as client:
                media_response = client.get(media_url)
                media_response.raise_for_status()
            img_bgr = decode_image_bytes(media_response.content)
            if img_bgr is not None:
                return (
                    cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                    pretty,
                    extra,
                    "**Estado:** completado (prediccion).",
                )

        src_url = _abs_url(source_image_url)
        if not src_url:
            return None, pretty, extra, "**Estado:** completado (prediccion); falta imagen origen."

        with _client() as client:
            image_response = client.get(src_url)
            image_response.raise_for_status()
        img_bgr = decode_image_bytes(image_response.content)
        if img_bgr is None:
            return None, pretty, extra, "**Estado:** completado; no se pudo decodificar la imagen origen."
        vis = draw_boxes_on_bgr(img_bgr, data)
        return vis, pretty, extra, "**Estado:** completado (prediccion)."

    img_bgr = decode_image_bytes(content)
    if img_bgr is None:
        return None, "", links_md, "No se pudo decodificar la imagen del resultado."
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    extra = f"Imagen resultante.\n\n{links_md}"
    return rgb, "", extra, "**Estado:** completado."


def build_ui() -> gr.Blocks:
    title = os.environ.get("APP_NAME", "Reconocimiento facial") + " - UI auxiliar"
    with gr.Blocks(title=title, theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "### Reconocimiento facial (cliente HTTP)\n"
            f"Backend configurado: `{PUBLIC_API_BASE}`. "
            "Sube imagenes, obten **job_id** y consulta el estado. "
            "El registro soporta imagen individual y lote para la misma identidad. "
            "Las descargas usan los endpoints `/files/output/...` y `/files/data/...`. "
            "En prediccion se dibujan bounding boxes, keypoints y etiquetas."
        )

        job_id_shared = gr.Textbox(label="Job ID (ultimo o manual)", lines=1)

        with gr.Tab("Predecir"):
            gr.Markdown("Llama a `POST /upload` y `POST /predict`.")
            pred_in = gr.Image(label="Imagen", type="numpy", height=320)
            pred_btn = gr.Button("Iniciar prediccion", variant="primary")
            pred_log = gr.Markdown()
            pred_quick = gr.Button("Consultar resultado de este job")

        with gr.Tab("Predecir (video)"):
            gr.Markdown(
                "Llama a `POST /upload` y `POST /predict` con `source_type=video`. "
                "El resultado incluye cantidad de frames procesados, personas detectadas "
                "y un video anotado descargable (bounding boxes + etiquetas por frame)."
            )
            pred_video_in = gr.Video(label="Video", sources=["upload"])
            pred_video_btn = gr.Button("Iniciar prediccion sobre video", variant="primary")
            pred_video_log = gr.Markdown()
            pred_video_quick = gr.Button("Consultar resultado de este job")

        with gr.Tab("Registrar identidad"):
            gr.Markdown("Usa `POST /upload` + `POST /insert` o `POST /insert-batch`.")
            reg_name = gr.Textbox(label="Nombre / etiqueta", placeholder="ej. Ana")
            with gr.Row():
                reg_in = gr.Image(label="Imagen individual", type="numpy", height=320)
                reg_files = gr.File(
                    label="Lote de imagenes",
                    file_count="multiple",
                    file_types=["image"],
                    type="filepath",
                )
            with gr.Row():
                reg_btn = gr.Button("Registrar imagen", variant="primary")
                reg_batch_btn = gr.Button("Registrar lote")
            reg_log = gr.Markdown()

        with gr.Tab("Estado y resultados"):
            gr.Markdown("Usa `GET /status/{job_id}` para consultar el resultado.")
            status_in = gr.Textbox(label="job_id a consultar", lines=1)
            status_btn = gr.Button("Consultar", variant="primary")
            status_line = gr.Markdown()
            extra_md = gr.Markdown()
            vis_out = gr.Image(label="Vista anotada", height=420)
            with gr.Accordion("JSON de resultado", open=False):
                json_out = gr.Code(label="JSON de resultado", language="json", lines=16)

        def _on_pred(img: np.ndarray | None) -> tuple[str, str, str, None, str]:
            jid, msg = start_predict(img)
            return jid, msg, jid, None, ""

        def _on_pred_video(video_path: str | None) -> tuple[str, str, str]:
            jid, msg = start_predict_video(video_path)
            return jid, msg, jid

        def _on_reg(name: str, img: np.ndarray | None) -> tuple[str, str, str, None, str]:
            jid, msg = start_register(name, img)
            return jid, msg, jid, None, ""

        pred_btn.click(
            _on_pred,
            pred_in,
            [job_id_shared, pred_log, status_in, vis_out, json_out],
        )
        pred_video_btn.click(
            _on_pred_video,
            pred_video_in,
            [job_id_shared, pred_video_log, status_in],
        )
        reg_btn.click(
            _on_reg,
            [reg_name, reg_in],
            [job_id_shared, reg_log, status_in, vis_out, json_out],
        )

        def _on_reg_batch(name: str, files: list[str] | None) -> tuple[str, str, str, None, str]:
            jid, msg = start_register_batch(name, files)
            return jid, msg, jid, None, ""

        reg_batch_btn.click(
            _on_reg_batch,
            [reg_name, reg_files],
            [job_id_shared, reg_log, status_in, vis_out, json_out],
        )

        def _consult(from_id: str) -> tuple[Any, str, str, str]:
            vis, js, extra, line = consult_status(from_id)
            return vis, js, extra, line

        status_btn.click(
            _consult,
            status_in,
            [vis_out, json_out, extra_md, status_line],
        )
        pred_quick.click(
            _consult,
            job_id_shared,
            [vis_out, json_out, extra_md, status_line],
        )

    return demo
