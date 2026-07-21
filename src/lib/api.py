from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, Response, UploadFile, status
from fastapi.responses import FileResponse

from lib.config import settings
from lib.schemas import (
    AsyncTaskCreated,
    InsertBatchRequest,
    InsertRequest,
    PredictRequest,
    StatusResponse,
    UploadResponse,
)
from lib.services.face_service import FaceService
from lib.services.task_manager import TaskManager
from lib.storage.embedding_store import EmbeddingStore

logger = logging.getLogger(__name__)

router = APIRouter(tags=["face-recognition"])
task_manager = TaskManager()
DEMO_DIR = settings.data_path / "demo"

if settings.use_pgvector:
    from lib.storage.pgvector_store import PgVectorEmbeddingStore

    logger.info("Using PostgreSQL vector store")
    embedding_store = PgVectorEmbeddingStore(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
        embedding_dim=settings.embedding_dim,
    )
else:
    logger.info("Using JSON file vector store")
    embedding_store = EmbeddingStore(settings.embeddings_path)


def _resolved_model_path() -> Path | None:
    """Resuelve el checkpoint cuando MODEL_PATH apunta a una carpeta."""
    base = settings.model_path
    name = (settings.model_name or "").strip()
    if name and base.is_dir():
        return base / name
    if base.is_file():
        return base
    return None


face_service = FaceService(
    store=embedding_store,
    similarity_metric=settings.similarity_metric,
    similarity_threshold=settings.similarity_threshold,
    face_size=settings.face_size,
    model_path=_resolved_model_path(),
    detector_backend=settings.face_detector_backend,
    embedding_backend=settings.embedding_backend,
    embedding_model_name=settings.embedding_model_name,
    embedding_pretrained=settings.embedding_pretrained,
    yunet_model_path=settings.yunet_model_path,
    yunet_score_threshold=settings.yunet_score_threshold,
    yunet_nms_threshold=settings.yunet_nms_threshold,
    yunet_top_k=settings.yunet_top_k,
    min_face_area_ratio=settings.min_face_area_ratio,
    identity_match_top_n=settings.identity_match_top_n,
    identity_min_margin=settings.identity_min_margin,
    identity_candidate_pool_size=settings.identity_candidate_pool_size,
    blur_threshold=settings.blur_threshold,
)


def _safe_file_under(root: Path, relpath: str) -> Path:
    root = root.resolve()
    rel = (relpath or "").replace("\\", "/").strip("/")
    if not rel or ".." in rel.split("/"):
        raise HTTPException(status_code=400, detail="invalid path")
    candidate = (root / rel).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="path outside allowed root") from exc
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    return candidate


def _file_to_public_url(path: Path) -> str | None:
    try:
        p = path.resolve()
    except OSError:
        return None
    for base, prefix in (
        (settings.output_path, "/files/output"),
        (settings.data_path, "/files/data"),
    ):
        try:
            rel = p.relative_to(base.resolve())
            return f"{prefix}/{rel.as_posix()}"
        except ValueError:
            continue
    return None


def _urls_for_status(link: str) -> tuple[str | None, str | None]:
    if link in ("", "none"):
        return None, None
    p = Path(link)
    if not p.is_file():
        return None, None
    artifact = _file_to_public_url(p)
    source: str | None = None
    if p.suffix.lower() == ".json":
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            sp = payload.get("source_path")
            if isinstance(sp, str) and sp:
                source = _file_to_public_url(Path(sp))
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    return artifact, source


def _status_link_to_public_url(link: str) -> str:
    if link in ("", "none"):
        return "none"
    public_url = _file_to_public_url(Path(link))
    return public_url or "none"


def _demo_manifest() -> dict:
    register_groups = [
        {
            "person_id": "lau_001",
            "label": "lau",
            "images": [
                {
                    "name": "lau_register_01.jpg",
                    "url": "/files/data/demo/register/lau/lau_register_01.jpg",
                },
                {
                    "name": "lau_register_02.jpg",
                    "url": "/files/data/demo/register/lau/lau_register_02.jpg",
                },
            ],
        },
        {
            "person_id": "valu_001",
            "label": "valu",
            "images": [
                {
                    "name": "valu_register_01.jpg",
                    "url": "/files/data/demo/register/valu/valu_register_01.jpg",
                },
                {
                    "name": "valu_register_02.jpg",
                    "url": "/files/data/demo/register/valu/valu_register_02.jpg",
                },
            ],
        },
    ]
    predict_samples = [
        {
            "label": "lau",
            "file_name": "lau_predict_01.jpg",
            "url": "/files/data/demo/predict/lau_predict_01.jpg",
        },
        {
            "label": "valu",
            "file_name": "valu_predict_01.jpeg",
            "url": "/files/data/demo/predict/valu_predict_01.jpeg",
        },
        {
            "label": "valu-alt",
            "file_name": "valu_predict_02.jpg",
            "url": "/files/data/demo/predict/valu_predict_02.jpg",
        },
    ]
    return {
        "register": register_groups,
        "predict": predict_samples,
        "available": DEMO_DIR.exists(),
    }


def _reset_demo_store() -> Path:
    if settings.use_pgvector:
        raise HTTPException(
            status_code=409,
            detail="El reset de demo solo esta disponible con USE_PGVECTOR=false.",
        )

    settings.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    settings.embeddings_path.write_text("[]", encoding="utf-8")
    return settings.embeddings_path


@router.post("/upload", response_model=UploadResponse)
async def upload_image(file: UploadFile = File(...)) -> UploadResponse:
    uploads_dir = settings.output_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    raw_name = (file.filename or "upload").strip()
    suffix = Path(raw_name).suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".mp4", ".mov", ".avi", ".mkv"):
        suffix = ".jpg"
    dest = uploads_dir / f"up_{uuid4().hex}{suffix}"
    data = await file.read()
    dest.write_bytes(data)
    rel = dest.resolve().relative_to(settings.output_path.resolve())
    return UploadResponse(
        path=str(dest.resolve()),
        download_url=f"/files/output/{rel.as_posix()}",
    )


@router.get("/demo/manifest")
async def demo_manifest() -> dict:
    return _demo_manifest()


@router.post("/demo/reset-store")
async def reset_demo_store() -> dict[str, str]:
    store_path = _reset_demo_store()
    return {"status": "ok", "store_path": str(store_path)}


@router.get("/files/output/{file_path:path}")
async def download_output_file(file_path: str) -> FileResponse:
    path = _safe_file_under(settings.output_path, file_path)
    media, _ = mimetypes.guess_type(path.name)
    return FileResponse(path, filename=path.name, media_type=media or "application/octet-stream")


@router.get("/files/data/{file_path:path}")
async def download_data_file(file_path: str) -> FileResponse:
    path = _safe_file_under(settings.data_path, file_path)
    media, _ = mimetypes.guess_type(path.name)
    return FileResponse(path, filename=path.name, media_type=media or "application/octet-stream")


@router.post("/insert", response_model=AsyncTaskCreated)
async def insert(payload: InsertRequest, response: Response) -> AsyncTaskCreated:
    response.status_code = status.HTTP_202_ACCEPTED
    job_id = task_manager.create_job()

    async def _process() -> str:
        await asyncio.sleep(0.05)
        logger.info("Registrando identidad %s desde %s", payload.identity, payload.image_path)
        record = face_service.register_identity(
            identity=payload.identity,
            image_path=payload.image_path,
            metadata=payload.metadata,
        )
        return record.path

    task_manager.schedule(job_id, _process())
    return AsyncTaskCreated(job_id=job_id)


@router.post("/insert-batch", response_model=AsyncTaskCreated)
async def insert_batch(payload: InsertBatchRequest, response: Response) -> AsyncTaskCreated:
    response.status_code = status.HTTP_202_ACCEPTED
    job_id = task_manager.create_job()

    async def _process() -> str:
        await asyncio.sleep(0.05)
        logger.info("Registering %s images for identity: %s", len(payload.image_paths), payload.identity)
        return face_service.register_identity_batch(
            identity=payload.identity,
            image_paths=payload.image_paths,
            metadata=payload.metadata,
            output_path=settings.output_path,
        )

    task_manager.schedule(job_id, _process())
    return AsyncTaskCreated(job_id=job_id)


@router.post("/predict", response_model=AsyncTaskCreated)
async def predict(payload: PredictRequest, response: Response) -> AsyncTaskCreated:
    response.status_code = status.HTTP_202_ACCEPTED
    job_id = task_manager.create_job()

    async def _process() -> str:
        await asyncio.sleep(0.05)
        logger.info("Ejecutando prediccion sobre %s", payload.source_path)
        return face_service.predict(
            payload.source_path,
            settings.output_path,
            source_type=payload.source_type,
            similarity_threshold=payload.similarity_threshold,
            min_face_area_ratio=payload.min_face_area_ratio,
            max_faces=payload.max_faces,
            primary_face_only=payload.primary_face_only,
            prefer_landmarked_faces=payload.prefer_landmarked_faces,
        )

    task_manager.schedule(job_id, _process())
    return AsyncTaskCreated(job_id=job_id)


@router.get("/status/{job_id}", response_model=StatusResponse)
async def status_by_id(job_id: str) -> StatusResponse:
    state = task_manager.get(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="job_id not found")
    artifact_url = _file_to_public_url(Path(state.artifact_path)) if state.artifact_path else None
    source_image_url = _file_to_public_url(Path(state.source_path)) if state.source_path else None
    public_link = state.link
    if state.status == "done":
        public_link = _status_link_to_public_url(state.link)
        if artifact_url is None and source_image_url is None:
            artifact_url, source_image_url = _urls_for_status(state.link)
    return StatusResponse(
        status=state.status,
        link=public_link,
        reason=state.error,
        artifact_url=artifact_url,
        source_image_url=source_image_url,
    )
