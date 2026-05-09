from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class EmbeddingRecord(BaseModel):
    id_imagen: str
    embedding: list[float]
    path: str
    etiqueta: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class InsertRequest(BaseModel):
    identity: str
    image_path: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class InsertBatchRequest(BaseModel):
    identity: str
    image_paths: list[str]
    metadata: dict[str, Any] = Field(default_factory=dict)


class AlignedFace(BaseModel):
    """Rostro alineado listo para generar embedding."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    bbox: Any
    keypoints: Any
    image: Any
    embedding: Optional[list[float]] = None


class PredictRequest(BaseModel):
    source_path: str
    source_type: Literal["image", "video"] = "image"
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_face_area_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_faces: Optional[int] = Field(default=None, ge=1, le=50)
    primary_face_only: bool = False
    prefer_landmarked_faces: bool = True


class AsyncTaskCreated(BaseModel):
    status: Literal["accepted"] = "accepted"
    job_id: str


class UploadResponse(BaseModel):
    """Ruta interna y URL publica del archivo subido."""

    path: str
    download_url: str


class StatusResponse(BaseModel):
    status: Literal["done", "inProgress", "failed"]
    link: str
    reason: Optional[str] = None
    artifact_url: Optional[str] = Field(
        default=None,
        description="URL relativa al API del artefacto principal (.json o imagen de registro).",
    )
    source_image_url: Optional[str] = Field(
        default=None,
        description="URL relativa de la imagen original asociada al resultado.",
    )


class FaceDetection(BaseModel):
    bbox: list[int]
    keypoints: dict[str, list[int]]
    label: str
    score: float


class PredictResult(BaseModel):
    source_path: str
    detections: list[FaceDetection]
    detected_people: list[str]
