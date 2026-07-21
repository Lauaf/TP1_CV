from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _discover_roots() -> tuple[Path, Path]:
    current_dir = Path(__file__).resolve().parent
    src_root = current_dir.parent
    project_root = src_root.parent if (src_root.parent / "src").is_dir() else src_root
    return project_root, src_root


PROJECT_ROOT, SRC_ROOT = _discover_roots()


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None else default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None else default


def _resolve_path(raw: str, *, prefer_project_root: bool = False) -> Path:
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate

    search_roots = [Path.cwd(), SRC_ROOT, PROJECT_ROOT]
    if prefer_project_root:
        search_roots = [PROJECT_ROOT, SRC_ROOT, Path.cwd()]

    for root in search_roots:
        resolved = (root / candidate).resolve()
        if resolved.exists():
            return resolved

    fallback_root = PROJECT_ROOT if prefer_project_root else Path.cwd()
    return (fallback_root / candidate).resolve()


@dataclass(slots=True)
class Settings:
    cors_origins: str = "*"
    app_name: str = "TP1 - Reconocimiento Facial"
    model_name: str | None = None
    face_detector_backend: str = "opencv_yunet"
    embedding_backend: str = "facenet_pytorch"
    embedding_model_name: str = "vit_base_patch16_224"
    embedding_pretrained: bool = False
    similarity_metric: str = "cosine"
    similarity_threshold: float = 0.55
    identity_match_top_n: int = 2
    identity_min_margin: float = 0.08
    identity_candidate_pool_size: int = 24
    embeddings_path: Path = Path("data/embeddings.json")
    data_path: Path = Path("data")
    output_path: Path = Path("output")
    model_path: Path = Path("models")
    max_workers: int = 2
    face_size: int = 224
    embedding_dim: int = 512
    use_pgvector: bool = False
    yunet_model_path: Path = Path("models/face_detection_yunet_2023mar.onnx")
    yunet_score_threshold: float = 0.6
    yunet_nms_threshold: float = 0.3
    yunet_top_k: int = 20
    min_face_area_ratio: float = 0.015
    blur_threshold: float = 60.0
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "vector_db"
    postgres_user: str = "user"
    postgres_password: str = "password"

    @classmethod
    def from_env(cls) -> "Settings":
        try:
            from dotenv import load_dotenv

            load_dotenv(PROJECT_ROOT / ".env")
            load_dotenv(SRC_ROOT / ".env")
        except Exception:
            pass

        model_name = os.getenv("MODEL_NAME")
        cleaned_model_name = model_name.strip() if model_name else None
        if cleaned_model_name == "":
            cleaned_model_name = None

        return cls(
            cors_origins=os.getenv("CORS_ORIGINS", "*"),
            app_name=os.getenv("APP_NAME", "TP1 - Reconocimiento Facial"),
            model_name=cleaned_model_name,
            face_detector_backend=os.getenv("FACE_DETECTOR_BACKEND", "opencv_yunet"),
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "facenet_pytorch"),
            embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", "vit_base_patch16_224"),
            embedding_pretrained=_get_bool("EMBEDDING_PRETRAINED", False),
            similarity_metric=os.getenv("SIMILARITY_METRIC", "cosine"),
            similarity_threshold=_get_float("SIMILARITY_THRESHOLD", 0.55),
            identity_match_top_n=_get_int("IDENTITY_MATCH_TOP_N", 2),
            identity_min_margin=_get_float("IDENTITY_MIN_MARGIN", 0.08),
            identity_candidate_pool_size=_get_int("IDENTITY_CANDIDATE_POOL_SIZE", 24),
            embeddings_path=_resolve_path(os.getenv("EMBEDDINGS_PATH", "data/embeddings.json")),
            data_path=_resolve_path(os.getenv("DATA_PATH", "data")),
            output_path=_resolve_path(os.getenv("OUTPUT_PATH", "output")),
            model_path=_resolve_path(os.getenv("MODEL_PATH", "models"), prefer_project_root=True),
            max_workers=_get_int("MAX_WORKERS", 2),
            face_size=_get_int("FACE_SIZE", 224),
            embedding_dim=_get_int("EMBEDDING_DIM", 512),
            use_pgvector=_get_bool("USE_PGVECTOR", False),
            yunet_model_path=_resolve_path(
                os.getenv("YUNET_MODEL_PATH", "models/face_detection_yunet_2023mar.onnx"),
                prefer_project_root=True,
            ),
            yunet_score_threshold=_get_float("YUNET_SCORE_THRESHOLD", 0.6),
            yunet_nms_threshold=_get_float("YUNET_NMS_THRESHOLD", 0.3),
            yunet_top_k=_get_int("YUNET_TOP_K", 20),
            min_face_area_ratio=_get_float("MIN_FACE_AREA_RATIO", 0.015),
            blur_threshold=_get_float("BLUR_THRESHOLD", 60.0),
            postgres_host=os.getenv("POSTGRES_HOST", "localhost"),
            postgres_port=_get_int("POSTGRES_PORT", 5432),
            postgres_db=os.getenv("POSTGRES_DB", "vector_db"),
            postgres_user=os.getenv("POSTGRES_USER", "user"),
            postgres_password=os.getenv("POSTGRES_PASSWORD", "password"),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()


settings = get_settings()
