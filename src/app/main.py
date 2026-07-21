import logging

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from lib.api import face_service, router
from lib.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Backend de Reconocimiento Facial",
    version="0.1.0",
    description="API del TP1 de Computer Vision.",
)

_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/health", tags=["health"])
async def health() -> dict[str, str]:
    if settings.face_detector_backend == "opencv_yunet" and not settings.yunet_model_path.exists():
        logger.error("YuNet model not found: %s", settings.yunet_model_path)
        raise HTTPException(
            status_code=500,
            detail=f"YuNet model not found: {settings.yunet_model_path}",
        )

    try:
        dummy_image = np.zeros((32, 32, 3), dtype=np.uint8)
        face_service.embedder.extract(dummy_image)
    except Exception as exc:
        logger.exception("El embedder no responde correctamente")
        raise HTTPException(status_code=500, detail=f"Embedder no disponible: {exc}") from exc

    model_name = settings.model_name or settings.embedding_backend
    logger.info(
        "Health ok. detector=%s embedder=%s model=%s",
        settings.face_detector_backend,
        settings.embedding_backend,
        model_name,
    )
    return {
        "status": "ok",
        "detector": settings.face_detector_backend,
        "embedder": settings.embedding_backend,
        "model": model_name,
        "store": "pgvector" if settings.use_pgvector else "json",
    }
