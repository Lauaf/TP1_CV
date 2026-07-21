import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from lib.api import router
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

PACKAGE_DIR = Path(__file__).resolve().parent
WEB_DIR = PACKAGE_DIR.parent / "web"

if WEB_DIR.exists():
    app.mount("/app-assets", StaticFiles(directory=str(WEB_DIR)), name="app-assets")

app.include_router(router)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health", tags=["health"])
async def health() -> dict[str, str]:
    if settings.face_detector_backend == "opencv_yunet" and not settings.yunet_model_path.exists():
        logger.error("YuNet model not found: %s", settings.yunet_model_path)
        raise HTTPException(
            status_code=500,
            detail=f"YuNet model not found: {settings.yunet_model_path}",
        )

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
