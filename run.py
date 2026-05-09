from __future__ import annotations

import shutil
from pathlib import Path

import uvicorn


def main() -> None:
    project_root = Path(__file__).resolve().parent
    src_root = project_root / "src"
    env_path = project_root / ".env"
    env_example = project_root / ".env.local.example"
    if not env_path.exists() and env_example.exists():
        shutil.copyfile(env_example, env_path)

    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        app_dir=str(src_root),
        reload_dirs=[str(src_root)],
    )


if __name__ == "__main__":
    main()
