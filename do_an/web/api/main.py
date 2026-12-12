"""Điểm vào FastAPI. Chạy: uvicorn api.main:app --port 8010 (từ thư mục web/)."""
from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import config
from ai import model_registry
from api.routers import admin, auth, batches, detect, gardens, info, sessions
from db.session import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    if model_registry.weight_file() is not None:   # nạp model nền để lần nhận diện đầu không phải chờ
        threading.Thread(target=model_registry.get_model, daemon=True).start()
    yield


app = FastAPI(title="RL-YOLO API", version="1.0", lifespan=lifespan)
# Vite dev server proxy /api nên thường không cần CORS; để sẵn cho trường hợp mở thẳng cổng 5173.
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

for r in (auth, detect, sessions, batches, gardens, info, admin):
    app.include_router(r.router)

app.mount("/static/classes", StaticFiles(directory=config.CLASS_IMG_DIR), name="classes")
app.mount("/static/figures", StaticFiles(directory=config.FIGURE_DIR), name="figures")
app.mount("/static/samples", StaticFiles(directory=config.SAMPLE_DIR), name="samples")
app.mount("/static/ui", StaticFiles(directory=config.WEB_DIR / "assets" / "ui"), name="ui")

# Bản demo: một tiến trình phục vụ cả API lẫn giao diện React đã build (frontend/dist).
DIST = config.WEB_DIR / "frontend" / "dist"
if (DIST / "index.html").is_file():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="spa-assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith(("api/", "static/")):
            raise HTTPException(404, "Không có đường dẫn này")
        f = (DIST / path).resolve()
        if path and f.is_file() and DIST.resolve() in f.parents:    # favicon.svg, v.v.
            return FileResponse(f)
        return FileResponse(DIST / "index.html")                     # route phía React: /nhan-dien, /vuon, ...
