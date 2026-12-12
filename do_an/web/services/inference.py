"""InferenceService: kiểm tra ảnh và chạy model Hybrid (BR1, BR2)."""
from __future__ import annotations

import io
import threading

import numpy as np
from PIL import Image, UnidentifiedImageError

import config
from ai import model_registry
from ai.types import Box, RunResult
from services import matching


class ImageError(ValueError):
    pass


def read_image(data: bytes, filename: str) -> np.ndarray:
    """BR1: JPG/PNG, ≤ 10 MB, cạnh dài ≤ 4096. Trả về mảng RGB."""
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        raise ImageError("Chỉ nhận ảnh JPG hoặc PNG")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise ImageError(f"Ảnh lớn hơn {config.MAX_UPLOAD_MB} MB")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError, ModuleNotFoundError) as exc:
        # ModuleNotFoundError: sau khi nạp ultralytics, Image.open lỗi sẽ thử nạp pi_heif (không cài)
        raise ImageError("Không đọc được ảnh") from exc
    if max(img.size) > 4096:
        raise ImageError("Cạnh dài của ảnh vượt 4.096 px")
    return np.asarray(img)


_model_lock = threading.Lock()   # một model dùng chung: các request chạy lần lượt, không giẫm nhau


def run(image_rgb: np.ndarray, conf: float, iou: float, gt: list[Box] | None = None) -> RunResult:
    with _model_lock:
        r = model_registry.predict(image_rgb, conf, iou)
    if gt is not None and r.error is None:
        matching.match(r, gt)
    return r
