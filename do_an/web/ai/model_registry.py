"""Nạp và giữ model Hybrid trong bộ nhớ (một model duy nhất).

File Hybrid là state_dict của KB2 (không phải checkpoint Ultralytics đầy đủ), nên dựng
khung YOLOv8n 28 lớp từ cấu hình rồi đổ trọng số vào với strict=True.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("YOLO_AUTOINSTALL", "False")   # server không được tự pip install giữa chừng

import config
from ai.types import Box, RunResult

_model = None


class ModelMissing(RuntimeError):
    pass


def weight_file() -> Path | None:
    for p in config.MODEL_CANDIDATES:
        if Path(p).is_file():
            return Path(p)
    return None


def device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def get_model():
    """Nạp một lần rồi dùng lại. Ném ModelMissing nếu chưa có file."""
    global _model
    if _model is not None:
        return _model
    path = weight_file()
    if path is None:
        raise ModelMissing("Không tìm thấy file model. Đặt best.pt ở gốc repo hoặc "
                           "D:/DoAn/weights/yolov8n/hybrid_best.pt (xem README).")
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    saved = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(saved, dict) and "state_dict" in saved:
        yolo = YOLO(config.MODEL_ARCH)
        net = DetectionModel(config.MODEL_ARCH, nc=len(config.CLASS_NAMES), verbose=False)
        net.load_state_dict(saved["state_dict"], strict=True)
        net.names = dict(enumerate(config.CLASS_NAMES))
        yolo.model = net.float().eval()
    else:  # checkpoint Ultralytics đầy đủ
        yolo = YOLO(str(path))
    # chạy khởi động một lần để thời gian đo ở lần nhận diện đầu không tính phần khởi tạo
    yolo.predict(np.zeros((config.IMGSZ, config.IMGSZ, 3), dtype=np.uint8), imgsz=config.IMGSZ,
                 verbose=False)
    _model = yolo
    return yolo


def predict(image_rgb: np.ndarray, conf: float, iou: float) -> RunResult:
    res = RunResult()
    try:
        yolo = get_model()
        t0 = time.perf_counter()
        out = yolo.predict(image_rgb[:, :, ::-1], imgsz=config.IMGSZ, conf=conf, iou=iou,
                           max_det=config.MAX_DET, verbose=False)[0]
        res.inference_ms = round((time.perf_counter() - t0) * 1000, 1)
        b = out.boxes
        for xyxy, c, s in zip(b.xyxy.cpu().numpy(), b.cls.cpu().numpy(), b.conf.cpu().numpy()):
            res.boxes.append(Box(int(c), round(float(s), 3), *map(float, xyxy)))
    except Exception as exc:  # noqa: BLE001 — báo lỗi lên giao diện
        res.error = f"{type(exc).__name__}: {exc}"
    return res
