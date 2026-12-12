"""Cấu hình chung của web: đường dẫn, tham số suy luận, tên lớp."""
from __future__ import annotations

import os
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEB_DIR.parents[1]

DATA_DIR = WEB_DIR / "data"
# Biến môi trường RLYOLO_DB / RLYOLO_UPLOADS cho phép chạy thử trên bản sao, không đụng dữ liệu thật.
DB_PATH = Path(os.environ.get("RLYOLO_DB") or DATA_DIR / "rl_yolo.db")
UPLOAD_DIR = Path(os.environ.get("RLYOLO_UPLOADS") or WEB_DIR / "uploads")
# MySQL: đặt biến môi trường RLYOLO_DB_URL, ví dụ
#   mysql+pymysql://rlyolo:mat_khau@localhost:3306/rlyolo?charset=utf8mb4
# Không đặt thì dùng file SQLite DB_PATH (bộ test luôn dùng SQLite tạm, xem tests/conftest.py).
DB_URL = os.environ.get("RLYOLO_DB_URL") or f"sqlite:///{DB_PATH.as_posix()}"
SECRET_FILE = DB_PATH.with_name("jwt.secret")   # khóa ký JWT, tự sinh lần đầu; nằm cạnh DB nên bị .gitignore
SAMPLE_DIR = WEB_DIR / "samples"

FIGURE_DIR = WEB_DIR / "figures"
CLASS_IMG_DIR = WEB_DIR / "assets" / "classes"   # ảnh đại diện từng lớp: 00.jpg … 27.jpg

# Web chỉ chạy một model: model cuối Hybrid (TPE best → DPO), file state_dict.
MODEL_NAME = "YOLOv8n Hybrid (TPE → DPO)"
MODEL_ARCH = "yolov8n.yaml"
MODEL_VAL_MAP = 38.71     # mAP50–95 validation, báo cáo Hybrid 09/11
# Tìm file theo thứ tự: biến môi trường RLYOLO_MODEL → thư mục weights → best.pt ở gốc repo.
MODEL_CANDIDATES = [p for p in (os.environ.get("RLYOLO_MODEL"),
                                "D:/DoAn/weights/yolov8n/hybrid_best.pt",
                                str(REPO_ROOT / "best.pt")) if p]

# Tham số suy luận (BR2)
IMGSZ = 640
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.60
MAX_DET = 300
MATCH_IOU = 0.5          # BR3
MAX_UPLOAD_MB = 10       # BR1
MAX_BATCH = 100          # BR10: tối đa số ảnh một lần nhận diện hàng loạt
BATCH_MAX_SIDE = 1280    # BR10: ảnh trong lô thu về cạnh dài này (model vẫn chạy ở 640)
ALERT_RISE = 0.10        # BR13: cảnh báo khi tỉ lệ lá bệnh tăng ≥ 10 điểm % so với lần trước

# Thứ tự trùng chỉ số lớp của model (kb1_reward_guided_training/configs/pest.yaml)
CLASS_NAMES = [
    "Apple Scab Leaf", "Apple leaf", "Apple rust leaf", "Bell_pepper leaf",
    "Bell_pepper leaf spot", "Blueberry leaf", "Cherry leaf", "Corn Gray leaf spot",
    "Corn leaf blight", "Corn rust leaf", "Peach leaf", "Potato leaf",
    "Potato leaf early blight", "Potato leaf late blight", "Raspberry leaf",
    "Soyabean leaf", "Squash Powdery mildew leaf", "Strawberry leaf",
    "Tomato Early blight leaf", "Tomato Septoria leaf spot", "Tomato leaf",
    "Tomato leaf bacterial spot", "Tomato leaf late blight", "Tomato leaf mosaic virus",
    "Tomato leaf yellow virus", "Tomato mold leaf", "grape leaf", "grape leaf black rot",
]
