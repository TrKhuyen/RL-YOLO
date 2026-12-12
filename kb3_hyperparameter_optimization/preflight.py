"""Dataset, dependency and device preflight for TPE-HPO."""
import importlib.util
from pathlib import Path
import yaml
from .config import load_config

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"yolov8n": "yolov8n.yaml"}

def _preflight(args, models):
    config = load_config(args.config)
    if args.with_optuna and importlib.util.find_spec("optuna") is None:
        raise SystemExit("Optuna is missing. Install with: uv pip install --python .venv optuna")
    import torch
    if args.backend == "simulated":
        print("SIMULATED: verifies software flow only; no detector training or research metrics.", flush=True)
        return config, None
    if args.device != "cpu" and (not torch.cuda.is_available() or int(args.device) >= torch.cuda.device_count()):
        raise SystemExit("Requested CUDA device is unavailable; use --device cpu or configure GPU PyTorch.")
    for module in ("pycocotools", "faster_coco_eval", "torchmetrics"):
        if importlib.util.find_spec(module) is None:
            raise SystemExit(f"Canonical evaluation dependency missing: {module}")
    data = yaml.safe_load(Path(args.data_config).read_text(encoding="utf-8"))
    root = Path(args.data_root).resolve()
    data.update(path=root.as_posix(), train="train/images", val="valid/images", test="test/images")
    if not data.get("names") or int(data.get("nc", len(data["names"]))) != len(data["names"]):
        raise SystemExit("Dataset class names/nc are missing or inconsistent")
    for split in ("train", "valid", "test"):
        images, labels = root / split / "images", root / split / "labels"
        stems = {p.stem for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}} if images.is_dir() else set()
        label_stems = {p.stem for p in labels.glob("*.txt")}
        if not stems or stems != label_stems:
            raise SystemExit(f"Missing or unpaired images/labels: {split}")
        print(f"PASS dataset {split}: {len(stems)} images", flush=True)
    from ultralytics import YOLO
    for model in models if getattr(args, 'check_architecture', True) else []:
        detector = YOLO(MODELS[model])
        if detector.ckpt:
            raise RuntimeError("Scratch model unexpectedly loaded a pretrained checkpoint")
        print(f"PASS {model}: random initialization from {MODELS[model]}", flush=True)
    return config, data
