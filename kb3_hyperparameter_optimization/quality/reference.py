"""HPO training recipe and optional read-only baseline evaluation."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from ..preflight import ROOT, MODELS
from ..adapters.ultralytics_worker import _canonical_metrics
from .detector import atomic_json, file_hash, isolated_evaluation_rng


# Do not import model/data/resume/pretrained/output paths from a completed run.
RECIPE_KEYS = (
    "optimizer", "nbs", "amp", "cos_lr", "close_mosaic", "warmup_momentum", "warmup_bias_lr",
    "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
    "flipud", "fliplr", "bgr", "mosaic", "mixup", "cutmix", "copy_paste", "copy_paste_mode",
    "box", "cls", "dfl", "rect", "single_cls", "fraction", "multi_scale",
)


def read_recipe(model):
    path = ROOT / "kb3_hyperparameter_optimization" / "configs" / f"train_{model}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw["optimizer"] != "SGD":
        raise ValueError("Live momentum/weight-decay actions currently require the KB1 SGD recipe")
    recipe = {key: raw[key] for key in RECIPE_KEYS if key in raw}
    return raw, recipe, path


def prepare_reference(args, settings, space):
    """Set the original search anchor without requiring a supervised checkpoint."""
    raw, recipe, recipe_path = read_recipe(args.model)
    parameters = dict(space.parameters)
    for name in ('lr0', 'momentum', 'weight_decay'):
        parameters[name] = replace(parameters[name], initial=float(raw[name]))
    parameters['augmentation_strength'] = replace(parameters['augmentation_strength'], initial=.5)
    space = replace(space, parameters=parameters)
    space.validate()
    settings['trainer_recipe'] = recipe
    return space


def evaluate_reference(settings, data_root, output, *, split="val"):
    """Inference only, never fine-tune or copy the external baseline weights."""
    reference = settings.get("kb1_reference")
    if reference is None:
        return None
    checkpoint = Path(reference["checkpoint"])
    if file_hash(checkpoint) != reference["checkpoint_sha256"]:
        raise RuntimeError("KB1 reference checkpoint changed")
    if split not in {"val", "test"}:
        raise ValueError("Reference evaluation must use validation or test")
    path = Path(output) / ("kb1_reference.json" if split == "val" else "kb1_reference_test.json")
    if path.exists():
        import json
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["reference"] != reference or result["evaluation"] != evaluation_spec(settings, split):
            raise RuntimeError("Cached KB1 reference does not match this run")
        return result
    args = SimpleNamespace(dataset_root=str(Path(data_root).resolve()), batch=settings["batch_size"],
                           imgsz=settings["img_size"], workers=0, device=settings["device"], split=split)
    with isolated_evaluation_rng():
        metrics = _canonical_metrics(checkpoint, args, reference["seed"])
    if file_hash(checkpoint) != reference["checkpoint_sha256"]:
        raise RuntimeError("KB1 reference changed during evaluation")
    result = dict(reference=reference, evaluation=evaluation_spec(settings, split), metrics=metrics,
                  training_performed=False, independent_training_runs=1)
    atomic_json(path, result)
    return result


def evaluation_spec(settings, split="val"):
    return dict(split="validation" if split == "val" else "test", batch_size=settings["batch_size"], img_size=settings["img_size"],
                precision="float32", tf32=False, deterministic=True, conf=0.001, nms_iou=0.60, max_det=300,
                operating_conf=0.25, test_used=split == "test", test_used_for_selection=False)
