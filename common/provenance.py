"""Dataset identity, runtime metadata and optional archived baseline checks."""
import hashlib
import json
import os
import re

import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT.parent / 'pre-data' / 'data' / 'v2i_cleanned'
DATA_CONFIG = ROOT.parent / 'kb3_hyperparameter_optimization/configs/pest.yaml'
BASELINES = ROOT.parent / 'artifacts/baseline'
AUGMENTED = re.compile(r'_aug\d+_(?:hflip|vflip|hvflip|rot90cw|rot90ccw|rot180)(?:_\d+)?$')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dataset_config_identity():
    """Preserve the recorded data hash for a relocation-only YAML change.

    The original YAML remains immutable evidence. Every field except its root
    path must match; semantic edits produce a new identity and fail old checks.
    """
    current = yaml.safe_load(DATA_CONFIG.read_text(encoding='utf-8'))
    original = BASELINES / 'data_config.yaml'
    if original.is_file():
        recorded = yaml.safe_load(original.read_text(encoding='utf-8'))
        if {k: v for k, v in current.items() if k != 'path'} == {k: v for k, v in recorded.items() if k != 'path'}:
            return original.read_bytes()
    return DATA_CONFIG.read_bytes()


def dataset_manifest():
    if not DATA_CONFIG.is_file():
        raise FileNotFoundError(DATA_CONFIG)
    config = yaml.safe_load(DATA_CONFIG.read_text(encoding='utf-8'))
    configured = Path(str(config.get('path', '')))
    configured = configured if configured.is_absolute() else ROOT.parent / configured
    if configured.resolve() != DATA_ROOT.resolve():
        raise ValueError('Data config does not point to the configured clean dataset')
    digest = hashlib.sha256()
    counts = {}
    source_sets = {}
    for split in ('train', 'valid', 'test'):
        images = DATA_ROOT / split / 'images'
        labels = DATA_ROOT / split / 'labels'
        if not images.is_dir() or not labels.is_dir():
            raise FileNotFoundError(f'Missing {split} images or labels')
        # WindowsPath sorts case-insensitively; preserve the historical digest.
        image_files = sorted(images.glob('*.jpg'), key=lambda p: p.name.lower())
        label_files = sorted(labels.glob('*.txt'), key=lambda p: p.name.lower())
        if not image_files or {p.stem for p in image_files} != {p.stem for p in label_files}:
            raise ValueError(f'Unpaired or missing images/labels in {split}')
        augmented = sum(bool(AUGMENTED.search(p.stem)) for p in image_files)
        if split != 'train' and augmented:
            raise ValueError(f'Known augmented images found in {split}')
        counts[split] = {'images': len(image_files), 'labels': len(label_files),
                         'known_augmented_images': augmented}
        source_sets[split] = {AUGMENTED.sub('', p.stem) for p in image_files}
        for path in image_files + label_files:
            digest.update(str(path.relative_to(DATA_ROOT)).replace('\\', '/').encode())
            digest.update(bytes.fromhex(sha256(path)))
    for left, right in (('train', 'valid'), ('train', 'test'), ('valid', 'test')):
        overlap = source_sets[left] & source_sets[right]
        if overlap:
            raise ValueError(f'{left}/{right} share {len(overlap)} known source IDs')
    digest.update(dataset_config_identity())
    return {'root': str(DATA_ROOT.resolve()), 'config': str(DATA_CONFIG.resolve()),
            'sha256': digest.hexdigest(), 'counts': counts,
            'source_id_policy': 'known flip/rotation suffix removed; identical full Roboflow IDs rejected'}


def supervised_manifest_path(model):
    return BASELINES / model / 'supervised_manifest.json'


def verify_supervised(model, checkpoint, current_dataset=None):
    path = supervised_manifest_path(model)
    if not path.is_file():
        raise FileNotFoundError(f'Supervised provenance missing: {path}; retrain stage 1')
    metadata = json.loads(path.read_text(encoding='utf-8'))
    source = Path(checkpoint).resolve()
    expected = (BASELINES / model / 'weights' / 'best.pt').resolve()
    if metadata['model'] != model or source != expected:
        raise ValueError(f'Wrong supervised checkpoint for {model}')
    if sha256(source) != metadata['checkpoint_sha256']:
        raise ValueError(f'Supervised checkpoint hash mismatch for {model}')
    assert_dataset_identity(metadata['dataset'], current_dataset or dataset_manifest())
    if metadata['data_config_sha256'] != hashlib.sha256(dataset_config_identity()).hexdigest():
        raise ValueError(f'Dataset config changed since supervised training of {model}')
    return metadata


def assert_dataset_identity(recorded, current):
    """Compare content identity; absolute locations may change across hosts."""
    keys = ('sha256', 'counts', 'source_id_policy')
    if any(recorded.get(key) != current.get(key) for key in keys):
        raise ValueError('Dataset changed since supervised training')


def runtime_manifest():
    """Record versions and loss/head implementation used by a new run."""
    import importlib.metadata
    import platform
    import torch
    import ultralytics
    versions = {name: importlib.metadata.version(name) for name in
                ('torch', 'torchvision', 'ultralytics', 'torchmetrics',
                 'faster-coco-eval', 'albumentations', 'numpy', 'opencv-python', 'PyYAML')}
    package = Path(ultralytics.__file__).parent
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'versions': versions, 'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(),
            'ultralytics_code_sha256': {name: sha256(package / name) for name in
                ('utils/loss.py', 'nn/tasks.py', 'nn/modules/head.py')}}
