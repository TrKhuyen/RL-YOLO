"""Evaluate a native YOLO or TPE-DPO checkpoint on a specified dataset split."""
import argparse
import json
from pathlib import Path

import torch

from kb2_preference_optimization.artifacts import atomic_json, sha256
from kb2_preference_optimization.conditional.policy import ConditionalAdapter, configure_numerics
from kb2_preference_optimization.data import detection_loader
from kb2_preference_optimization.hybrid.source import resolve_tpe
from kb2_preference_optimization.metrics import evaluate_adapter
from common.provenance import dataset_manifest


def load_adapter(path, device='cpu', tpe_root=None):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if 'state_dict' not in checkpoint:
        return ConditionalAdapter(path, device)
    source = resolve_tpe(tpe_root)
    provenance = checkpoint['manifest']['provenance']
    if provenance.get('source_kind') != 'kb3_tpe_winner' or provenance['source_sha256'] != source['checkpoint_sha256']:
        raise ValueError('Checkpoint does not belong to the selected TPE reference')
    if provenance['dataset']['sha256'] != dataset_manifest()['sha256']:
        raise ValueError('Checkpoint dataset identity differs')
    adapter = ConditionalAdapter(source['checkpoint'], device)
    adapter.model.load_state_dict(checkpoint['state_dict'], strict=True)
    if adapter.frozen_digest() != checkpoint['manifest']['frozen_state_sha256']:
        raise ValueError('Checkpoint changed the frozen model state')
    return adapter


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'valid', 'test'], default='valid')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--image-limit', type=int, default=0, help='Partial smoke evaluation only')
    parser.add_argument('--tpe-root', type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError('Use a new evaluation output')
    if args.batch_size < 1 or args.image_limit < 0:
        parser.error('Invalid batch size or image limit')
    configure_numerics()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    before = sha256(args.checkpoint)
    adapter = load_adapter(args.checkpoint, args.device, args.tpe_root)
    metrics = evaluate_adapter(adapter, detection_loader(args.split, 640, args.batch_size),
                               args.device, image_limit=args.image_limit)
    if sha256(args.checkpoint) != before:
        raise ValueError('Checkpoint changed during evaluation')
    atomic_json(args.output, {'checkpoint': str(args.checkpoint.resolve()),
                             'checkpoint_sha256': before, 'split': args.split,
                             'dataset': dataset_manifest(), 'metrics': metrics,
                             'partial_evaluation': bool(args.image_limit)})
    print(json.dumps({'output': str(args.output), 'mAP50_95': metrics['mAP50_95']}))


if __name__ == '__main__':
    main()
